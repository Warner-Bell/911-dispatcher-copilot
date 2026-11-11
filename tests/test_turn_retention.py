"""Cross-turn unmapped-context retention + bound, wired into the Turn loop.

Before this wiring the extractor/reader produced per-Turn unmapped context but
NOTHING carried it across Turns; Req 4.3/4.4 (retained and available to the model
on every subsequent Turn) was unmet in the running loop, and the design flagged
the unbounded-growth risk. TurnOrchestrator now retains each COMPLETE/ABORTED
Turn's parsed CTX lines and exposes a config-bounded snapshot for the next Turn's
variable block. These tests drive a real orchestrator (fake model) and assert:
  - unmapped context ACCUMULATES across Turns (the previously-missing mechanism),
  - the accumulation is BOUNDED by config (no unbounded hot-path growth),
  - a FAULTED Turn retains nothing (its partial is discarded, like state).
"""

from __future__ import annotations

from datetime import timedelta

import copilot.ingest.item_factory as itf
from copilot.config import load_config
from copilot.model_io.call_state_model import CallStateModel
from copilot.model_io.delta import DeltaAccumulator
from copilot.model_io.prompt_builder import build_prefix
from copilot.model_io.response_reader import ResponseReader
from copilot.state.gap_tracker import GapTracker
from copilot.state.store import CallStateStore
from copilot.turn import TurnOrchestrator, TurnResult

from tests.helpers import EPOCH, make_field_set


def _item(item_id):
    return itf.build_item(
        item_id=item_id, text="Main", raw_channel="ch_1", raw_confidence=0.9,
        start_s=0.0, end_s=1.0, session_epoch=EPOCH, stabilized_partial=False,
    )


def _resp(ctx: str) -> str:
    return (
        "<CANDIDATES>\n"
        "CAND field=street_name class=writable value=Main cites=i1 conf=0.9\n"
        f"CTX text={ctx}\n"
        "</CANDIDATES>\n"
        "<STATE>\n"
        "FIELD field=street_name state=asked-and-answered cites=i1\n"
        "</STATE>\n"
        "<LINE form=question field=victim_count cites= attempts=1>\n"
        "How many hurt\n"
        "</LINE>\n"
    )


def _orch(*, max_items=50, max_chars=None):
    store = CallStateStore(make_field_set(), EPOCH)
    gt = GapTracker(store)
    delta = DeltaAccumulator()
    holder = {"text": ""}

    def client(prefix, variable, mid):
        t = holder["text"]
        for i in range(0, len(t), 4):
            yield t[i : i + 4]

    model = CallStateModel(client, "amazon.nova-micro-v1:0")
    prefix = build_prefix(
        all_incident_field_vocab={"medical": ["a", "b"]},
        veto_threshold=0.7, deflection_window_s=10.0, grammar_spec="g",
    )
    orch = TurnOrchestrator(
        store, gt, delta, model, prefix, ResponseReader(),
        retention_max_items=max_items, retention_max_chars=max_chars,
    )
    return orch, delta, holder


def _run(orch, delta, holder, ctx, n, truncate=False):
    text = _resp(ctx)
    holder["text"] = text[:40] if truncate else text
    delta.add(_item(f"i{n}"))
    return orch.run_turn(variable_block="v", now=EPOCH + timedelta(seconds=n))


def test_unmapped_context_accumulates_across_turns():
    orch, delta, holder = _orch()
    # a fresh call has no retained context
    assert orch.unmapped_context_for_next_turn() == []
    for n, ctx in enumerate(["dog barking", "red truck outside", "second caller on scene"]):
        out = _run(orch, delta, holder, ctx, n)
        assert out.result is TurnResult.COMPLETE
    # every Turn's context is available on the next Turn, in order (Req 4.3/4.4)
    assert orch.unmapped_context_for_next_turn() == [
        "dog barking", "red truck outside", "second caller on scene",
    ]
    assert orch.retained_unmapped_count == 3


def test_retention_is_bounded_by_config():
    orch, delta, holder = _orch(max_items=3)
    for n in range(6):
        out = _run(orch, delta, holder, f"ctx-{n}", n)
        assert out.result is TurnResult.COMPLETE
    snap = orch.unmapped_context_for_next_turn()
    # bounded to the most-recent 3 despite 6 Turns of accumulation
    assert snap == ["ctx-3", "ctx-4", "ctx-5"]
    assert orch.retained_unmapped_count == 6  # all appended; snapshot is the bound


def test_faulted_turn_retains_nothing():
    orch, delta, holder = _orch()
    assert _run(orch, delta, holder, "kept", 0).result is TurnResult.COMPLETE
    assert orch.retained_unmapped_count == 1
    # a truncated response faults; its partial (and any CTX) is discarded
    out = _run(orch, delta, holder, "dropped", 1, truncate=True)
    assert out.result is TurnResult.FAULTED
    assert orch.retained_unmapped_count == 1
    assert orch.unmapped_context_for_next_turn() == ["kept"]


def test_config_bound_flows_from_load_config():
    cfg = load_config({"unmapped_context_max_items": 2})
    assert cfg.unmapped_context_max_items == 2
    orch, delta, holder = _orch(max_items=cfg.unmapped_context_max_items)
    for n in range(3):
        _run(orch, delta, holder, f"c{n}", n)
    assert orch.unmapped_context_for_next_turn() == ["c1", "c2"]


def test_char_cap_bounds_snapshot():
    orch, delta, holder = _orch(max_items=100, max_chars=20)
    for n in range(5):
        _run(orch, delta, holder, f"context-item-{n}", n)
    snap = orch.unmapped_context_for_next_turn()
    assert sum(len(s) for s in snap) <= 20
    assert snap[-1] == "context-item-4"  # newest always kept


def test_config_default_and_rejection():
    # absent -> default 50, no rejection recorded
    d = load_config({})
    assert d.unmapped_context_max_items == 50
    assert d.unmapped_context_max_chars is None
    assert not any(r.key == "unmapped_context_max_items" for r in d.rejected)
    # out-of-range -> default + recorded (total fallback, like every other field)
    bad = load_config({"unmapped_context_max_items": 0, "unmapped_context_max_chars": -5})
    assert bad.unmapped_context_max_items == 50
    assert bad.unmapped_context_max_chars is None
    assert any(r.key == "unmapped_context_max_items" for r in bad.rejected)
    assert any(r.key == "unmapped_context_max_chars" for r in bad.rejected)
