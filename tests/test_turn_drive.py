"""drive_turn: the self-assembling Turn (closes the loop the integrator otherwise
wires by hand).

These prove that with drive_turn the caller supplies NO variable block and NEVER
feeds unmapped context back manually, yet each Turn's prompt carries: (a) the
bounded accumulation of prior Turns' unmapped context, and (b) the previous
delivered line. A spy stream client records the exact variable block the
orchestrator assembled, so the feedback loop is verified from the prompt itself.

Safety boundary check: drive_turn does the same inference + STATE reconcile as
run_turn and nothing more (no CAD write, no auto-confirm) -- that is asserted by
the fact it returns a TurnOutcome and never touches a CAD/confirm seam (there is
none wired into it).
"""

from __future__ import annotations

from datetime import timedelta

import pytest

import copilot.ingest.item_factory as itf
from copilot.model_io.call_state_model import CallStateModel
from copilot.model_io.delta import DeltaAccumulator
from copilot.model_io.prompt_builder import build_prefix
from copilot.model_io.response_reader import ResponseReader
from copilot.state.gap_tracker import GapTracker
from copilot.state.store import CallStateStore
from copilot.turn import TurnOrchestrator, TurnResult

from copilot.state.gap_tracker import StateProposal
from tests.helpers import EPOCH, make_field_set


def _item(item_id):
    return itf.build_item(
        item_id=item_id, text="Main", raw_channel="ch_1", raw_confidence=0.9,
        start_s=0.0, end_s=1.0, session_epoch=EPOCH, stabilized_partial=False,
    )


def _resp(ctx: str, line_text: str = "How many hurt") -> str:
    return (
        "<CANDIDATES>\n"
        "CAND field=street_name class=writable value=Main cites=i1 conf=0.9\n"
        f"CTX text={ctx}\n"
        "</CANDIDATES>\n"
        "<STATE>\n"
        "FIELD field=street_name state=asked-and-answered cites=i1\n"
        "</STATE>\n"
        "<LINE form=question field=victim_count cites= attempts=1>\n"
        f"{line_text}\n"
        "</LINE>\n"
    )


def _orch_spy(*, required=None):
    store = CallStateStore(make_field_set(), EPOCH)
    gt = GapTracker(store)
    delta = DeltaAccumulator()
    holder = {"text": ""}
    variables: list[str] = []

    def client(prefix, variable, mid):
        variables.append(variable)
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
        required=make_field_set() if required is None else required,
        dispatch_priority={},
    )
    return orch, delta, holder, variables


def _drive(orch, delta, holder, ctx, n):
    holder["text"] = _resp(ctx)
    delta.add(_item(f"i{n}"))
    return orch.drive_turn(now=EPOCH + timedelta(seconds=n))


def test_drive_turn_self_assembles_and_closes_feedback_loop():
    orch, delta, holder, variables = _orch_spy()
    for n, ctx in enumerate(["alpha", "beta", "gamma"]):
        out = _drive(orch, delta, holder, ctx, n)
        assert out.result is TurnResult.COMPLETE

    # the caller passed NO variable block and NO unmapped context, yet:
    # turn 0 had nothing retained yet
    assert "alpha" not in variables[0]
    assert "PREVIOUS_LINE(non-authoritative)=How many hurt" not in variables[0]
    # turn 1 carries turn 0's unmapped context AND turn 0's delivered line
    assert "UNMAPPED_CONTEXT=alpha" in variables[1]
    assert "PREVIOUS_LINE(non-authoritative)=How many hurt" in variables[1]
    # turn 2 carries the accumulation
    assert "UNMAPPED_CONTEXT=alpha | beta" in variables[2]
    # and the retained set is the full accumulation
    assert orch.unmapped_context_for_next_turn() == ["alpha", "beta", "gamma"]


def test_drive_turn_no_trigger_without_items():
    orch, delta, holder, variables = _orch_spy()
    holder["text"] = _resp("x")
    out = orch.drive_turn(now=EPOCH)  # no delta item added
    assert out.result is TurnResult.NO_TRIGGER
    assert variables == []  # no inference issued


def test_drive_turn_requires_self_driving_config():
    # an orchestrator built WITHOUT required cannot self-drive; clear error
    store = CallStateStore(make_field_set(), EPOCH)
    orch = TurnOrchestrator(
        store, GapTracker(store), DeltaAccumulator(),
        CallStateModel(lambda p, v, m: iter(()), "amazon.nova-micro-v1:0"),
        build_prefix(all_incident_field_vocab={"medical": ["a"]}, veto_threshold=0.7,
                     deflection_window_s=10.0, grammar_spec="g"),
        ResponseReader(),
        # no required / dispatch_priority
    )
    orch._delta.add(_item("i0"))
    with pytest.raises(ValueError, match="drive_turn needs"):
        orch.drive_turn(now=EPOCH)


def test_build_copilot_orchestrator_self_drives():
    # the assembled loop self-drives end to end (required + dispatch_priority wired)
    from datetime import datetime, timezone

    from copilot.app import build_copilot
    from copilot.config import load_config
    from copilot.models import FieldDescriptor

    epoch = datetime(2026, 1, 1, tzinfo=timezone.utc)
    catalog = {"burglary": (
        FieldDescriptor("street_name", "Street", 1, False, "default"),
        FieldDescriptor("apartment", "Apartment", 2, True, "default"),
    )}
    resp = _resp("dog barking")

    def stream(prefix, variable, mid):
        for i in range(0, len(resp), 4):
            yield resp[i : i + 4]

    cp = build_copilot(
        config=load_config({"veto_threshold": 0.7}), catalog=catalog,
        incident_type="burglary", stream_client=stream, now=epoch,
        all_incident_field_vocab={"burglary": ["street_name", "apartment"]},
    )
    cp.delta.add(_item("i0"))
    out = cp.orchestrator.drive_turn(now=epoch)
    assert out.result is TurnResult.COMPLETE
    assert cp.orchestrator.unmapped_context_for_next_turn() == ["dog barking"]


def _writable_proposals(outcome):
    """Minimal proposal_builder: every CAND becomes a ch_1 proposal citing its items."""
    return [
        StateProposal(
            field_id=c.field_id, classification=c.classification, source_channel="ch_1",
            asked_on_ch0=False, citing_item_ids=tuple(c.cites),
        )
        for c in outcome.parsed.candidates
    ]


def test_drive_turn_derives_known_item_ids_when_caller_omits_them():
    """Regression for the 2026-09-10 real-audio replay: a driver that omitted
    known_item_ids saw every cited proposal rejected 'unknown-citation' and every
    field stayed never-asked, silently. drive_turn now derives the citation
    universe from the delta accumulator, so the same call advances state."""
    orch, delta, holder, _ = _orch_spy()
    holder["text"] = _resp("ctx")  # CAND ... cites=i1
    delta.add(_item("i1"))

    out = orch.drive_turn(now=EPOCH, proposal_builder=_writable_proposals)  # no known_item_ids
    assert out.result is TurnResult.COMPLETE
    assert orch._store.snapshot()["street_name"].state == "asked-and-answered"


def test_drive_turn_explicit_known_item_ids_still_wins():
    """An explicit (even deliberately empty) set overrides the derived default, so
    a caller can still fence citations tighter than the accumulator."""
    orch, delta, holder, _ = _orch_spy()
    holder["text"] = _resp("ctx")
    delta.add(_item("i1"))

    out = orch.drive_turn(now=EPOCH, proposal_builder=_writable_proposals, known_item_ids=frozenset())
    assert out.result is TurnResult.COMPLETE
    assert orch._store.snapshot()["street_name"].state == "never-asked"


def test_delta_known_item_ids_covers_committed_and_uncommitted():
    d = DeltaAccumulator()
    d.add(_item("a"))
    d.commit_watermark()
    d.add(_item("b"))
    assert d.known_item_ids() == frozenset({"a", "b"})
    assert [i.item_id for i in d.build_delta()] == ["b"]
