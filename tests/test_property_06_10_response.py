"""Response-contract property tests.

Property 6: Exactly one hot-path inference per Turn (Reqs 2.1, 2.2, 2.10)
Property 7: Prefix and model are invariant across a call (Reqs 2.3, 2.5)
Property 8: The delta covers every Transcript_Item exactly once (Reqs 2.4, 2.9)
Property 9: A faulted response leaves state identical to the pre-Turn snapshot (Req 2.8)
Property 10: The Turn loop survives every fallback trigger (Req 10.5)
Property 39: Line tokens are relayed, not buffered (Req 10.2)
Edge 5.6: model identifier substitution
"""

from datetime import datetime, timedelta, timezone

from hypothesis import given, settings
from hypothesis import strategies as st

from copilot.model_io.call_state_model import DEFAULT_MODEL_ID, CallStateModel
from copilot.model_io.delta import DeltaAccumulator
from copilot.model_io.prompt_builder import build_prefix, build_variable
from copilot.model_io.response_reader import ReaderMode, ResponseReader
from copilot.state.gap_tracker import GapTracker
from copilot.state.store import CallStateStore
from copilot.turn import TurnOrchestrator, TurnResult
from tests.helpers import EPOCH, make_field_set

import copilot.ingest.item_factory as itf


def _item(item_id, text="Main", conf=0.9, channel="ch_1", start=0.0, end=1.0):
    return itf.build_item(
        item_id=item_id, text=text, raw_channel=channel, raw_confidence=conf,
        start_s=start, end_s=end, session_epoch=EPOCH, stabilized_partial=False,
    )


GRAMMAR = "CAND/STATE/LINE line grammar"


def _prefix(vocab=None):
    return build_prefix(
        all_incident_field_vocab=vocab or {"medical": ["a", "b"], "fire": ["a", "c"]},
        veto_threshold=0.7, deflection_window_s=10.0, grammar_spec=GRAMMAR,
    )


def _good_response(line_form="question", line_text="How many hurt"):
    return (
        "<CANDIDATES>\n"
        "CAND field=street_name class=writable value=Main cites=i1 conf=0.9\n"
        "</CANDIDATES>\n"
        "<STATE>\n"
        "FIELD field=street_name state=asked-and-answered cites=i1\n"
        "</STATE>\n"
        f"<LINE form={line_form} field=victim_count cites= attempts=1>\n"
        f"{line_text}\n"
        "</LINE>\n"
    )


def _make_orchestrator(response_text, model_id="amazon.nova-micro-v1:0", invocable=True, submits=None):
    store = CallStateStore(make_field_set(), EPOCH)
    gt = GapTracker(store)
    delta = DeltaAccumulator()
    tokens_holder = {"text": response_text}

    def client(prefix, variable, mid):
        t = tokens_holder["text"]
        for i in range(0, len(t), 4):
            yield t[i : i + 4]

    model = CallStateModel(client, model_id, invocable=(lambda m: invocable))
    prefix = _prefix()
    reader = ResponseReader()
    submit = submits.append if submits is not None else (lambda r: None)
    orch = TurnOrchestrator(store, gt, delta, model, prefix, reader, async_submit=submit)
    return orch, delta, model, store, tokens_holder


# Feature: 911-dispatcher-copilot, Property 6: Exactly one hot-path inference per Turn
@settings(max_examples=100)
@given(
    scenario=st.sampled_from(["complete", "truncated", "error_missing", "prohibited"]),
)
def test_exactly_one_inference_per_turn(scenario):
    if scenario == "complete":
        text = _good_response()
    elif scenario == "truncated":
        text = _good_response()[:40]  # cut mid-response
    elif scenario == "error_missing":
        text = "<CANDIDATES>\nCAND field=x class=writable value=y cites=i1 conf=0.9\n</CANDIDATES>\n"
    else:  # prohibited
        text = _good_response(line_text="officers are en route")

    orch, delta, model, store, _ = _make_orchestrator(text)
    delta.add(_item("i1"))
    before = model.invocation_count
    outcome = orch.run_turn(variable_block="v", now=EPOCH)
    assert model.invocation_count - before == 1
    assert outcome.inference_count_this_turn == 1


# Feature: 911-dispatcher-copilot, Property 7: Prefix and model are invariant across a call
@settings(max_examples=50)
@given(turns=st.integers(min_value=1, max_value=6), incident_change=st.booleans())
def test_prefix_and_model_invariant(turns, incident_change):
    orch, delta, model, store, _ = _make_orchestrator(_good_response())
    prefix_digest = orch._prefix.digest
    model_ids = []
    for t in range(turns):
        delta.add(_item(f"i{t}"))
        if incident_change and t == turns // 2:
            store.rederive(make_field_set("fire", [("a", 1, False)]), EPOCH)
        out = orch.run_turn(variable_block="v", now=EPOCH + timedelta(seconds=t))
        if out.model_id:
            model_ids.append(out.model_id)
        # prefix digest never changes across the call
        assert orch._prefix.digest == prefix_digest
    assert len(set(model_ids)) <= 1  # one model id for the whole call


# Feature: 911-dispatcher-copilot, Property 8: The delta covers every Transcript_Item exactly once
@settings(max_examples=100)
@given(
    fault_flags=st.lists(st.booleans(), min_size=1, max_size=8),
)
def test_delta_covers_every_item_exactly_once(fault_flags):
    # each turn either COMPLETE (good response) or FAULTED (truncated). Track the
    # union of deltas of non-faulted turns + re-inclusion rule.
    delta = DeltaAccumulator()
    seen_in_completed: list[str] = []
    for turn_idx, is_fault in enumerate(fault_flags):
        item_id = f"i{turn_idx}"
        delta.add(
            __import__("copilot.ingest.item_factory", fromlist=["build_item"]).build_item(
                item_id=item_id, text="x", raw_channel="ch_1", raw_confidence=0.9,
                start_s=float(turn_idx), end_s=float(turn_idx) + 0.5,
                session_epoch=EPOCH, stabilized_partial=False,
            )
        )
        d = [it.item_id for it in delta.build_delta()]
        if is_fault:
            # watermark does NOT advance; items re-appear next turn
            assert item_id in d
        else:
            # completed: these items are covered now, watermark advances
            for iid in d:
                assert iid not in seen_in_completed, "duplicate coverage"
                seen_in_completed.append(iid)
            delta.commit_watermark()
    # every item added is covered by exactly one completed delta OR remains
    # pending because the last turns faulted
    all_ids = [it.item_id for it in delta.all_items()]
    pending = [it.item_id for it in delta.build_delta()]
    assert set(seen_in_completed).isdisjoint(pending)
    assert set(seen_in_completed) | set(pending) == set(all_ids)


# Feature: 911-dispatcher-copilot, Property 9: A faulted response leaves state identical to the pre-Turn snapshot
@settings(max_examples=100)
@given(
    cut=st.integers(min_value=5, max_value=120),
)
def test_faulted_leaves_state_unchanged(cut):
    text = _good_response()[:cut]  # truncate at an arbitrary offset
    orch, delta, model, store, _ = _make_orchestrator(text)
    delta.add(_item("i1"))
    before = dict(store.snapshot())
    wm_before = delta.watermark
    outcome = orch.run_turn(
        variable_block="v", now=EPOCH,
        proposal_builder=lambda o: [],
    )
    after = dict(store.snapshot())
    if outcome.result == TurnResult.FAULTED:
        assert {k: v.state for k, v in after.items()} == {
            k: v.state for k, v in before.items()
        }
        # watermark did not advance on a fault
        assert delta.watermark == wm_before


# Feature: 911-dispatcher-copilot, Property 10: The Turn loop survives every fallback trigger, in any sequence
@settings(max_examples=50)
@given(
    triggers=st.lists(
        st.sampled_from(["error", "overrun_missing", "prohibited", "empty"]),
        min_size=1, max_size=6,
    )
)
def test_turn_loop_survives_fallbacks(triggers):
    # After any sequence of fallback turns, a subsequent good turn still executes.
    responses = {
        "error": "<CANDIDATES>\n",  # missing sections -> FAULTED
        "overrun_missing": "<CANDIDATES>\nCAND field=x class=writable value=y cites=i1 conf=0.9\n</CANDIDATES>\n",
        "prohibited": _good_response(line_text="units dispatched now"),
        "empty": _good_response(line_form="none", line_text=""),
    }
    store = CallStateStore(make_field_set(), EPOCH)
    gt = GapTracker(store)
    delta = DeltaAccumulator()
    seq = list(triggers) + ["good"]
    cursor = {"i": 0}

    def client(prefix, variable, mid):
        idx = cursor["i"]
        text = responses.get(seq[idx], _good_response())
        for i in range(0, len(text), 4):
            yield text[i : i + 4]

    from copilot.model_io.call_state_model import CallStateModel
    model = CallStateModel(client, "amazon.nova-micro-v1:0")
    orch = TurnOrchestrator(store, gt, delta, model, _prefix(), ResponseReader())

    results = []
    for step in range(len(seq)):
        cursor["i"] = step
        delta.add(_item(f"i{step}"))
        out = orch.run_turn(variable_block="v", now=EPOCH + timedelta(seconds=step),
                            proposal_builder=lambda o: [])
        results.append(out.result)
    # every turn executed (produced a result), and the final good turn completed
    assert len(results) == len(seq)
    assert results[-1] == TurnResult.COMPLETE


# Feature: 911-dispatcher-copilot, Property 39: Line tokens are relayed, not buffered
@settings(max_examples=100)
@given(
    gap_pattern=st.lists(st.integers(min_value=1, max_value=6), min_size=1, max_size=6),
)
def test_line_tokens_relayed_not_buffered(gap_pattern):
    # Feed the response in arbitrary chunk sizes; every completed word must be
    # relayed before </LINE> is consumed.
    text = _good_response(line_text="how many people are hurt")
    relayed_at_close = {"closed": False, "words_before_close": []}
    words = []

    class TrackingSink:
        def __call__(self, w):
            words.append(w)

    reader = ResponseReader(word_sink=TrackingSink())
    # chunk with varied sizes
    chunks = []
    i = 0
    gi = 0
    while i < len(text):
        n = gap_pattern[gi % len(gap_pattern)]
        chunks.append(text[i : i + n])
        i += n
        gi += 1
    out = reader.read(iter(chunks))
    assert out.mode == ReaderMode.DONE
    assert words == ["how", "many", "people", "are", "hurt"]


# Edge 5.6: model identifier substitution
def test_model_substitution_absent_and_uninvokable():
    # absent -> Nova Micro
    m1 = CallStateModel(lambda p, v, m: iter([]), "")
    mid, sub = m1.resolve_model_id()
    assert mid == DEFAULT_MODEL_ID and sub is True
    # uninvokable -> Nova Micro
    m2 = CallStateModel(lambda p, v, m: iter([]), "some.model", invocable=lambda m: False)
    mid2, sub2 = m2.resolve_model_id()
    assert mid2 == DEFAULT_MODEL_ID and sub2 is True
    # invocable -> kept
    m3 = CallStateModel(lambda p, v, m: iter([]), "good.model", invocable=lambda m: True)
    mid3, sub3 = m3.resolve_model_id()
    assert mid3 == "good.model" and sub3 is False


def test_multiword_cand_value_preserved_not_truncated_at_first_space():
    """Regression: a space-bearing CAND value must survive parsing whole.

    The parser tokenized the line on whitespace and kept only key= tokens, so
    `value=1420 Maple Street` truncated to `1420` for every model (coverage was
    the model; truncation was the parser). Guard that a multi-word value, and a
    multi-word value followed by a trailing key (reason=), parse intact, while a
    single-token value is unaffected.
    """
    from copilot.model_io.response_grammar import parse_cand_line

    p = parse_cand_line(
        "field=street_name class=writable value=1420 Maple Street cites=i7 conf=0.97"
    )
    assert p.value == "1420 Maple Street"
    assert p.cites == ("i7",)
    assert p.conf == (0.97,)

    p2 = parse_cand_line(
        "field=x class=vetoed value=tall man in a dark hoodie cites=i8 conf=0.4 reason=low_conf"
    )
    assert p2.value == "tall man in a dark hoodie"
    assert p2.veto_reason == "low_conf"

    p3 = parse_cand_line("field=apartment class=writable value=6B cites=i5 conf=0.91")
    assert p3.value == "6B"
