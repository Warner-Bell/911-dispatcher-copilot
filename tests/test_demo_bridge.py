"""Property 6: Screen candidates are engine candidates (Bridge).

Every `candidate` event carries a `candidate_id` returned by `extract`, and
`present_candidate` was called on it before the event was emitted. Also covers
the empty-LINE path (`line_text == ""`) and the unknown-cite path (a cite that
resolves to no known item is named in `turn.faults`).

# Feature: 911-copilot-demo-surface, Property 6: Screen candidates are engine candidates
Validates: Requirements 7.2, 7.4, 11.9, 11.10
"""

from __future__ import annotations

from datetime import datetime, timezone

import copilot.ingest.item_factory as itf
from copilot.app import build_copilot
from copilot.config import load_config
from copilot.model_io.response_grammar import ParsedCandidate, ParsedLineHeader, ParsedResponse
from copilot.model_io.response_reader import ReaderMode, ReaderOutcome
from copilot.models import FieldDescriptor
from copilot.turn import TurnOutcome, TurnResult

from demo import bridge as demo_bridge

EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _catalog():
    return {"burglary": (
        FieldDescriptor("street_name", "Street", 1, False, "default"),
        FieldDescriptor("apartment", "Apartment", 2, True, "default"),
    )}


def _cp():
    return build_copilot(
        config=load_config({"veto_threshold": 0.7, "alphanumeric_bearing": ["apartment"]}),
        catalog=_catalog(), incident_type="burglary",
        stream_client=lambda p, v, m: iter(()), now=EPOCH,
        all_incident_field_vocab={"burglary": ["street_name", "apartment"]},
    )


def _item(item_id, text, ch="ch_1", conf=0.9, end=1.0):
    return itf.build_item(
        item_id=item_id, text=text, raw_channel=ch, raw_confidence=conf,
        start_s=0.0, end_s=end, session_epoch=EPOCH, stabilized_partial=False,
    )


def _ctx(cp, items_by_id, sink):
    return demo_bridge.BridgeContext(
        cp=cp, required=cp.orchestrator._required, alnum_fields=frozenset({"apartment"}),
        veto_threshold=0.7, dispatch_priority={"street_name": 1, "apartment": 2},
        items_by_id=items_by_id, emit=lambda kind, payload: sink.append((kind, payload)),
    )


def _outcome(candidates, line_form="question", line_field="apartment", line_text="What apartment", cites=("i1",)):
    header = ParsedLineHeader(form=line_form, field_id=line_field, cites=(), attempts=1)
    parsed = ParsedResponse(candidates=list(candidates),
                            state_lines=[], line_header=header)
    return TurnOutcome(TurnResult.COMPLETE,
                       ReaderOutcome(mode=ReaderMode.DONE, parsed=parsed, line_text=line_text),
                       "m", 1)


def test_property_6_screen_candidates_are_engine_candidates():
    cp = _cp()
    item = _item("i1", "Main Street")
    items_by_id = {"i1": item}
    sink: list = []
    ctx = _ctx(cp, items_by_id, sink)

    cand = ParsedCandidate(field_id="street_name", classification="writable", value="Main Street",
                           readings=(), cites=("i1",), conf=(0.9,), veto_reason=None)
    outcome = _outcome([cand])
    demo_bridge.present(outcome, ctx, turn_id="t1", latency_ms=12.0)

    cand_events = [p for k, p in sink if k == "candidate"]
    assert cand_events, "no candidate event emitted"
    for ce in cand_events:
        # candidate_id was produced by extract (turn_id-cN shape) and present_candidate saw it
        assert ce["candidate_id"] in cp.ui.presented_candidates
    # every presented candidate id equals an emitted candidate id
    emitted_ids = {ce["candidate_id"] for ce in cand_events}
    assert emitted_ids == set(cp.ui.presented_candidates.keys())


def test_empty_line_yields_empty_line_text():
    cp = _cp()
    item = _item("i1", "Main Street")
    sink: list = []
    ctx = _ctx(cp, {"i1": item}, sink)
    cand = ParsedCandidate(field_id="street_name", classification="writable", value="Main Street",
                           readings=(), cites=("i1",), conf=(0.9,), veto_reason=None)
    # form none -> line_text emitted as ""
    outcome = _outcome([cand], line_form="none", line_field=None, line_text="ignored")
    demo_bridge.present(outcome, ctx, turn_id="t1")
    turn_ev = next(p for k, p in sink if k == "turn")
    assert turn_ev["line_text"] == ""  # Req 7.10
    assert turn_ev["line_form"] == "none"


def test_unknown_cite_named_in_faults():
    cp = _cp()
    item = _item("i1", "Main Street")
    sink: list = []
    ctx = _ctx(cp, {"i1": item}, sink)
    # cite i9 resolves to no known item -> dropped, named in faults
    cand = ParsedCandidate(field_id="street_name", classification="writable", value="Main Street",
                           readings=(), cites=("i1", "i9"), conf=(0.9,), veto_reason=None)
    outcome = _outcome([cand])
    demo_bridge.present(outcome, ctx, turn_id="t1")
    turn_ev = next(p for k, p in sink if k == "turn")
    assert "unknown-cite:i9" in turn_ev["faults"]


def test_faulted_outcome_emits_faulted_turn_and_state():
    cp = _cp()
    sink: list = []
    ctx = _ctx(cp, {}, sink)
    outcome = TurnOutcome(TurnResult.FAULTED, None, "m", 1, fault_reason="stream ended before </LINE>")
    demo_bridge.present(outcome, ctx, turn_id="t1", latency_ms=5.0)
    kinds = [k for k, _ in sink]
    turn_ev = next(p for k, p in sink if k == "turn")
    assert turn_ev["result"] == "FAULTED"
    assert "stream ended before </LINE>" in turn_ev["faults"]
    assert "state" in kinds and "open_fields" in kinds


def test_state_and_open_fields_emitted_after_candidates():
    cp = _cp()
    item = _item("i1", "Main Street")
    sink: list = []
    ctx = _ctx(cp, {"i1": item}, sink)
    cand = ParsedCandidate(field_id="street_name", classification="writable", value="Main Street",
                           readings=(), cites=("i1",), conf=(0.9,), veto_reason=None)
    demo_bridge.present(_outcome([cand]), ctx, turn_id="t1")
    kinds = [k for k, _ in sink]
    assert kinds.index("turn") < kinds.index("state")
    assert kinds.index("state") < kinds.index("open_fields")
    # candidate emitted between turn and state
    assert kinds.index("turn") < kinds.index("candidate") < kinds.index("state")
