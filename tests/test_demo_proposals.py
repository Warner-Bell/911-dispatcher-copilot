"""Property 3: build_proposals is a pure mapping (engine seam 2).

For any ReaderOutcome, build_proposals returns one StateProposal per CAND line
with the specified fields, and an empty list when there is no CAND line; it
performs no I/O. The two A2 fence cases from tests/test_turn_drive.py are
re-asserted THROUGH build_proposals: with known_item_ids omitted the cited
field moves to asked-and-answered; with an explicit frozenset() nothing moves.

# Feature: 911-copilot-demo-surface, Property 3: build_proposals is a pure mapping
Validates: Requirements 3.3, 3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 17.6
"""

from __future__ import annotations

from datetime import timedelta

from hypothesis import given, settings
from hypothesis import strategies as st

import copilot.ingest.item_factory as itf
from copilot.model_io.call_state_model import CallStateModel
from copilot.model_io.delta import DeltaAccumulator
from copilot.model_io.prompt_builder import build_prefix
from copilot.model_io.response_grammar import ParsedCandidate, ParsedResponse
from copilot.model_io.response_reader import ReaderMode, ReaderOutcome, ResponseReader
from copilot.state.gap_tracker import GapTracker
from copilot.state.proposals import build_proposals
from copilot.state.store import CallStateStore
from copilot.turn import TurnOrchestrator, TurnResult

from tests.helpers import EPOCH, make_field_set


# --- Property 3: pure mapping ----------------------------------------------


_CLASSES = ("writable", "vetoed", "ambiguous")


def _cand(field_id, cls, cites):
    if cls == "ambiguous":
        return ParsedCandidate(field_id=field_id, classification="ambiguous", value=None,
                               readings=("a", "b"), cites=tuple(cites), conf=(), veto_reason=None)
    if cls == "writable":
        return ParsedCandidate(field_id=field_id, classification="writable", value="v",
                               readings=(), cites=tuple(cites), conf=(), veto_reason=None)
    return ParsedCandidate(field_id=field_id, classification="vetoed", value="v",
                           readings=(), cites=tuple(cites), conf=(), veto_reason="low_conf")


_field_ids = st.sampled_from(["street_number", "street_name", "callback_phone", "city", "caller_name"])
_cites = st.lists(st.sampled_from(["i1", "i2", "i3"]), max_size=3)


@st.composite
def _outcomes(draw):
    cands = draw(st.lists(
        st.builds(_cand, field_id=_field_ids, cls=st.sampled_from(_CLASSES), cites=_cites),
        max_size=5,
    ))
    states = draw(st.lists(
        st.tuples(_field_ids,
                  st.sampled_from(["asked-and-answered", "asked-and-deflected", "never-asked"]),
                  _cites.map(tuple)),
        max_size=5,
    ))
    parsed = ParsedResponse(candidates=list(cands), state_lines=list(states))
    return ReaderOutcome(mode=ReaderMode.DONE, parsed=parsed)


@settings(max_examples=200, deadline=None)
@given(outcome=_outcomes())
def test_build_proposals_pure_mapping(outcome):
    asked: set[str] = set()
    proposals = build_proposals(outcome, asked)

    # one StateProposal per CAND line, in order (Req 3.4)
    assert len(proposals) == len(outcome.parsed.candidates)
    for p, c in zip(proposals, outcome.parsed.candidates):
        assert p.field_id == c.field_id
        assert p.classification == c.classification
        assert p.source_channel == "ch_1"
        assert p.citing_item_ids == tuple(c.cites)
        # asked_on_ch0 reflects whether an "asked*" STATE line named the field (Req 3.3)
        assert p.asked_on_ch0 == (c.field_id in asked)

    # every field with an "asked*" STATE line is in the asked set (Req 3.3)
    for fid, state, _ in outcome.parsed.state_lines:
        if state.startswith("asked"):
            assert fid in asked


@settings(max_examples=100, deadline=None)
@given(states=st.lists(st.tuples(_field_ids,
                                 st.sampled_from(["asked-and-answered", "never-asked"]),
                                 st.just(())), max_size=5))
def test_no_cand_line_returns_empty(states):
    outcome = ReaderOutcome(mode=ReaderMode.DONE,
                            parsed=ParsedResponse(candidates=[], state_lines=list(states)))
    assert build_proposals(outcome, set()) == []  # Req 3.5


def test_asked_state_line_marks_field_before_cand_evaluated():
    # STATE asked line for a field, and a CAND line for the same field: asked_on_ch0 True
    parsed = ParsedResponse(
        candidates=[_cand("street_number", "vetoed", ["i1"])],
        state_lines=[("street_number", "asked-and-deflected", ())],
    )
    outcome = ReaderOutcome(mode=ReaderMode.DONE, parsed=parsed)
    props = build_proposals(outcome, set())
    assert props[0].asked_on_ch0 is True


# --- The two A2 fence cases, re-asserted THROUGH build_proposals ------------
#
# Mirrors tests/test_turn_drive.py's two known_item_ids fence tests, but the
# proposal builder is the real copilot.state.proposals.build_proposals.


def _item(item_id):
    return itf.build_item(
        item_id=item_id, text="Main", raw_channel="ch_1", raw_confidence=0.9,
        start_s=0.0, end_s=1.0, session_epoch=EPOCH, stabilized_partial=False,
    )


def _resp(field_id="street_name"):
    return (
        "<CANDIDATES>\n"
        f"CAND field={field_id} class=writable value=Main cites=i1 conf=0.9\n"
        "CTX text=x\n"
        "</CANDIDATES>\n"
        "<STATE>\n"
        f"FIELD field={field_id} state=asked-and-answered cites=i1\n"
        "</STATE>\n"
        "<LINE form=question field=victim_count cites= attempts=1>\n"
        "How many hurt\n"
        "</LINE>\n"
    )


def _orch():
    store = CallStateStore(make_field_set(), EPOCH)
    holder = {"text": _resp()}

    def client(prefix, variable, mid):
        t = holder["text"]
        for i in range(0, len(t), 4):
            yield t[i : i + 4]

    model = CallStateModel(client, "amazon.nova-micro-v1:0")
    prefix = build_prefix(all_incident_field_vocab={"medical": ["a"]}, veto_threshold=0.7,
                          deflection_window_s=10.0, grammar_spec="g")
    delta = DeltaAccumulator()
    orch = TurnOrchestrator(store, GapTracker(store), delta, model, prefix, ResponseReader(),
                            required=make_field_set(), dispatch_priority={})
    return orch, delta, store


def test_a2_fence_omitted_known_item_ids_moves_field_through_build_proposals():
    orch, delta, store = _orch()
    delta.add(_item("i1"))
    asked: set[str] = set()
    out = orch.drive_turn(now=EPOCH + timedelta(seconds=1),
                          proposal_builder=lambda o: build_proposals(o, asked))  # omitted
    assert out.result is TurnResult.COMPLETE
    assert store.snapshot()["street_name"].state == "asked-and-answered"  # Req 3.8


def test_a2_fence_explicit_empty_known_item_ids_moves_nothing_through_build_proposals():
    orch, delta, store = _orch()
    delta.add(_item("i1"))
    asked: set[str] = set()
    out = orch.drive_turn(now=EPOCH + timedelta(seconds=1),
                          proposal_builder=lambda o: build_proposals(o, asked),
                          known_item_ids=frozenset())  # explicit empty
    assert out.result is TurnResult.COMPLETE
    assert store.snapshot()["street_name"].state == "never-asked"  # Req 3.9
