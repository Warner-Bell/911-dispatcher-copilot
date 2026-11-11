"""Coordinator and phraseology property tests.

Property 28: Every Suggested_Line is a question or a restatement, correctly
             selected and bounded (Reqs 7.1, 7.4, 7.5, 7.7, 7.8)
Property 29: No delivered line asserts dispatch status (Reqs 7.2, 7.9)
Property 30: Restatements introduce no content the citation does not support (Req 7.3)
Property 31: The Dispatcher_UI is the only destination for a Suggested_Line (Req 7.6)
Property 32: Arbitration emits one line and discards the rest unseen (Reqs 8.1-8.4)
Property 34: A superseding ch_0 item always stops delivery; slow stop recorded (Reqs 9.3, 9.9)
Property 35: Aborting a line retains candidates and confirmation state (Req 9.8)
"""

from datetime import datetime, timedelta, timezone

from hypothesis import given, settings
from hypothesis import strategies as st

from copilot.coordinator import (
    AbortReason,
    CandidateLine,
    Coordinator,
    rank_candidate_lines,
)
from copilot.models import FieldCandidate, TranscriptItem
from copilot.phraseology.selection import MAX_WORDS, compose
from copilot.phraseology.screen import ProhibitedScreen
from copilot.model_io.response_reader import ResponseReader, ReaderMode

EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _cand(field_id="street_name", cls="writable", value="Main"):
    return FieldCandidate(
        candidate_id=f"c-{field_id}", field_id=field_id, turn_id="t1",
        source_channel="ch_1", source_text=value, citing_item_ids=("i1",),
        covering_confidences=(0.9,), classification=cls,
        value=value if cls != "ambiguous" else None,
        readings=() if cls != "ambiguous" else ("0", "O"),
    )


# Feature: 911-dispatcher-copilot, Property 28: Every Suggested_Line is a question or a restatement, correctly selected and bounded
@settings(max_examples=200)
@given(
    ambiguous=st.booleans(),
    restatable=st.booleans(),
    open_list=st.lists(st.sampled_from(["a", "b", "c"]), max_size=3, unique=True),
)
def test_phraseology_form_selection(ambiguous, restatable, open_list):
    readings = ["100 Main", "110 Main"] if ambiguous else None
    restate = "fire at the school" if restatable else None
    res = compose(
        ambiguous_location_readings=readings,
        restatable_ch1_text=restate,
        restatable_ch1_item_ids=("i1",) if restatable else (),
        open_field_list=open_list,
    )
    # bounded at 25 words
    assert len(res.text.split()) <= MAX_WORDS

    if ambiguous:
        assert res.form == "question"
        # presents every reading
        for r in readings:
            assert r in res.text
    elif restatable:
        assert res.form == "restatement"
    elif open_list:
        assert res.form == "question"
        assert res.addressed_field_id == open_list[0]  # first open field
    else:
        # nothing to say -> no line, records zero delivered
        assert res.form == "none"
        assert res.text == ""
        assert res.addressed_field_id is None


# Feature: 911-dispatcher-copilot, Property 29: No delivered line asserts dispatch status
@settings(max_examples=200)
@given(
    prohibited=st.sampled_from([
        "officers are en route",
        "units dispatched now",
        "help is on the way",
        "they will arrive in five minutes",
        "responding immediately",
    ]),
    prefix=st.sampled_from(["", "okay ", "please stay on ", "the "]),
)
def test_no_delivered_line_asserts_dispatch(prohibited, prefix):
    # a prohibited phrase arriving mid-stream must never be fully painted
    line_text = prefix + prohibited
    response = (
        "<CANDIDATES>\nCAND field=x class=vetoed value=y cites=i1 conf=0.1 reason=low_conf\n</CANDIDATES>\n"
        "<STATE>\nFIELD field=x state=never-asked cites=\n</STATE>\n"
        f"<LINE form=question field=x cites= attempts=1>\n{line_text}\n</LINE>\n"
    )
    words = []
    reader = ResponseReader(word_sink=words.append)
    chunks = [response[i : i + 3] for i in range(0, len(response), 3)]
    out = reader.read(iter(chunks))
    assert out.mode == ReaderMode.ABORTED
    assert out.abort_reason.value == "prohibited_assertion"
    # the completed prohibited phrase never appears in the relayed words
    screen = ProhibitedScreen()
    assert not screen.is_prohibited(" ".join(words))


# Feature: 911-dispatcher-copilot, Property 30: Restatements introduce no content the citation does not support
@settings(max_examples=100)
@given(fact=st.sampled_from(["fire at the school", "man down", "car in the water"]))
def test_restatement_cites_supporting_items(fact):
    res = compose(
        ambiguous_location_readings=None,
        restatable_ch1_text=fact,
        restatable_ch1_item_ids=("i1", "i2"),
        open_field_list=[],
    )
    assert res.form == "restatement"
    assert res.citing_item_ids == ("i1", "i2")  # non-empty citation
    # restated content is a normalization of the cited text
    from copilot.verify.normalization import normalizations
    assert normalizations(fact)[0] in res.text


# Feature: 911-dispatcher-copilot, Property 32: Arbitration emits one line and discards the rest unseen
@settings(max_examples=200)
@given(
    n=st.integers(min_value=0, max_value=5),
    open_list=st.lists(st.sampled_from(["a", "b", "c", "d"]), max_size=4, unique=True),
)
def test_arbitration_one_line(n, open_list):
    coord = Coordinator("t1")
    lines = []
    for i in range(n):
        fid = open_list[i % len(open_list)] if open_list else None
        lines.append(
            CandidateLine(text=f"line {i}", form="question", addressed_field_id=fid,
                          cited_ch1_end_s=float(i), composition_attempts=1)
        )
    cands = (_cand(),)
    emission = coord.emit(lines, cands, open_list)
    # always emits the candidate set (atomic), incl empty
    assert emission.candidates == cands
    if n == 0:
        assert emission.suggested_line is None
    else:
        assert emission.suggested_line is not None
        # the emitted line is the top-ranked one
        ranked = rank_candidate_lines(lines, open_list)
        assert emission.suggested_line.text == ranked[0].text


# Feature: 911-dispatcher-copilot, Property 34: A superseding ch_0 item always stops delivery, and a slow stop is recorded rather than excused
@settings(max_examples=200)
@given(
    offset_ms=st.floats(min_value=-500.0, max_value=500.0),
    stop_latency_ms=st.floats(min_value=0.0, max_value=2000.0),
)
def test_supersede_always_stops_and_records(offset_ms, stop_latency_ms):
    coord = Coordinator("t1")
    first_token_at = EPOCH + timedelta(seconds=1)
    coord.mark_first_token(first_token_at)

    ch0_start = first_token_at + timedelta(milliseconds=offset_ms)
    item = TranscriptItem(
        item_id="d1", text="hold on", channel="ch_0", confidence=0.9,
        start_s=0.0, end_s=1.0, start_wall=ch0_start, end_wall=ch0_start,
        stabilized_partial=False, attribution="channel-id", diarization_caveat=None,
    )
    superseded = coord.is_superseded_by(item)
    # supersede iff start >= first-token instant
    assert superseded == (ch0_start >= first_token_at)

    if superseded:
        breaches = []
        coord2 = Coordinator("t1", async_submit=breaches.append)
        coord2.mark_first_token(first_token_at)
        req_at = ch0_start
        comp_at = ch0_start + timedelta(milliseconds=stop_latency_ms)
        rec = coord2.abort_line(
            AbortReason.CH0_SUPERSEDE, stop_requested_at=req_at, stop_completed_at=comp_at
        )
        # the stop ALWAYS completes
        assert coord2.stopped is True
        # breach biconditional: recorded iff elapsed > 250 ms
        expected_breach = stop_latency_ms > 250.0
        assert rec.is_breach == expected_breach
        assert (len(breaches) == 1) == expected_breach


# Feature: 911-dispatcher-copilot, Property 35: Aborting a line retains the Turn's candidates and their confirmation state
@settings(max_examples=100)
@given(
    reason=st.sampled_from(list(AbortReason)),
    n=st.integers(min_value=0, max_value=4),
)
def test_abort_retains_candidates(reason, n):
    coord = Coordinator("t1")
    cands = tuple(_cand(field_id=f"f{i}") for i in range(n))
    coord.mark_first_token(EPOCH)
    coord.emit([], cands, [])
    before = coord.retained_candidates
    coord.abort_line(reason, stop_requested_at=EPOCH, stop_completed_at=EPOCH + timedelta(milliseconds=10))
    # candidates + their state unchanged across the abort
    assert coord.retained_candidates == before == cands
