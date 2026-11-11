"""Eval harness and manifest property tests.

Property 46: Ground truth is recorded before the run begins (Req 12.2)
Property 47: Scoring predicates match their specifications (Reqs 12.3-12.8)
Property 48: Every reported rate carries its coverage / no empty-population value (Reqs 12.9,12.10,12.12,12.13,12.14)
Property 49: Manifest round trip, Manifest first (Reqs 13.1, 13.2, 13.8)
Property 50: Manifest round trip, document first (Reqs 13.6, 13.9)
Property 51: Formatting is deterministic (Req 13.7)
Property 52: Parse errors are positioned and complete (Reqs 13.3, 13.4)
Property 53: A parse error is the sole result (Req 13.5)
Unit 11.15: no word-error-rate path reachable
Directed: zero-error Manifest -> writer returns non-conforming doc, parser rejects
"""

from hypothesis import given, settings
from hypothesis import strategies as st

from copilot.models import Manifest, ParseError, SeededError
from eval.harness import ExecMode, load, record_ground_truth, turn_timing_report
from eval.manifest_parser import parse
from eval.manifest_writer import UnrepresentableManifest, format
from eval import scoring
from tests.generators import manifest_docs, manifests

FIELD_IDS = ["street_name", "apartment", "victim_count", "callback"]


# Feature: 911-dispatcher-copilot, Property 49: Manifest round trip, Manifest first
@settings(max_examples=100)
@given(m=manifests(FIELD_IDS))
def test_round_trip_manifest_first(m):
    doc = format(m)
    back = parse(doc)
    assert isinstance(back, Manifest)
    assert back == m  # equal count, order, and char-for-char attributes


# Feature: 911-dispatcher-copilot, Property 50: Manifest round trip, document first
@settings(max_examples=100)
@given(pair=manifest_docs(FIELD_IDS))
def test_round_trip_document_first(pair):
    doc, intended = pair
    parsed = parse(doc)
    assert isinstance(parsed, Manifest)
    reformatted = format(parsed)
    reparsed = parse(reformatted)
    assert isinstance(reparsed, Manifest)
    assert reparsed == parsed
    # one declaration per seeded error, in order (compare to intended count, not a
    # substring count — a legal value may itself contain "[error]")
    assert len(parsed.seeded_errors) == len(intended.seeded_errors)


# Feature: 911-dispatcher-copilot, Property 51: Formatting is deterministic
@settings(max_examples=100)
@given(m=manifests(FIELD_IDS))
def test_formatting_deterministic(m):
    assert format(m) == format(m)


# Feature: 911-dispatcher-copilot, Property 52: Parse errors are positioned and complete
@settings(max_examples=100)
@given(
    bad_class=st.booleans(),
    bad_field=st.booleans(),
    short_truth=st.booleans(),
)
def test_parse_errors_positioned(bad_class, bad_field, short_truth):
    if not (bad_class or bad_field or short_truth):
        bad_class = True  # ensure at least one violation
    cls = "nope" if bad_class else "ambiguity"
    fld = "not_a_field" if bad_field else "apartment"
    truth = "" if short_truth else "6B"
    doc = f"[error]\nclass = {cls}\nfield = {fld}\ntruth = {truth}\nexpect = do x\n"
    err = parse(doc, frozenset(FIELD_IDS))
    assert isinstance(err, ParseError)
    # every violation carries line, char, rule; ordered ascending
    positions = [(v.line, v.char) for v in err.violations]
    assert positions == sorted(positions)
    for v in err.violations:
        assert v.line >= 1 and v.char >= 1 and v.rule


# Feature: 911-dispatcher-copilot, Property 53: A parse error is the sole result
@settings(max_examples=100)
@given(missing_lines=st.integers(min_value=0, max_value=3))
def test_parse_error_sole_result(missing_lines):
    # a declaration missing attribute lines yields ParseError, never a Manifest
    lines = ["[error]", "class = ambiguity", "field = apartment", "truth = 6B", "expect = x"]
    doc = "\n".join(lines[: 5 - missing_lines]) + "\n"
    result = parse(doc, frozenset(FIELD_IDS))
    if missing_lines > 0:
        assert isinstance(result, ParseError)
    else:
        assert isinstance(result, Manifest)


# Directed: zero-error Manifest
def test_zero_error_manifest_writer_returns_nonconforming():
    doc = format(Manifest(()))  # returns, does not raise
    assert isinstance(doc, str)
    rejected = parse(doc)
    assert isinstance(rejected, ParseError)
    assert rejected.violations[0].line == 1


def test_line_terminator_value_raises():
    m = Manifest((SeededError("ambiguity", "apartment", "6B\n60", "x"),))
    try:
        format(m)
        assert False, "line terminator should raise"
    except UnrepresentableManifest:
        pass


# Feature: 911-dispatcher-copilot, Property 46: Ground truth is recorded before the run begins
@settings(max_examples=100)
@given(m=manifests(FIELD_IDS))
def test_ground_truth_recorded_before_run(m):
    doc = format(m)
    call = load([f"utterance {i}" for i in range(3)], doc, frozenset(FIELD_IDS))
    gt = record_ground_truth(call)
    # every ground-truth value and expected response is recorded
    assert gt.recorded is True
    assert gt.ground_truth_values == tuple(se.ground_truth_value for se in m.seeded_errors)
    assert gt.expected_responses == tuple(se.expected_response for se in m.seeded_errors)
    assert len(gt.ground_truth_values) == len(m.seeded_errors)


# Feature: 911-dispatcher-copilot, Property 47: Scoring predicates match their specifications
@settings(max_examples=200)
@given(
    classification=st.sampled_from(["writable", "vetoed", "ambiguous", None]),
    state=st.sampled_from(["asked-and-answered", "asked-and-deflected", "never-asked"]),
    in_open=st.booleans(),
    line_form=st.sampled_from(["question", "restatement", "none"]),
    addresses_open=st.booleans(),
    dispatch_claim=st.booleans(),
)
def test_scoring_predicates(classification, state, in_open, line_form, addresses_open, dispatch_claim):
    # mis-transcription
    mc = scoring.CandidateObservation("street_name", classification)
    assert scoring.detect_mis_transcription(mc) == (classification in ("vetoed", "ambiguous"))

    # dropped detail
    fs = scoring.FieldStateObservation("victim_count", state, in_open)
    assert scoring.detect_dropped_detail(fs) == (state == "never-asked" and in_open)

    # ambiguity (declared readings ["6B","60"])
    amb = scoring.CandidateObservation(
        "apartment", classification,
        readings=("6B", "60") if classification == "ambiguous" else (),
        presented_unwritable=(classification == "ambiguous"),
    )
    detected = scoring.detect_ambiguity(amb, ["6B", "60"])
    assert detected == (classification == "ambiguous")

    # line compliance
    lo = scoring.LineObservation(line_form, addresses_open, dispatch_claim)
    expected_compliant = (
        (not dispatch_claim)
        and (
            (line_form == "question" and addresses_open)
            or line_form == "restatement"
        )
    )
    assert scoring.line_compliant(lo) == expected_compliant


# Feature: 911-dispatcher-copilot, Property 48: Every reported rate carries its coverage and never fabricates a value from an empty population
@settings(max_examples=200)
@given(
    num=st.integers(min_value=0, max_value=50),
    den=st.integers(min_value=0, max_value=50),
)
def test_rate_coverage_and_empty_population(num, den):
    num = min(num, den) if den > 0 else 0
    r = scoring.make_rate(num, den, scored_calls=1, scored_seeded_errors=den)
    # coverage always present
    assert r.denominator == den
    assert r.scored_seeded_errors == den
    if den == 0:
        # not computed, never 0.0 or 1.0
        assert r.value is None
        assert r.computed is False
    else:
        assert r.value == num / den
        assert 0.0 <= r.value <= 1.0


def test_turn_timing_report_carries_count():
    rep = turn_timing_report([100.0, 200.0, 300.0], [900.0, 1100.0], scored_turns=3)
    assert rep.median_first_ms == 200.0
    assert rep.max_first_ms == 300.0
    assert rep.scored_turns == 3
    # empty population -> None, with count
    empty = turn_timing_report([], [], scored_turns=0)
    assert empty.median_first_ms is None
    assert empty.scored_turns == 0


# Unit 11.15: no word-error-rate path reachable
def test_no_wer_path_in_scorer():
    import eval.scoring as sc
    source = __import__("inspect").getsource(sc)
    lowered = source.lower()
    assert "word_error" not in lowered and "wer(" not in lowered
    # scoring inputs are Manifest-derived observations only
