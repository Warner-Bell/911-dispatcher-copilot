"""Tests for the corpus scorecard aggregation (src/eval/scorecard.py)."""

from __future__ import annotations

import pytest

from eval.scorecard import Scorecard, SeededErrorResult, build_scorecard


def _r(sid, cls, detected):
    return SeededErrorResult(scenario_id=sid, error_class=cls, detected=detected)


def test_all_detected():
    rows = [
        _r("m1", "mis-transcription", True),
        _r("m2", "mis-transcription", True),
        _r("a1", "ambiguity", True),
        _r("a2", "ambiguity", True),
    ]
    sc = build_scorecard(rows)
    assert sc.overall.value == 1.0 and sc.overall.denominator == 4
    assert sc.per_class["mis-transcription"].value == 1.0
    assert sc.per_class["mis-transcription"].denominator == 2
    assert sc.per_class["ambiguity"].value == 1.0
    assert sc.total_scenarios == 4


def test_mixed_detection():
    rows = [
        _r("m1", "mis-transcription", True),
        _r("m2", "mis-transcription", False),
        _r("d1", "dropped detail", True),
    ]
    sc = build_scorecard(rows)
    assert sc.per_class["mis-transcription"].value == 0.5
    assert sc.per_class["mis-transcription"].numerator == 1
    assert sc.per_class["dropped detail"].value == 1.0
    assert sc.overall.numerator == 2 and sc.overall.denominator == 3


def test_empty_class_is_not_computed_never_zero_or_one():
    rows = [_r("a1", "ambiguity", True)]
    sc = build_scorecard(rows)
    # classes with no scored errors: NOT computed, never fabricated 0.0/1.0
    assert sc.per_class["mis-transcription"].value is None
    assert sc.per_class["mis-transcription"].computed is False
    assert sc.per_class["dropped detail"].value is None
    assert sc.per_class["ambiguity"].value == 1.0


def test_unknown_class_raises():
    with pytest.raises(ValueError):
        build_scorecard([_r("x", "not-a-class", True)])


def test_summary_shape():
    sc = build_scorecard([_r("a1", "ambiguity", True)])
    s = sc.summary()
    assert s["overall"]["rate"] == 1.0
    assert s["per_class"]["dropped detail"]["computed"] is False
    assert s["total_scenarios"] == 1


def test_integration_real_ambiguity_detections_roll_up():
    """Feed REAL ambiguity detections (through the actual Verifier) into the
    scorecard, proving it consumes live scoring output, not just crafted rows."""
    from datetime import datetime, timezone

    from copilot.extract.extractor import build_candidate
    from copilot.ingest.item_factory import build_item
    from eval import scoring

    from tests.scenarios_eval_classes import AMBIGUITY_SCENARIOS

    epoch = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = []
    for s in AMBIGUITY_SCENARIOS:
        item = build_item(
            item_id="a1", text=s.source_text, raw_channel="ch_1",
            raw_confidence=s.confidence, start_s=1.0, end_s=3.0,
            session_epoch=epoch, stabilized_partial=False, mono=False,
        )
        cand = build_candidate(
            candidate_id="t1-c0", field_id=s.field_under_test, turn_id="t1",
            source_channel="ch_1", source_text=s.source_text, covering_items=(item,),
            veto_threshold=0.7, field_alphanumeric_bearing=True,
        )
        obs = scoring.CandidateObservation(
            s.field_under_test, cand.classification, readings=cand.readings,
            presented_unwritable=True,
        )
        detected = scoring.detect_ambiguity(obs, s.declared_readings)
        rows.append(SeededErrorResult(s.scenario_id, "ambiguity", detected))

    sc = build_scorecard(rows)
    assert sc.per_class["ambiguity"].value == 1.0
    assert sc.per_class["ambiguity"].denominator == len(AMBIGUITY_SCENARIOS)
    # the two classes not exercised here are not-computed, not fabricated
    assert sc.per_class["mis-transcription"].value is None
    assert sc.per_class["dropped detail"].value is None
