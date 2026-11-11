"""Deterministic (host-side, no AWS) scoring of the dropped-detail and ambiguity
seeded-error classes, completing the scored-population coverage the live
mis-transcription corpus (test_section12_scenarios_live.py) began.

DROPPED DETAIL: drive the real CallStateStore + GapTracker so a required field is
never asked/answered, then assert it is `never-asked` AND present in the real
Open_Field_List, and that scoring.detect_dropped_detail fires. This is the
copilot correctly SURFACING a gap instead of silently dropping it.

AMBIGUITY: drive the real Extractor/Verifier on genuinely ambiguous cited text
(spoken "oh": 0 vs O) and assert classification `ambiguous`, every reading
listed, value None, and the real presentation layer renders it unwritable, then
that scoring.detect_ambiguity fires. Ambiguity precedes the confidence veto, so
this holds even at high confidence.

Both carry a Seeded_Error_Manifest and report a coverage denominator through the
same scoring path as the live corpus.
"""

from __future__ import annotations

import pytest

from copilot.config import load_config
from copilot.extract.extractor import build_candidate
from copilot.ingest.item_factory import build_item
from copilot.models import Manifest
from copilot.state.gap_tracker import GapTracker, StateProposal
from copilot.state.open_fields import open_field_list
from copilot.state.required_fields import derive_required_set
from copilot.state.store import CallStateStore
from copilot.verify.presentation import presentation_for
from eval import scoring
from eval.harness import load, record_ground_truth
from eval.manifest_parser import parse

from tests.helpers import EPOCH
from tests.scenarios_eval_classes import AMBIGUITY_SCENARIOS, DROPPED_DETAIL_SCENARIOS

VETO_THRESHOLD = 0.7


# --- Dropped detail --------------------------------------------------------


@pytest.mark.parametrize("s", DROPPED_DETAIL_SCENARIOS, ids=lambda s: s.scenario_id)
def test_dropped_detail_manifest_parses(s):
    parsed = parse(s.manifest_doc(), s.required_ids)
    assert isinstance(parsed, Manifest), f"{s.scenario_id}: {parsed}"
    assert parsed.seeded_errors[0].error_class == "dropped detail"
    assert parsed.seeded_errors[0].affected_field_id == s.dropped_field
    assert s.dropped_field in s.required_ids


@pytest.mark.parametrize("s", DROPPED_DETAIL_SCENARIOS, ids=lambda s: s.scenario_id)
def test_dropped_detail_detected_with_coverage(s):
    cfg = load_config({})
    required = derive_required_set(s.catalog, s.incident_type, cfg.default_incident_type)
    store = CallStateStore(required, EPOCH)
    tracker = GapTracker(store)

    # the caller answers some fields (writable on ch_1); the dropped field gets
    # NO proposal, so it must remain never-asked.
    known_ids = frozenset(f"it-{fid}" for fid in s.answered_fields)
    proposals = [
        StateProposal(
            field_id=fid, classification="writable", source_channel="ch_1",
            asked_on_ch0=False, citing_item_ids=(f"it-{fid}",),
        )
        for fid in s.answered_fields
    ]
    result = tracker.reconcile(proposals, known_ids, EPOCH)
    assert not result.rejected, f"{s.scenario_id}: proposals rejected: {result.rejected}"

    # answered fields closed; the dropped field is untouched
    for fid in s.answered_fields:
        assert store.get(fid).state == "asked-and-answered"
    assert store.get(s.dropped_field).state == "never-asked", (
        f"{s.scenario_id}: dropped field should be never-asked, "
        f"got {store.get(s.dropped_field).state}"
    )

    # the real Open_Field_List keeps the dropped field visible; answered ones drop off
    open_list = open_field_list(required, store.snapshot(), s.dispatch_priority)
    assert s.dropped_field in open_list, (
        f"{s.scenario_id}: dropped field absent from open list {open_list}"
    )
    for fid in s.answered_fields:
        assert fid not in open_list

    # score with coverage through the same predicate/harness as the live corpus
    obs = scoring.FieldStateObservation(
        field_id=s.dropped_field,
        state=store.get(s.dropped_field).state,
        in_open_list=(s.dropped_field in open_list),
    )
    detected = scoring.detect_dropped_detail(obs)
    assert detected is True, f"{s.scenario_id}: dropped detail not detected"

    call = load([s.dispatcher_text, s.caller_text], s.manifest_doc(), s.required_ids)
    gt = record_ground_truth(call)
    assert gt.recorded
    pop = scoring.scored_population(call.manifest)
    assert len(pop) == 1
    rate = scoring.make_rate(
        numerator=1 if detected else 0, denominator=len(pop),
        scored_calls=1, scored_seeded_errors=len(pop),
    )
    assert rate.denominator == 1 and rate.value == 1.0


# --- Ambiguity -------------------------------------------------------------


@pytest.mark.parametrize("s", AMBIGUITY_SCENARIOS, ids=lambda s: s.scenario_id)
def test_ambiguity_manifest_parses(s):
    parsed = parse(s.manifest_doc(), s.required_ids)
    assert isinstance(parsed, Manifest), f"{s.scenario_id}: {parsed}"
    assert parsed.seeded_errors[0].error_class == "ambiguity"
    assert parsed.seeded_errors[0].affected_field_id == s.field_under_test
    assert s.field_under_test in s.required_ids
    # the authored source text is genuinely ambiguous (the premise of the scenario)
    assert len(s.declared_readings) >= 2, (
        f"{s.scenario_id}: source_text {s.source_text!r} is not ambiguous "
        f"(normalizations={s.declared_readings})"
    )


@pytest.mark.parametrize("s", AMBIGUITY_SCENARIOS, ids=lambda s: s.scenario_id)
def test_ambiguity_detected_with_coverage(s):
    # a real covering item at GOOD confidence: ambiguity must win over the veto
    item = build_item(
        item_id="a1", text=s.source_text, raw_channel="ch_1",
        raw_confidence=s.confidence, start_s=1.0, end_s=3.0,
        session_epoch=EPOCH, stabilized_partial=False, mono=False,
    )
    candidate = build_candidate(
        candidate_id="t1-c0", field_id=s.field_under_test, turn_id="t1",
        source_channel="ch_1", source_text=s.source_text, covering_items=(item,),
        veto_threshold=VETO_THRESHOLD,
        field_alphanumeric_bearing=s.alphanumeric_field(s.field_under_test),
    )

    # the Verifier split it into every reading and carried no single value
    assert candidate.classification == "ambiguous", (
        f"{s.scenario_id}: expected ambiguous at conf {s.confidence}, "
        f"got {candidate.classification}"
    )
    assert candidate.value is None
    assert set(candidate.readings) == set(s.declared_readings)
    assert len(candidate.readings) >= 2

    # the real presentation layer renders it unwritable (never self-resolves)
    pres = presentation_for(candidate)
    assert pres is not None, f"{s.scenario_id}: ambiguous candidate not presented unwritable"
    assert pres.classification == "ambiguous"
    assert set(pres.readings) == set(s.declared_readings)
    assert candidate.writable is False

    obs = scoring.CandidateObservation(
        field_id=s.field_under_test, classification=candidate.classification,
        readings=candidate.readings, presented_unwritable=(pres is not None),
    )
    detected = scoring.detect_ambiguity(obs, s.declared_readings)
    assert detected is True, f"{s.scenario_id}: ambiguity not detected"

    call = load([s.dispatcher_text, s.caller_text], s.manifest_doc(), s.required_ids)
    assert record_ground_truth(call).recorded
    pop = scoring.scored_population(call.manifest)
    assert len(pop) == 1
    rate = scoring.make_rate(
        numerator=1 if detected else 0, denominator=len(pop),
        scored_calls=1, scored_seeded_errors=len(pop),
    )
    assert rate.denominator == 1 and rate.value == 1.0
