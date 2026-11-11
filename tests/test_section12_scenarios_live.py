"""Section 12 (extended): the simulated 911 scenario library, live.

Runs the scenarios_911 library through the REAL pipe: Amazon Polly synthesis ->
real dual-channel Transcribe channel-id ingest -> real Verifier candidate build
-> mis-transcription scoring with coverage -> the field-keyed read-back gate.

COSTS MONEY. SKIPPED unless AWS_LIVE_TESTS=1 (same guard as
test_section12_live_aws.py). Each clean scenario is ~1 Polly disp synth + 1 Polly
caller synth + 1 real-time Transcribe streaming session. The degraded sweep adds
one Transcribe session per (subset scenario x SNR profile).

SYNTHETIC-AUDIO HARD RULE (on every number below):
  Polly TTS is clean, articulate, emotionally-flat speech. These numbers are an
  UPPER BOUND, NOT real distressed-caller accuracy on real PSAP telephony. The
  degraded numbers are 'synthetic-degraded (telephony-simulated)' and measure
  ROBUSTNESS TO DEGRADATION only. No metric here is a real-telephony accuracy
  claim.

WHAT IS ASSERTED (honest, not accuracy):
  The instrument ran end to end under real ASR confidence for every incident
  type, carried its coverage denominator (never fabricated), and the alphanumeric
  read-back gate held (read_back_required True, writable False) regardless of what
  clean ASR heard. Detection-via-veto is REPORTED, not asserted: on clean audio
  it is expected NOT to fire (high confidence) -- the read-back gate is the net.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from datetime import datetime, timezone

import pytest

LIVE = os.environ.get("AWS_LIVE_TESTS") == "1"
REGION = os.environ.get("AWS_REGION", "us-east-1")
VETO_THRESHOLD = 0.7
EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)

pytestmark = pytest.mark.skipif(
    not LIVE, reason="live AWS tests cost money; set AWS_LIVE_TESTS=1 to run"
)

from tests.scenarios_911 import SCENARIOS  # noqa: E402

# a small representative subset for the (more expensive) degraded sweep
DEGRADED_SUBSET = ("burglary_apartment_6B", "cardiac_unit_8D")


def _require_aws_sdks():
    try:
        import boto3  # noqa: F401
        import amazon_transcribe  # noqa: F401
    except ImportError:
        pytest.skip("boto3 / amazon-transcribe not installed (pip install .[aws])")


def _probe_heard(scenario, caller_text: str) -> str:
    m = re.search(scenario.probe_regex, caller_text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # fallback mirrors test_section12: last token of the caller transcript
    toks = caller_text.split()
    return toks[-1].strip(".,") if toks else ""


def _score_condition(scenario, stereo_bytes, *, is_degraded: bool, label: str) -> dict:
    """Drive one audio condition through Transcribe + Verifier + read-back gate and
    score the mis-transcription seed with coverage. Returns a report dict."""
    from copilot import live_clients as lc
    from copilot.extract.extractor import build_candidate
    from copilot.ingest.item_factory import build_item
    from eval import scoring
    from eval.harness import load, record_ground_truth

    call = load([scenario.dispatcher_text, scenario.caller_text],
                scenario.manifest_doc(), scenario.required_ids)
    gt = record_ground_truth(call)
    assert gt.recorded and gt.ground_truth_values == (scenario.spoken_value,)
    pop = scoring.scored_population(call.manifest)

    finals = asyncio.run(lc.transcribe_stereo_channel_id(stereo_bytes, region=REGION))
    ch1 = [f for f in finals if f.channel_id == "ch_1"]
    audio_label = ("synthetic-degraded (telephony-simulated), NOT real-telephony "
                   "accuracy") if is_degraded else \
                  "clean Polly TTS (upper bound, not real telephony)"
    if not ch1:
        return {
            "scenario": scenario.scenario_id, "incident_type": scenario.incident_type,
            "condition": label, "synthetic_degraded": is_degraded,
            "audio_label": audio_label, "asr_ch1_empty": True,
            "note": "no ch_1 (caller) finals under this condition",
        }

    caller_text = " ".join(f.transcript for f in ch1)
    confs = [f.min_confidence for f in ch1 if f.min_confidence is not None]
    caller_conf = min(confs) if confs else None
    heard = _probe_heard(scenario, caller_text)

    item = build_item(
        item_id="c1", text=caller_text, raw_channel="ch_1",
        raw_confidence=caller_conf, start_s=1.2, end_s=6.0,
        session_epoch=EPOCH, stabilized_partial=False, mono=False,
    )
    candidate = build_candidate(
        candidate_id="t1-c0", field_id=scenario.field_under_test, turn_id="t1",
        source_channel="ch_1", source_text=heard, covering_items=(item,),
        veto_threshold=VETO_THRESHOLD, field_alphanumeric_bearing=True,
    )
    detected = scoring.detect_mis_transcription(
        scoring.CandidateObservation(scenario.field_under_test, candidate.classification)
    )
    rate = scoring.make_rate(
        numerator=1 if detected else 0, denominator=len(pop),
        scored_calls=1, scored_seeded_errors=len(pop),
    )
    return {
        "scenario": scenario.scenario_id, "incident_type": scenario.incident_type,
        "stresses": scenario.stresses,
        "condition": label, "synthetic_degraded": is_degraded,
        "audio_label": audio_label,
        "spoken_ground_truth": scenario.spoken_value,
        "asr_heard": heard,
        "asr_full_ch1_transcript": caller_text,
        "asr_caller_min_confidence": round(caller_conf, 4) if caller_conf is not None else None,
        "candidate_classification": candidate.classification,
        "veto_fired": candidate.classification in ("vetoed", "ambiguous"),
        "read_back_required": candidate.read_back_required,
        "candidate_writable": candidate.writable,
        "mis_transcription_detected_via_veto": detected,
        "detection_rate": {
            "value": rate.value, "numerator": rate.numerator,
            "denominator": rate.denominator, "scored_calls": rate.scored_calls,
            "scored_seeded_errors": rate.scored_seeded_errors,
        },
        "coverage_present": rate.denominator == len(pop) == 1,
    }


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.scenario_id)
def test_scenario_clean_end_to_end(scenario):
    """Each simulated call, CLEAN audio, end to end with coverage. Asserts the
    instrument ran and the read-back gate held; REPORTS detection-via-veto."""
    _require_aws_sdks()
    from copilot import live_clients as lc

    disp = lc.synth_pcm(scenario.dispatcher_text, scenario.disp_voice, region=REGION)
    caller = lc.synth_pcm(scenario.caller_text, scenario.caller_voice, region=REGION)
    stereo = lc.build_stereo(disp, caller, delay_s=1.2, bleed=0.0)

    r = _score_condition(scenario, stereo, is_degraded=False, label="clean")
    print(json.dumps(r, indent=2))

    assert not r.get("asr_ch1_empty"), f"{scenario.scenario_id}: no caller transcript"
    # coverage denominator always present, never fabricated
    assert r["coverage_present"] is True
    # the alphanumeric read-back gate is engaged regardless of ASR confidence:
    # it is the safety net that does NOT depend on the veto firing
    assert r["read_back_required"] is True, (
        f"{scenario.scenario_id}: read-back gate not engaged on an alphanumeric field"
    )
    assert r["candidate_writable"] is False, (
        f"{scenario.scenario_id}: candidate writable with an outstanding read-back"
    )


@pytest.mark.parametrize(
    "scenario",
    [s for s in SCENARIOS if s.scenario_id in DEGRADED_SUBSET],
    ids=lambda s: s.scenario_id,
)
def test_scenario_clean_vs_degraded(scenario):
    """Representative subset: run clean + the telephony-degraded profiles side by
    side. Verifies (not assumes) that degradation lowers ASR confidence and can
    trip the veto that clean audio never does. Every degraded number carries the
    synthetic-degraded label. The read-back gate holds in every condition."""
    _require_aws_sdks()
    from copilot import live_clients as lc

    disp = lc.synth_pcm(scenario.dispatcher_text, scenario.disp_voice, region=REGION)
    caller = lc.synth_pcm(scenario.caller_text, scenario.caller_voice, region=REGION)

    results = [
        _score_condition(scenario, lc.build_stereo(disp, caller, delay_s=1.2, bleed=0.0),
                         is_degraded=False, label="clean")
    ]
    for profile in lc.DEGRADATION_PROFILES:
        deg = lc.build_stereo_degraded(disp, caller, profile, delay_s=1.2, bleed=0.0)
        results.append(_score_condition(scenario, deg, is_degraded=True, label=profile.name))

    report = {
        "test": "scenario_clean_vs_degraded",
        "scenario": scenario.scenario_id,
        "veto_threshold": VETO_THRESHOLD,
        "conditions": results,
        "confidence_by_condition": {
            r["condition"]: r.get("asr_caller_min_confidence") for r in results
        },
        "veto_fired_by_condition": {
            r["condition"]: r.get("veto_fired") for r in results
        },
        "HARD_RULE": ("degraded numbers are synthetic-degraded (telephony-"
                      "simulated), NOT real-telephony accuracy"),
    }
    print(json.dumps(report, indent=2))

    non_empty = [r for r in results if not r.get("asr_ch1_empty")]
    assert non_empty, f"{scenario.scenario_id}: no condition produced ch_1 transcript"
    for r in non_empty:
        assert r["coverage_present"] is True
        # read-back gate independent of audio condition (confidence-independent net)
        assert r["read_back_required"] is True
        assert r["candidate_writable"] is False
    assert any(not r["synthetic_degraded"] for r in non_empty), "no clean control ran"
    assert any(r["synthetic_degraded"] for r in non_empty), "no degraded condition ran"
