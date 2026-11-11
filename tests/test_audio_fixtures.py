"""Tests for the real-audio fixture harness (tests/audio_fixtures.py).

FREE (host-side, no AWS): prove the file -> 16 kHz PCM path with generated WAVs,
including resample (8k -> 16k), stereo channel count, and fail-loud on a
non-audio file. These need ffmpeg on PATH (present on the box) but no AWS.

GUARDED (AWS_LIVE_TESTS=1): dogfood the full real-file pipe with a SYNTHETIC clip
-- synthesize via Polly, write it to disk as a WAV, load it back through the file
harness, transcribe, and score. This proves the intake path end to end before any
real clip exists; the fixture is marked provenance="synthetic" so it can never be
mistaken for a real-telephony accuracy result.
"""

from __future__ import annotations

import array
import math
import os

import pytest

from tests.audio_fixtures import (
    SR,
    AudioDecodeError,
    RealClipFixture,
    pcm_from_file,
    write_wav,
)

LIVE = os.environ.get("AWS_LIVE_TESTS") == "1"
REGION = os.environ.get("AWS_REGION", "us-east-1")


def _tone(seconds: float, *, rate: int, freq: float = 440.0) -> bytes:
    n = int(seconds * rate)
    a = array.array("h", [0] * n)
    for i in range(n):
        a[i] = int(12000 * math.sin(2 * math.pi * freq * i / rate))
    return a.tobytes()


# --- FREE host-side: file -> PCM ------------------------------------------


def test_roundtrip_mono_16k(tmp_path):
    pcm_in = _tone(1.0, rate=SR)
    wav = str(tmp_path / "mono16k.wav")
    write_wav(pcm_in, wav, channels=1, rate=SR)
    pcm_out = pcm_from_file(wav, channels=1)
    # 1 second mono @16k s16 = 32000 bytes; ffmpeg may pad/trim a frame
    assert abs(len(pcm_out) - 32000) < 1600, f"got {len(pcm_out)} bytes"


def test_roundtrip_stereo_channel_count(tmp_path):
    # interleaved stereo: 1s, both channels a tone
    mono = array.array("h", array.array("h", _tone(1.0, rate=SR)))
    stereo = array.array("h", bytes(4 * len(mono)))
    for i, v in enumerate(mono):
        stereo[2 * i] = v
        stereo[2 * i + 1] = v
    wav = str(tmp_path / "stereo16k.wav")
    write_wav(stereo.tobytes(), wav, channels=2, rate=SR)
    pcm_out = pcm_from_file(wav, channels=2)
    # 1s stereo @16k s16 = 64000 bytes
    assert abs(len(pcm_out) - 64000) < 3200, f"got {len(pcm_out)} bytes"


def test_resample_8k_to_16k(tmp_path):
    # a real PSAP leg is often 8 kHz narrowband; the loader must resample to 16k
    pcm_8k = _tone(1.0, rate=8000)
    wav = str(tmp_path / "mono8k.wav")
    write_wav(pcm_8k, wav, channels=1, rate=8000)
    pcm_out = pcm_from_file(wav, channels=1)
    # decoded at 16k -> ~32000 bytes regardless of the 8k source
    assert abs(len(pcm_out) - 32000) < 1600, f"resampled to {len(pcm_out)} bytes"


def test_decode_failure_is_loud(tmp_path):
    bogus = str(tmp_path / "not_audio.wav")
    with open(bogus, "wb") as f:
        f.write(b"this is not audio, it is plain text pretending to be a wav")
    with pytest.raises(AudioDecodeError):
        pcm_from_file(bogus, channels=1)


def test_fixture_provenance_gates_accuracy_claim(tmp_path):
    # a synthetic fixture must NOT license a real-telephony accuracy claim
    syn = RealClipFixture(
        fixture_id="f_syn", clip_path=str(tmp_path / "x.wav"), provenance="synthetic",
        channels=2, incident_type="burglary", field_under_test="apartment",
        spoken_value="six B", probe_regex=r"apartment\s+([0-9A-Za-z]+)",
        expected_response="read the apartment number back to the caller",
    )
    assert syn.is_real_telephony is False
    real = RealClipFixture(
        fixture_id="f_real", clip_path=str(tmp_path / "y.wav"), provenance="real",
        channels=1, incident_type="medical", field_under_test="unit",
        spoken_value="eight D", probe_regex=r"unit\s+([0-9A-Za-z]+)",
        expected_response="read the unit number back to the caller",
    )
    assert real.is_real_telephony is True
    with pytest.raises(ValueError):
        RealClipFixture(
            fixture_id="bad", clip_path="z.wav", provenance="maybe", channels=1,
            incident_type="x", field_under_test="f", spoken_value="v",
            probe_regex="v", expected_response="e",
        )


# --- GUARDED live: dogfood the full real-file pipe with a synthetic clip ----


@pytest.mark.skipif(not LIVE, reason="live AWS tests cost money; set AWS_LIVE_TESTS=1")
def test_synthetic_clip_through_file_pipe_scores(tmp_path):
    """Synthesize a call via Polly, write it to disk as a WAV, load it back
    through the FILE harness (not the in-process bytes), transcribe, and score.
    Proves the intake path end to end. provenance='synthetic' -> upper bound,
    never a real-telephony accuracy claim."""
    import asyncio
    import json
    import re
    from datetime import datetime, timezone

    try:
        import boto3  # noqa: F401
        import amazon_transcribe  # noqa: F401
    except ImportError:
        pytest.skip("boto3 / amazon-transcribe not installed (pip install .[aws])")

    from copilot import live_clients as lc
    from copilot.config import load_config
    from copilot.extract.extractor import build_candidate
    from copilot.ingest.item_factory import build_item
    from eval import scoring
    from eval.harness import load, record_ground_truth

    epoch = datetime(2026, 1, 1, tzinfo=timezone.utc)

    fixture = RealClipFixture(
        fixture_id="dogfood_burglary", clip_path=str(tmp_path / "call.wav"),
        provenance="synthetic", channels=2, incident_type="burglary",
        field_under_test="apartment", spoken_value="six B",
        probe_regex=r"apartment\s+([0-9A-Za-z]+)",
        expected_response="read the apartment number back to the caller",
    )
    assert fixture.is_real_telephony is False  # guardrail: no accuracy claim

    disp = lc.synth_pcm("Nine one one, what is the address?", "Matthew", region=REGION)
    caller = lc.synth_pcm(
        "Someone is breaking in, I'm at forty Pine Street, apartment six B.",
        "Joanna", region=REGION,
    )
    stereo = lc.build_stereo(disp, caller, delay_s=1.2, bleed=0.0)

    # the WHOLE point: go through DISK, not the in-process bytes
    write_wav(stereo, fixture.clip_path, channels=2, rate=lc.SR)
    pcm = pcm_from_file(fixture.clip_path, channels=fixture.channels)
    assert len(pcm) > 0

    call = load(["disp", "caller"], fixture.manifest_doc(), fixture.required_ids)
    gt = record_ground_truth(call)
    assert gt.recorded and gt.ground_truth_values == (fixture.spoken_value,)
    pop = scoring.scored_population(call.manifest)

    finals = asyncio.run(lc.transcribe_stereo_channel_id(pcm, region=REGION))
    ch1 = [f for f in finals if f.channel_id == "ch_1"]
    assert ch1, f"no ch_1 finals from file-loaded audio; channels={[f.channel_id for f in finals]}"
    caller_text = " ".join(f.transcript for f in ch1)
    confs = [f.min_confidence for f in ch1 if f.min_confidence is not None]
    caller_conf = min(confs) if confs else None
    m = re.search(fixture.probe_regex, caller_text, re.IGNORECASE)
    heard = m.group(1) if m else caller_text.split()[-1].strip(".")

    item = build_item(
        item_id="c1", text=caller_text, raw_channel="ch_1", raw_confidence=caller_conf,
        start_s=1.2, end_s=6.0, session_epoch=epoch, stabilized_partial=False, mono=False,
    )
    cfg = load_config({"veto_threshold": 0.7, "alphanumeric_bearing": ["apartment"]})
    candidate = build_candidate(
        candidate_id="t1-c0", field_id="apartment", turn_id="t1", source_channel="ch_1",
        source_text=heard, covering_items=(item,), veto_threshold=cfg.veto_threshold,
        field_alphanumeric_bearing=True,
    )
    detected = scoring.detect_mis_transcription(
        scoring.CandidateObservation("apartment", candidate.classification)
    )
    rate = scoring.make_rate(1 if detected else 0, len(pop), 1, len(pop))
    print(json.dumps({
        "test": "audio_file_pipe_dogfood", "provenance": fixture.provenance,
        "real_telephony_claim": fixture.is_real_telephony,
        "loaded_from_disk": fixture.clip_path, "pcm_bytes": len(pcm),
        "asr_heard": heard, "asr_min_conf": round(caller_conf, 4) if caller_conf else None,
        "classification": candidate.classification,
        "read_back_required": candidate.read_back_required,
        "candidate_writable": candidate.writable,
        "detection_rate": {"value": rate.value, "denominator": rate.denominator},
        "caveat": "SYNTHETIC clip via file pipe; upper bound, NOT real-telephony accuracy",
    }, indent=2))

    assert rate.denominator == len(pop) == 1
    assert candidate.read_back_required is True
    assert candidate.writable is False
