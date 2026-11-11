"""Registry of training-reenactment 911 clips on this box + their ground truth.

Gitignored (tests/fixtures/**): contains transcript-derived values from real
recordings. Loaded by tests/test_real_clips_live.py, which skips cleanly when
this file is absent.

GROUND-TRUTH PROVENANCE (load-bearing, read before trusting any number):
  The `spoken_value` fields below were lifted from an OFFLINE faster-whisper
  reference transcript (see _whisper_reference.py / *.whisper.json), NOT from a
  human listening to the audio. Whisper is a second ASR, so a Whisper/Transcribe
  agreement is corroboration, not proof, and a disagreement does not by itself
  say which one is wrong. `truth_source` records this. Promote to
  "human-confirmed" only after someone listens to the clip at the timestamp.

CLIP PROVENANCE: both files are dual-mono (L == R, residual -62 dB / -109 dB),
so channels=1 (diarization path). These are TRAINING REENACTMENTS (staged 911
scenarios), not real-victim calls. provenance="real" here only distinguishes
recorded-telephony audio (human voices over a 911 line) from synthetic Polly
TTS; it does not denote real-victim data.
"""
from __future__ import annotations

from pathlib import Path

from tests.audio_fixtures import RealClipFixture

HERE = Path(__file__).parent

PHONE_RE = r"(\d{3}[\s.-]?\d{3}[\s.-]?\d{4})"
STREET_NUMBER_RE = r"\b(\d{1,3}(?:,\d{3})+|\d{3,5})\s+(?:[A-Z][a-z]+\s+){1,3}(?:Boulevard|Blvd|Drive|Dr|Street|St|Avenue|Ave|Road|Rd)\b"

REAL_CLIPS: list[dict] = [
    {
        "fixture": RealClipFixture(
            fixture_id="real_cardiac_01_phone",
            clip_path=str(HERE / "real_call_01.mp3"),
            provenance="real", channels=1, incident_type="cardiac_arrest",
            field_under_test="callback_phone", spoken_value="515-780-5613",
            probe_regex=PHONE_RE,
            expected_response="read the callback number back to the caller",
        ),
        "truth_source": "whisper-reference (unconfirmed by human ear)",
        "truth_at_s": 34.6,
    },
    {
        "fixture": RealClipFixture(
            fixture_id="real_cardiac_01_street_number",
            clip_path=str(HERE / "real_call_01.mp3"),
            provenance="real", channels=1, incident_type="cardiac_arrest",
            field_under_test="street_number", spoken_value="8505",
            probe_regex=STREET_NUMBER_RE,
            expected_response="read the address back to the caller",
        ),
        "truth_source": "whisper-reference (unconfirmed by human ear)",
        "truth_at_s": 11.6,
    },
    {
        "fixture": RealClipFixture(
            fixture_id="real_fire_02_street_number",
            clip_path=str(HERE / "real_call_02.mp3"),
            provenance="real", channels=1, incident_type="structure_fire",
            field_under_test="street_number", spoken_value="15400",
            probe_regex=STREET_NUMBER_RE,
            expected_response="read the address back to the caller",
        ),
        "truth_source": "whisper-reference (unconfirmed by human ear)",
        "truth_at_s": 4.4,
    },
    {
        "fixture": RealClipFixture(
            fixture_id="real_fire_02_phone",
            clip_path=str(HERE / "real_call_02.mp3"),
            provenance="real", channels=1, incident_type="structure_fire",
            field_under_test="callback_phone", spoken_value="641-555-9214",
            probe_regex=PHONE_RE,
            expected_response="read the callback number back to the caller",
        ),
        "truth_source": "whisper-reference (unconfirmed by human ear)",
        "truth_at_s": 19.4,
    },
]
