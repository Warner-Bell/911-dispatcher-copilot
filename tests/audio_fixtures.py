"""Real-audio fixture harness: run 911 call audio FILES through the same pipe the
synthetic corpus uses.

The synthetic corpus (scenarios_911.py) synthesizes audio in-process via Polly.
This harness ingests audio FROM DISK (.wav/.mp3/.m4a/anything ffmpeg reads),
normalizes it to the 16 kHz signed-16 PCM the Transcribe drivers expect, and
hands it to the SAME live_clients.transcribe_* drivers + scoring path. It is the
drop-in intake for the real (consented, PII-handled) PSAP recordings that are
being sourced separately -- when a clip lands in fixtures/, it runs with no code
change.

Two channel layouts, matching the two live drivers:
  - "stereo": dispatcher/caller on separate channels -> transcribe_stereo_channel_id
  - "mono":   single mixed channel, 2 speakers      -> transcribe_mono_diarized

ffmpeg is the normalizer (present on the box; handles resample 8k->16k, mp3/m4a
decode, channel downmix/mapping) so this module needs no numpy/scipy/pydub. It
imports NO AWS SDK; the live drivers it calls import boto3 lazily.

HARD RULE (carried through to any score): a metric is a real-telephony accuracy
claim ONLY when the input clip is real PSAP audio. A clip synthesized by Polly
and written to disk (the dogfood path in the tests) is still synthetic -- an
UPPER BOUND, not real accuracy. The fixture manifest records provenance
("real" | "synthetic") so no report can silently blur the two.
"""

from __future__ import annotations

import subprocess
import wave
from dataclasses import dataclass

SR = 16000  # matches live_clients.SR; Transcribe media_sample_rate_hz


class AudioDecodeError(RuntimeError):
    """ffmpeg could not decode/normalize the input file."""


def pcm_from_file(path: str, *, channels: int) -> bytes:
    """Normalize any ffmpeg-readable audio file to raw 16 kHz signed-16 LE PCM.

    channels=1 -> mono (feed transcribe_mono_diarized);
    channels=2 -> stereo, preserving channel mapping (feed
    transcribe_stereo_channel_id). Raises AudioDecodeError on any ffmpeg failure
    rather than returning silent/garbage PCM (fail loud, never fabricate audio).
    """
    if channels not in (1, 2):
        raise ValueError(f"channels must be 1 or 2, got {channels}")
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error",
        "-i", path,
        "-ar", str(SR),
        "-ac", str(channels),
        "-f", "s16le", "-acodec", "pcm_s16le",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False)
    except FileNotFoundError as e:
        raise AudioDecodeError("ffmpeg not found on PATH") from e
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", "replace")[:400]
        raise AudioDecodeError(f"ffmpeg failed for {path!r} (rc={proc.returncode}): {err}")
    return proc.stdout


def write_wav(pcm: bytes, path: str, *, channels: int, rate: int = SR) -> None:
    """Write raw signed-16 LE PCM to a WAV file (stdlib only). Used to dogfood the
    file path with a generated clip; also handy to materialize a Polly synth as a
    fixture on disk."""
    with wave.open(path, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)  # signed 16-bit
        w.setframerate(rate)
        w.writeframes(pcm)


@dataclass(frozen=True)
class RealClipFixture:
    """One audio clip on disk paired with its ground truth.

    provenance MUST be "real" for a real-telephony accuracy claim; "synthetic"
    marks a generated/Polly clip (upper bound only). channels selects the driver.
    The manifest fields mirror scenarios_911 so the same scoring path applies.
    """

    fixture_id: str
    clip_path: str
    provenance: str  # "real" | "synthetic"
    channels: int  # 1 (mono/diarized) | 2 (stereo/channel-id)
    incident_type: str
    field_under_test: str
    spoken_value: str  # ground truth the caller actually said
    probe_regex: str  # pull the ASR-heard value for the field from the caller text
    expected_response: str
    error_class: str = "mis-transcription"

    def __post_init__(self) -> None:
        if self.provenance not in ("real", "synthetic"):
            raise ValueError(f"provenance must be 'real'|'synthetic', got {self.provenance!r}")
        if self.channels not in (1, 2):
            raise ValueError(f"channels must be 1|2, got {self.channels}")

    @property
    def is_real_telephony(self) -> bool:
        """Only a real clip licenses a real-telephony accuracy claim."""
        return self.provenance == "real"

    @property
    def required_ids(self) -> frozenset[str]:
        # a real clip's catalog is supplied alongside it; the manifest only needs
        # the field under test to be a required id, so the minimal set suffices.
        return frozenset({self.field_under_test})

    def manifest_doc(self) -> str:
        return (
            "[error]\n"
            f"class = {self.error_class}\n"
            f"field = {self.field_under_test}\n"
            f"truth = {self.spoken_value}\n"
            f"expect = {self.expected_response}\n"
        )
