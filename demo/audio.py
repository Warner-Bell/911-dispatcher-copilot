"""Audio decode and layout detection (Requirement 4.1-4.4).

`decode(path, start, end, channels)` shells out to ffmpeg to produce 16 kHz
signed-16 PCM, optionally excerpted with `-ss`/`-to`; it is a demo-local wrapper
that leaves the engine's `pcm_from_file` untouched (Requirement 4.2).
`detect_layout(stereo_pcm)` applies the residual rule: mono when the RMS of the
left-minus-right residual is more than RESIDUAL_MONO_DB below the RMS of a
channel, stereo otherwise (Requirement 4.3). The threshold is 20 dB, not the
spec's original 40 dB: a genuinely separated call (dispatcher on L, caller on R)
has a residual at or above the channel RMS (about 0 dB), while a dual-mono PSAP
export decoded from mp3 lands anywhere from -35 dB (joint-stereo coding
artifacts) to -110 dB. Clip 1 measures -38.5 dB whole, -35 dB as an 80 s excerpt;
at 40 dB it was streamed as channel-identification stereo, every utterance was
ingested twice (once per lane, attributed to both speakers), and no address or
phone candidate survived. 20 dB sits in the empty band between the two
populations. A missing ffmpeg raises an error naming the command
(Requirement 4.1).
"""

from __future__ import annotations

import array
import math
import shutil
import subprocess

SR = 16000
RESIDUAL_MONO_DB = 20.0  # residual > 20 dB below a channel => dual-mono (see module docstring)


class AudioDecodeError(Exception):
    """ffmpeg is missing or the decode failed; the message names the command."""


def decode(
    path: str,
    start: float | None = None,
    end: float | None = None,
    channels: int = 2,
) -> bytes:
    """Decode `path` to 16 kHz signed-16 PCM with `channels` channels via ffmpeg.

    `-ss start` / `-to end` excerpt the clip (Requirement 4.2). Raises
    AudioDecodeError naming the command when ffmpeg is absent or fails.
    """
    if shutil.which("ffmpeg") is None:
        raise AudioDecodeError(
            "ffmpeg not found on PATH; the demo decodes audio with "
            f"`ffmpeg -i {path} -f s16le -ar {SR} -ac {channels} -`. Install ffmpeg."
        )
    cmd = ["ffmpeg", "-i", path]
    if start is not None:
        cmd += ["-ss", str(start)]
    if end is not None:
        cmd += ["-to", str(end)]
    cmd += ["-f", "s16le", "-ar", str(SR), "-ac", str(channels), "-"]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False)
    except OSError as exc:
        raise AudioDecodeError(f"failed to run ffmpeg ({' '.join(cmd)}): {exc}") from exc
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace")[-500:]
        raise AudioDecodeError(
            f"ffmpeg failed ({' '.join(cmd)}); return code {proc.returncode}:\n{tail}"
        )
    return proc.stdout


def _rms(samples) -> float:
    if not samples:
        return 0.0
    return math.sqrt(sum(float(s) * s for s in samples) / len(samples))


def detect_layout(stereo_pcm: bytes) -> str:
    """Return "mono" or "stereo" for interleaved 16-bit stereo PCM.

    Mono when RMS(L - R) is more than RESIDUAL_MONO_DB below RMS(L): the two
    channels carry the same signal, so the recording is effectively mono
    duplicated across both channels (Requirement 4.3). Stereo otherwise.
    """
    samples = array.array("h")
    samples.frombytes(stereo_pcm[: len(stereo_pcm) - (len(stereo_pcm) % 4)])
    left = samples[0::2]
    right = samples[1::2]
    n = min(len(left), len(right))
    if n == 0:
        return "stereo"
    left = left[:n]
    right = right[:n]
    residual = array.array("h", (max(-32768, min(32767, left[i] - right[i])) for i in range(n)))
    rms_l = _rms(left)
    rms_res = _rms(residual)
    if rms_l == 0.0:
        return "stereo"
    if rms_res == 0.0:
        return "mono"  # identical channels
    ratio_db = 20.0 * math.log10(rms_res / rms_l)
    # residual more than RESIDUAL_MONO_DB below the channel => mono
    return "mono" if ratio_db < -RESIDUAL_MONO_DB else "stereo"
