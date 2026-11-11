"""Layout detection (Requirement 4.3): dual-mono vs separated stereo.

Synthetic PCM only. The populations the threshold separates: a separated call
(dispatcher on L, caller on R) has a left-minus-right residual at or above the
channel RMS; a dual-mono export decoded from mp3 has a residual 35 to 110 dB
below it (clip 1 measured -38.5 dB whole / -35 dB excerpted, clip 2 -109 dB). The 20 dB threshold must classify both real clips as
mono and a lane-separated scenario as stereo.
"""

from __future__ import annotations

import array
import math
import random

from demo import audio as demo_audio

SR = 16000


def _tone(n, freq, amp, phase=0.0):
    return [amp * math.sin(2 * math.pi * freq * i / SR + phase) for i in range(n)]


def _interleave(left, right) -> bytes:
    out = array.array("h")
    for l, r in zip(left, right):
        out.append(max(-32768, min(32767, int(l))))
        out.append(max(-32768, min(32767, int(r))))
    return out.tobytes()


def _with_residual(n, residual_db, seed=1):
    """L = a voice-like tone; R = L plus noise scaled so RMS(L-R)/RMS(L) is residual_db."""
    rng = random.Random(seed)
    left = _tone(n, 220.0, 8000.0)
    rms_l = math.sqrt(sum(x * x for x in left) / n)
    target = rms_l * (10 ** (residual_db / 20.0))
    noise = [rng.gauss(0.0, 1.0) for _ in range(n)]
    rms_n = math.sqrt(sum(x * x for x in noise) / n)
    right = [l + v * (target / rms_n) for l, v in zip(left, noise)]
    return _interleave(left, right)


def test_identical_channels_are_mono():
    left = _tone(SR, 220.0, 8000.0)
    assert demo_audio.detect_layout(_interleave(left, left)) == "mono"


def test_dual_mono_with_mp3_like_residual_is_mono():
    # the clip-1 band: residuals between -35 and -40 dB must read as mono
    for db in (-35.0, -38.5, -45.0, -60.0):
        assert demo_audio.detect_layout(_with_residual(SR, db)) == "mono", db


def test_separated_lanes_are_stereo():
    # dispatcher on L for the first half, caller on R for the second half
    n = SR
    half = n // 2
    left = _tone(half, 220.0, 8000.0) + [0.0] * half
    right = [0.0] * half + _tone(half, 330.0, 8000.0)
    assert demo_audio.detect_layout(_interleave(left, right)) == "stereo"


def test_residual_near_threshold_splits_as_documented():
    assert demo_audio.detect_layout(_with_residual(SR, -25.0)) == "mono"
    assert demo_audio.detect_layout(_with_residual(SR, -10.0)) == "stereo"
