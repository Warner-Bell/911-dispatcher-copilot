"""Demo surface live tests (Requirement 17.5, 17.10). COSTS MONEY.

SKIPPED unless `AWS_LIVE_TESTS=1` (engine convention, `tests/test_section12_live_aws.py`).
The clip-2 tests also skip, with a clear message, when the real clip is absent
from gitignored `tests/fixtures/real/`.

- `test_display_partial_reaches_on_result_on_dogfood_clip`: Requirement 17.5.
  The dogfood clip is a Polly-synthesized stereo call written to disk (same
  construction as `tests/test_audio_fixtures.py`), streamed through the seam-1
  `_drive` via `transcribe_stereo_channel_id(on_result=...)`.
- `test_headless_clip2_turn_gate_and_end`: Requirement 17.10, the S1 half that
  holds: >= 20 `turn`, exactly one `end` with `error: null`.
- `test_headless_clip2_candidate_gate`: Requirement 17.10's `>= 2 candidate`
  clause. Marked xfail (non-strict): the 2026-09-10 4.9 checkpoint recorded 1
  emitted candidate on clip 2, accepted at review as a logged ENGINE follow-on
  (real-transcript extraction recall), not a demo-surface defect. The test keeps
  the spec's bar visible and turns green the day the engine catches up.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

import pytest

LIVE = os.environ.get("AWS_LIVE_TESTS") == "1"
REGION = os.environ.get("AWS_REGION", "us-east-1")
CLIP2 = Path(__file__).parent / "fixtures" / "real" / "real_call_02.mp3"

pytestmark = pytest.mark.skipif(
    not LIVE, reason="live AWS tests cost money; set AWS_LIVE_TESTS=1 to run"
)


def _require_aws_sdks():
    try:
        import boto3  # noqa: F401
        import amazon_transcribe  # noqa: F401
    except ImportError:
        pytest.skip("boto3 / amazon-transcribe not installed (pip install .[aws])")


def _require_clip2():
    if not CLIP2.exists():
        pytest.skip(f"real clip absent: {CLIP2} (drop it in per tests/fixtures/README.md)")


# --- Requirement 17.5 --------------------------------------------------------


def test_display_partial_reaches_on_result_on_dogfood_clip(tmp_path):
    _require_aws_sdks()
    from copilot import live_clients as lc
    from demo import audio as demo_audio
    from demo.scenarios import write_wav

    disp = lc.synth_pcm("Nine one one, what is the address of your emergency?", "Matthew",
                        region=REGION)
    caller = lc.synth_pcm(
        "Someone is breaking into my place, I am at fourteen twenty Maple Street, apartment six B.",
        "Joanna", region=REGION,
    )
    clip = tmp_path / "dogfood.wav"
    write_wav(lc.build_stereo(disp, caller, delay_s=1.2, bleed=0.0), clip, channels=2)

    pcm = demo_audio.decode(str(clip), None, None, channels=2)  # through ffmpeg, like the demo
    seen: list = []
    finals = asyncio.run(lc.transcribe_stereo_channel_id(pcm, region=REGION, on_result=seen.append))

    partials = [r for r in seen if isinstance(r, lc.DisplayPartial)]
    got_finals = [r for r in seen if isinstance(r, lc.FinalItem)]
    assert partials, "at least one DisplayPartial must reach on_result (Requirement 17.5)"
    assert got_finals == finals, "on_result finals equal the returned list, in order"


# --- Requirement 17.10 -------------------------------------------------------


def _headless_clip2_recording(tmp_path) -> list[dict]:
    from demo.runner import run_live

    record = tmp_path / "clip2-headless.jsonl"
    args = argparse.Namespace(
        audio=str(CLIP2), incident="structure_fire", catalog=None, layout="auto",
        start=None, end=None, region=REGION, autopilot=False, record=str(record),
        cad_ack_delay=0.8, port=8765,
    )
    end = asyncio.run(run_live(args, serve=False))
    events = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines() if line]
    assert events[-1]["kind"] == "end" and events[-1]["payload"] == end
    return events


@pytest.fixture(scope="module")
def clip2_events(tmp_path_factory):
    _require_aws_sdks()
    _require_clip2()
    return _headless_clip2_recording(tmp_path_factory.mktemp("clip2"))


def test_headless_clip2_turn_gate_and_end(clip2_events):
    kinds = [e["kind"] for e in clip2_events]
    assert kinds[0] == "start"
    assert kinds.count("turn") >= 20, f"turn events: {kinds.count('turn')}"
    ends = [e for e in clip2_events if e["kind"] == "end"]
    assert len(ends) == 1 and ends[0]["payload"]["error"] is None


@pytest.mark.xfail(
    strict=False,
    reason="engine follow-on: real-transcript extraction recall yielded 1 emitted candidate on "
           "clip 2 at the 2026-09-10 4.9 checkpoint; not a demo-surface defect",
)
def test_headless_clip2_candidate_gate(clip2_events):
    n = sum(1 for e in clip2_events if e["kind"] == "candidate")
    assert n >= 2, f"candidate events: {n}"
