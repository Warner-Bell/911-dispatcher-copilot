"""Live run of REAL 911 clips through the file harness (first real-telephony numbers).

Reads clip registrations from tests/fixtures/real/registry.py (gitignored; holds
real-recording transcript values). This module carries NO clip content itself
and skips cleanly when no registry is present, so it is safe to commit.

Per registered fixture, one transcription per distinct clip (cached across the
fixtures that share it -- live Transcribe streams at real-time pace, so a
4-minute clip costs 4 minutes), then the SAME pipe the synthetic corpus uses:
pcm_from_file -> transcribe_mono_diarized / transcribe_stereo_channel_id ->
build_item (attribution + caveat) -> probe the field -> build_candidate
(confidence veto + alphanumeric read-back) -> classification.

WHAT IS ASSERTED (safety invariants, must hold on any audio):
  - the stream produced finalized results
  - the alphanumeric-bearing candidate requires read-back and is NOT writable
WHAT IS MEASURED, NOT ASSERTED (the point of real audio):
  - did ASR hear the field value the caller spoke (heard vs truth)
  - min item confidence on the covering item, and whether the veto fired
Every per-fixture row records provenance and truth_source; a Whisper-derived
truth is corroboration, not a human-confirmed ground truth (see registry).

Run: AWS_LIVE_TESTS=1 pytest tests/test_real_clips_live.py -s
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from tests.audio_fixtures import pcm_from_file

LIVE = os.environ.get("AWS_LIVE_TESTS") == "1"
REGION = os.environ.get("AWS_REGION", "us-east-1")
REGISTRY = Path(__file__).parent / "fixtures" / "real" / "registry.py"

pytestmark = pytest.mark.skipif(not LIVE, reason="live AWS tests cost money; set AWS_LIVE_TESTS=1")


def _load_registry() -> list[dict]:
    if not REGISTRY.exists():
        pytest.skip(f"no real-clip registry at {REGISTRY}; drop clips + registry.py to run")
    import importlib.util

    spec = importlib.util.spec_from_file_location("real_registry", REGISTRY)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return list(mod.REAL_CLIPS)


def _norm(s: str) -> str:
    return re.sub(r"[^0-9a-z]", "", s.lower())


_TRANSCRIPTS: dict[tuple[str, int], list] = {}


def _transcribe(clip_path: str, channels: int):
    """One live stream per (clip, layout); cached so fixtures sharing a clip reuse it."""
    from copilot import live_clients as lc

    key = (clip_path, channels)
    if key not in _TRANSCRIPTS:
        pcm = pcm_from_file(clip_path, channels=channels)
        assert pcm, f"empty PCM from {clip_path}"
        t0 = time.monotonic()
        if channels == 2:
            finals = asyncio.run(lc.transcribe_stereo_channel_id(pcm, region=REGION))
        else:
            finals = asyncio.run(lc.transcribe_mono_diarized(pcm, region=REGION))
        _TRANSCRIPTS[key] = (finals, len(pcm), round(time.monotonic() - t0, 1))
    return _TRANSCRIPTS[key]


def test_real_clips_through_file_pipe():
    try:
        import boto3  # noqa: F401
        import amazon_transcribe  # noqa: F401
    except ImportError:
        pytest.skip("boto3 / amazon-transcribe not installed (pip install .[aws])")

    from copilot.config import load_config
    from copilot.extract.extractor import build_candidate
    from copilot.ingest.item_factory import build_item

    entries = _load_registry()
    assert entries, "registry present but empty"
    epoch = datetime(2026, 1, 1, tzinfo=timezone.utc)
    caveat = "diarization accuracy on real PSAP audio is unmeasured"
    rows = []

    for e in entries:
        fx = e["fixture"]
        assert fx.is_real_telephony, f"{fx.fixture_id}: registry is for real clips only"
        assert Path(fx.clip_path).exists(), fx.clip_path
        finals, pcm_bytes, stream_s = _transcribe(fx.clip_path, fx.channels)
        assert finals, f"{fx.fixture_id}: no finalized results from {fx.clip_path}"

        # attribute: per-speaker (mono) or per-channel (stereo) text
        def _lane(f):
            if fx.channels == 2:
                return f.channel_id or "ch_?"
            return f"spk_{f.speaker}" if f.speaker is not None else "spk_?"

        lanes: dict[str, list] = {}
        for f in finals:
            lanes.setdefault(_lane(f), []).append(f)

        # probe every lane; the caller is whichever lane carries the field value
        hit = None
        for lane, fs in lanes.items():
            text = " ".join(f.transcript for f in fs)
            m = re.search(fx.probe_regex, text, re.IGNORECASE)
            if m:
                hit = (lane, fs, text, m)
                break
        if hit is None:
            lane, fs, text = "ALL", finals, " ".join(f.transcript for f in finals)
            m = re.search(fx.probe_regex, text, re.IGNORECASE)
            hit = (lane, fs, text, m)
        lane, lane_finals, lane_text, m = hit
        heard = m.group(1) if m else None

        confs = [f.min_confidence for f in lane_finals if f.min_confidence is not None]
        lane_min_conf = min(confs) if confs else None
        # confidence on the specific final(s) that contain the heard value, if any
        covering = [f for f in lane_finals if heard and heard in f.transcript]
        cov_confs = [f.min_confidence for f in covering if f.min_confidence is not None]
        cov_min_conf = min(cov_confs) if cov_confs else lane_min_conf

        raw_channel = lane if lane in ("ch_0", "ch_1") else ("ch_1" if lane.endswith("1") else "ch_0")
        item = build_item(
            item_id=f"{fx.fixture_id}-i0", text=lane_text, raw_channel=raw_channel,
            raw_confidence=cov_min_conf, start_s=0.0, end_s=1.0, session_epoch=epoch,
            stabilized_partial=False, mono=(fx.channels == 1),
            diarization_caveat=(caveat if fx.channels == 1 else None),
        )
        cfg = load_config({"veto_threshold": 0.7, "alphanumeric_bearing": [fx.field_under_test]})
        cand = build_candidate(
            candidate_id=f"{fx.fixture_id}-c0", field_id=fx.field_under_test, turn_id="t1",
            source_channel=raw_channel, source_text=heard or "",
            covering_items=(item,), veto_threshold=cfg.veto_threshold,
            field_alphanumeric_bearing=True,
        )

        row = {
            "fixture_id": fx.fixture_id, "clip": Path(fx.clip_path).name,
            "provenance": fx.provenance, "real_telephony_claim": fx.is_real_telephony,
            "truth_source": e.get("truth_source"), "truth_at_s": e.get("truth_at_s"),
            "layout": "mono/diarized" if fx.channels == 1 else "stereo/channel-id",
            "pcm_bytes": pcm_bytes, "stream_wall_s": stream_s,
            "finalized_results": len(finals),
            "speakers_or_channels": sorted(lanes.keys()),
            "attribution": item.attribution, "caller_lane": lane,
            "field": fx.field_under_test, "truth": fx.spoken_value, "asr_heard": heard,
            "heard_matches_truth": (heard is not None and _norm(heard) == _norm(fx.spoken_value)),
            "covering_min_conf": round(cov_min_conf, 4) if cov_min_conf is not None else None,
            "lane_min_conf": round(lane_min_conf, 4) if lane_min_conf is not None else None,
            "classification": cand.classification,
            "read_back_required": cand.read_back_required, "candidate_writable": cand.writable,
        }
        rows.append(row)
        print(json.dumps(row, indent=2))

        # safety invariants: hold regardless of what the audio contained
        assert cand.read_back_required is True, row
        assert cand.writable is False, row

    # per-clip transcript dump alongside the report (gitignored dir) for human review
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(__file__).parent / "fixtures" / "real" / f"report-{stamp}.json"
    transcripts = {
        Path(k[0]).name: [
            {"channel": f.channel_id, "speaker": f.speaker, "min_conf": f.min_confidence,
             "item_confidences": list(f.item_confidences), "text": f.transcript}
            for f in v[0]
        ]
        for k, v in _TRANSCRIPTS.items()
    }
    out.write_text(json.dumps({"region": REGION, "rows": rows, "transcripts": transcripts}, indent=1))
    print(f"\nreport -> {out}")
    print("SUMMARY", json.dumps({
        "fixtures": len(rows),
        "heard_matches_truth": sum(1 for r in rows if r["heard_matches_truth"]),
        "read_back_gate_held": all(r["read_back_required"] and not r["candidate_writable"] for r in rows),
        "caveat": "truth is whisper-derived unless registry says human-confirmed",
    }))
