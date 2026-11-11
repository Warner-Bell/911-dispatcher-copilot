"""Replay: Properties 9, 10, 13 (Requirement 11, 17.7, 17.11).

Runs `demo.replay.run_replay` headless against the committed SYNTHETIC fixture
`tests/fixtures/demo/replay_smoke.jsonl` (a Polly scenario run driven by the
Autopilot, so it carries a real confirm chain; no real-clip content).

# Feature: 911-copilot-demo-surface, Property 9: Replay is AWS-free
# Feature: 911-copilot-demo-surface, Property 10: Replay timing
# Feature: 911-copilot-demo-surface, Property 13: Replay suppression is exactly the confirm chain
Validates: Requirements 11.2, 11.3, 11.4, 11.5, 11.9, 11.10, 11.12, 11.13, 17.7, 17.11
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

from demo import replay as replay_mod
from demo.replay import CONFIRM_CHAIN, read_jsonl

FIXTURE = Path(__file__).parent / "fixtures" / "demo" / "replay_smoke.jsonl"
_AWS_MODULES = ("boto3", "botocore", "amazon_transcribe")


def _args(path, *, speed=1.0, suppress=True, record=None):
    return argparse.Namespace(
        replay=str(path), speed=speed, replay_suppress_confirms=suppress,
        record=record, cad_ack_delay=0.8, port=8765, autopilot=False,
    )


def _run(path, *, speed, suppress, capture=None):
    """Run a headless replay and return (end_payload, emitted events)."""
    emitted: list = []
    original_publish = None

    async def go():
        nonlocal original_publish
        # observe every bus publish without touching the module: wrap EventBus.publish
        from demo.events import EventBus

        original_publish = EventBus.publish

        def spy(self, kind, payload):
            ev = original_publish(self, kind, payload)
            emitted.append((time.monotonic(), ev))
            if capture is not None:
                capture(self, ev)
            return ev

        EventBus.publish = spy
        try:
            return await replay_mod.run_replay(_args(path, speed=speed, suppress=suppress), serve=False)
        finally:
            EventBus.publish = original_publish

    end = asyncio.run(go())
    return end, emitted


class _BlockAwsImports:
    """Meta-path finder that makes any import of boto3 / botocore /
    amazon_transcribe raise, and evicts already-loaded copies for the duration."""

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in _AWS_MODULES:
            raise ImportError(f"blocked by test: {name}")
        return None

    def __enter__(self):
        self._saved = {m: sys.modules.pop(m) for m in list(sys.modules)
                       if m.split(".")[0] in _AWS_MODULES}
        sys.meta_path.insert(0, self)
        return self

    def __exit__(self, *exc):
        sys.meta_path.remove(self)
        for m in list(sys.modules):
            if m.split(".")[0] in _AWS_MODULES:
                del sys.modules[m]
        sys.modules.update(self._saved)
        return False


def test_fixture_is_synthetic():
    events = read_jsonl(FIXTURE)
    assert events[0]["payload"]["provenance"] == "SYNTHETIC"
    text = FIXTURE.read_text(encoding="utf-8")
    assert "real_call" not in text and "tests/fixtures/real" not in text
    kinds = Counter(e["kind"] for e in events)
    # the fixture carries a real confirm chain so Property 13 is not vacuous
    assert kinds["readback"] >= 1 and kinds["confirm"] >= 1 and kinds["cad_write"] >= 2


def test_property_9_replay_is_aws_free():
    with _BlockAwsImports():
        end, emitted = _run(FIXTURE, speed=50.0, suppress=True)
        assert not any(m.split(".")[0] in _AWS_MODULES for m in sys.modules)
    assert end["error"] is None
    kinds = [ev.kind for _, ev in emitted]
    assert kinds[0] == "start" and kinds[-1] == "end"
    start = emitted[0][1].payload
    assert start["provenance"] == "REPLAY"  # Requirement 11.5


def test_property_13_suppression_is_exactly_the_confirm_chain():
    recorded = read_jsonl(FIXTURE)
    rec_counts = Counter(e["kind"] for e in recorded)

    # suppression ON: none of the five kinds, every other recorded event once
    _, on = _run(FIXTURE, speed=50.0, suppress=True)
    on_counts = Counter(ev.kind for _, ev in on)
    for kind in CONFIRM_CHAIN:
        assert on_counts[kind] == 0, kind
    for kind, n in rec_counts.items():
        if kind not in CONFIRM_CHAIN:
            assert on_counts[kind] == n, (kind, on_counts[kind], n)

    # suppression OFF: everything, and the five carry actor == RECORDED
    _, off = _run(FIXTURE, speed=50.0, suppress=False)
    off_counts = Counter(ev.kind for _, ev in off)
    assert off_counts == rec_counts
    for _, ev in off:
        if ev.kind in CONFIRM_CHAIN:
            assert ev.payload["actor"] == "RECORDED"


def test_replay_candidates_are_rebuilt_and_presented():
    """Requirement 11.9 / 11.10: each recorded `candidate` is reconstructed via
    build_candidate and presented before it is shown; on screen `writable`
    reflects the replay-side gate (closed while the recorded read-back is
    suppressed, open once it is re-emitted)."""
    _, on = _run(FIXTURE, speed=50.0, suppress=True)
    cands_on = [ev.payload for _, ev in on if ev.kind == "candidate"]
    apt = [c for c in cands_on if c["field"] == "apartment"]
    assert apt and all(c["read_back_required"] for c in apt)
    assert all(c["writable"] is False for c in apt), "gate stays closed: readback suppressed"

    _, off = _run(FIXTURE, speed=50.0, suppress=False)
    seq = [ev for _, ev in off if ev.kind in ("readback", "candidate")]
    after_rb = False
    opened = False
    for ev in seq:
        if ev.kind == "readback" and ev.payload["candidate_id"].endswith("c1"):
            after_rb = True
        if after_rb and ev.kind == "candidate" and ev.payload["field"] == "apartment":
            opened = opened or ev.payload["writable"]
    assert opened, "recorded read-back re-emitted with the chain opens the gate on the re-emit"


def test_property_10_replay_timing_within_100ms_at_speed_1(tmp_path):
    """Requirement 11.2 against the recorded fixture at speed 1.0. The fixture's
    first 6 s of timeline are replayed (its own events, its own `t` values) so the
    suite stays fast; every emission lands within +-100 ms of t0 + t."""
    events = read_jsonl(FIXTURE)
    window = [e for e in events if e["t"] <= 6.0]
    assert len(window) >= 8
    slice_path = tmp_path / "slice.jsonl"
    with slice_path.open("w", encoding="utf-8") as fh:
        for e in window:
            fh.write(json.dumps(e) + "\n")

    _, emitted = _run(slice_path, speed=1.0, suppress=True)
    by_kind = [(wall, ev) for wall, ev in emitted]
    t0_wall = by_kind[0][0]  # the `start` emission
    t0_rec = window[0]["t"]
    recorded_ts = iter(e["t"] for e in window if e["kind"] not in CONFIRM_CHAIN)
    worst = 0.0
    for wall, ev in by_kind:
        if ev.kind == "end" and window[-1]["kind"] != "end":
            continue  # synthesized end for a truncated slice
        t_rec = next(recorded_ts)
        expected = t0_wall + (t_rec - t0_rec)
        worst = max(worst, abs(wall - expected))
    assert worst <= 0.100, f"worst emission drift {worst*1000:.1f} ms"
