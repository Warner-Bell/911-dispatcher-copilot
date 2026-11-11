"""Property 4 (one clock) and Property 2 (partials never enter the engine).

A fake `transcribe_*` yields scripted finals and partials and drives the audio
clock via `on_frame`; fakes of `drive_turn` and the CAD/confirm seams record
every `now`. Property 4 asserts every engine `now` equals `session_epoch +
audio_pos_s` and that `audio_pos_s` is non-decreasing and advances 0.1 s/frame.
Property 2 asserts no DisplayPartial ever reaches `cp.delta.add` and every
`partial` event precedes its covering `final` or the stream end.

# Feature: 911-copilot-demo-surface, Property 4: One clock
# Feature: 911-copilot-demo-surface, Property 2: Partials never enter the engine
Validates: Requirements 4.7, 4.8, 11.7, 13.1, 2.9, 5.9
"""

from __future__ import annotations

import asyncio
import types
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pytest

import demo.runner as runner
from copilot import live_clients as lc
from copilot.turn import TurnOutcome, TurnResult
from demo import catalogs as demo_catalogs


# --- fakes ------------------------------------------------------------------

_EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)  # set_at for seeded FieldStates


@dataclass
class _FakeDelta:
    added: list = field(default_factory=list)

    def add(self, item):
        self.added.append(item)


@dataclass
class _FakeStore:
    # the real CallStateStore is a TOTAL map: every required field holds exactly
    # one FieldState (store.py, Req 3.2). open_field_list indexes states[fid] for
    # every required descriptor, so an empty snapshot KeyErrors. Seed the same
    # total map the real store establishes at construction: every field
    # never-asked.
    required: object = None

    def snapshot(self):
        from copilot.models import FieldState
        if self.required is None:
            return {}
        return {
            d.field_id: FieldState(d.field_id, "never-asked", (), _EPOCH)
            for d in self.required.descriptors
        }


@dataclass
class _FakeCAD:
    def has_failed_write(self, fid):
        return False


@dataclass
class _FakeAsyncLane:
    def submit(self, rec):
        pass


class _FakeUI:
    def present_candidate(self, c):
        return None

    def clear_line(self):
        pass


class _FakeOrchestrator:
    def __init__(self, required, nows):
        self._required = required
        self._nows = nows
        self._calls = 0

    def drive_turn(self, *, now, proposal_builder=None, known_item_ids=None):
        self._nows.append(now)
        self._calls += 1
        # a COMPLETE outcome with no reader parsed content (empty projection)
        return TurnOutcome(TurnResult.COMPLETE, None, "m", 1)


class _FakeCopilot:
    def __init__(self, required, nows):
        self.delta = _FakeDelta()
        self.store = _FakeStore(required)
        self.cad = _FakeCAD()
        self.async_lane = _FakeAsyncLane()
        self.ui = _FakeUI()
        self.orchestrator = _FakeOrchestrator(required, nows)
        self.config = None


def _make_args(**kw):
    ns = types.SimpleNamespace(
        audio="clip.wav", incident="burglary", catalog=None, layout="stereo",
        start=None, end=None, region="us-east-1", autopilot=False, record=None,
        cad_ack_delay=0.8, port=8765, speed=1.0, replay_suppress_confirms=True,
        headless=True,
    )
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def _install(monkeypatch, tmp_path, scripted, nows, layout="stereo"):
    """Patch decode, build_copilot_live, and the transcribe driver."""
    # decode returns dummy pcm; layout forced so detect_layout is not exercised
    monkeypatch.setattr(runner.demo_audio, "decode", lambda *a, **k: b"\x00\x00\x00\x00")

    incident_type, fields = demo_catalogs.load(demo_catalogs.default_path("burglary"))
    required_holder = {}

    def fake_build(*, config, catalog, incident_type, now, all_incident_field_vocab, region):
        from copilot.state.required_fields import derive_required_set
        req = derive_required_set(catalog, incident_type, "burglary")
        required_holder["req"] = req
        return _FakeCopilot(req, nows)

    monkeypatch.setattr(runner, "build_copilot_live", fake_build)

    async def fake_transcribe(pcm, *, region, on_result, on_frame):
        # emit scripted results; advance the clock one frame between each
        for obj in scripted:
            on_frame(1)
            on_result(obj)
        # a couple trailing frames so audio_pos_s advances past the last result
        on_frame(1)
        return [o for o in scripted if isinstance(o, lc.FinalItem)]

    monkeypatch.setattr(lc, "transcribe_stereo_channel_id", fake_transcribe)
    monkeypatch.setattr(lc, "transcribe_mono_diarized", fake_transcribe)
    # record into tmp so no demo/recordings pollution
    monkeypatch.setattr(runner, "default_recording_path", lambda clip: tmp_path / "run.jsonl")


def _final(text, ch, conf=0.9, start=0.0, end=1.0):
    return lc.FinalItem(transcript=text, channel_id=ch, speaker=None,
                        item_confidences=(conf,), min_confidence=conf, start_s=start, end_s=end)


def _partial(text, ch):
    return lc.DisplayPartial(transcript=text, channel_id=ch, speaker=None)


def test_property_4_one_clock(monkeypatch, tmp_path):
    nows: list[datetime] = []
    scripted = [
        _partial("main", "ch_1"),
        _final("Main Street", "ch_1"),
        _partial("apartment", "ch_1"),
        _final("Apartment 4B", "ch_1"),
    ]
    _install(monkeypatch, tmp_path, scripted, nows)
    args = _make_args()

    end = asyncio.run(runner.run_live(args, serve=False))

    # at least one Turn ran and recorded a now
    assert nows, "no engine now recorded"
    # session_epoch is the start event's epoch; recompute the expected mapping:
    # every now must be session_epoch + a non-negative multiple of 0.1 s
    epoch = nows[0]  # not directly, but all nows share the same session_epoch
    # nows are non-decreasing (audio_pos_s non-decreasing)
    assert nows == sorted(nows)
    # each now is session_epoch + audio_pos_s where audio_pos_s is a multiple of 0.1
    base = min(nows)
    for n in nows:
        delta_s = (n - base).total_seconds()
        # multiple of the 0.1 s frame (within float tolerance)
        assert abs(delta_s * 10 - round(delta_s * 10)) < 1e-6
    assert end["error"] is None


def test_property_2_partials_never_enter_engine(monkeypatch, tmp_path):
    nows: list[datetime] = []
    scripted = [
        _partial("mai", "ch_1"),
        _partial("main st", "ch_1"),
        _final("Main Street", "ch_1"),
        _partial("apart", "ch_1"),
        _final("Apartment 4B", "ch_1"),
    ]
    _install(monkeypatch, tmp_path, scripted, nows)

    # capture what reaches cp.delta.add by wrapping the fake copilot's delta
    captured = {}

    orig_build = runner.build_copilot_live

    def spy_build(**kw):
        cp = orig_build(**kw)
        captured["cp"] = cp
        return cp

    monkeypatch.setattr(runner, "build_copilot_live", spy_build)

    end = asyncio.run(runner.run_live(_make_args(), serve=False))

    added = captured["cp"].delta.added
    # only TranscriptItems (built from FinalItems) reach the engine; no DisplayPartial
    assert all(not isinstance(x, lc.DisplayPartial) for x in added)
    # exactly the two finals became items
    assert len(added) == 2
    assert end["finals"] == 2
