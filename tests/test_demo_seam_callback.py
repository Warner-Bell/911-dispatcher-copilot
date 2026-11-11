"""Property 1: Callback completeness and order (engine seam 1).

For any stream, the sequence of FinalItems passed to `on_result` equals the
returned list, element for element and in order; every non-final result yields a
DisplayPartial to `on_result`; with `on_result=None` the returned list is
identical to the pre-change behavior (finals only, in order).

The amazon_transcribe client/handler are patched with fakes so the test is
host-side and AWS-free. The fake reproduces the handler contract `_drive` relies
on: `client.start_stream_transcription(...)` returns a stream with an
`input_stream` (accepts audio events, end_stream) and an `output_stream`;
`handler.handle_events()` drives `handle_transcript_event` once per scripted
transcript event.

# Feature: 911-copilot-demo-surface, Property 1: Callback completeness and order
Validates: Requirements 2.2, 2.3, 2.5, 2.6, 17.4
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import types
from dataclasses import dataclass

from hypothesis import given, settings
from hypothesis import strategies as st

import copilot.live_clients as lc


# --- Fake amazon_transcribe result shapes ----------------------------------


@dataclass
class _Item:
    confidence: float | None = None
    speaker: str | None = None


@dataclass
class _Alt:
    transcript: str
    items: list


@dataclass
class _Result:
    is_partial: bool
    alternatives: list
    channel_id: str | None = None
    start_time: float = 0.0
    end_time: float = 0.0


class _Transcript:
    def __init__(self, results):
        self.results = results


class _TranscriptEvent:
    def __init__(self, results):
        self.transcript = _Transcript(results)


# --- Fake stream plumbing ---------------------------------------------------


class _InputStream:
    async def send_audio_event(self, audio_chunk):
        pass

    async def end_stream(self):
        pass


class _OutputStream:
    pass


class _Stream:
    def __init__(self, events):
        self.input_stream = _InputStream()
        self.output_stream = _OutputStream()
        self._events = events


class _FakeClient:
    def __init__(self, region=None):
        self._events = _CURRENT_EVENTS

    async def start_stream_transcription(self, **kwargs):
        return _Stream(self._events)


# module-level channel for the scripted events the handler will replay
_CURRENT_EVENTS: list = []


def _install_fake_transcribe(events):
    """Patch the lazy amazon_transcribe imports _drive performs.

    Returns a context manager that installs the fake modules and restores the
    previous sys.modules entries on exit (so it is safe under Hypothesis, which
    reuses the same test function across generated inputs).
    """
    global _CURRENT_EVENTS
    _CURRENT_EVENTS = events

    client_mod = types.ModuleType("amazon_transcribe.client")
    handlers_mod = types.ModuleType("amazon_transcribe.handlers")

    class _BaseHandler:
        def __init__(self, output_stream):
            self._output_stream = output_stream

        async def handle_events(self):
            # replay every scripted transcript event through the subclass hook
            for ev in _CURRENT_EVENTS:
                await self.handle_transcript_event(ev)

    client_mod.TranscribeStreamingClient = _FakeClient
    handlers_mod.TranscriptResultStreamHandler = _BaseHandler

    pkg = types.ModuleType("amazon_transcribe")
    pkg.client = client_mod
    pkg.handlers = handlers_mod

    @contextlib.contextmanager
    def _ctx():
        names = ("amazon_transcribe", "amazon_transcribe.client", "amazon_transcribe.handlers")
        saved = {n: sys.modules.get(n) for n in names}
        sys.modules["amazon_transcribe"] = pkg
        sys.modules["amazon_transcribe.client"] = client_mod
        sys.modules["amazon_transcribe.handlers"] = handlers_mod
        # _drive paces frames at real time (`await asyncio.sleep(FRAME_MS/1000)`);
        # that pacing is irrelevant to callback completeness/order and would make
        # the Hypothesis loop (250 examples x ~0.5 s/call) run for minutes. Zero it
        # for the duration of the fake so every example runs instantly. No assertion
        # in this file depends on timing.
        saved_frame_ms = lc.FRAME_MS
        lc.FRAME_MS = 0
        try:
            yield
        finally:
            lc.FRAME_MS = saved_frame_ms
            for n, mod in saved.items():
                if mod is None:
                    sys.modules.pop(n, None)
                else:
                    sys.modules[n] = mod

    return _ctx()


# --- Strategies -------------------------------------------------------------


def _result_strategy():
    alt = st.builds(
        _Alt,
        transcript=st.text(min_size=0, max_size=12),
        items=st.lists(
            st.builds(_Item, confidence=st.one_of(st.none(), st.floats(0.0, 1.0)),
                      speaker=st.one_of(st.none(), st.sampled_from(["0", "1"]))),
            max_size=3,
        ),
    )
    return st.builds(
        _Result,
        is_partial=st.booleans(),
        alternatives=st.one_of(st.just([]), alt.map(lambda a: [a])),
        channel_id=st.one_of(st.none(), st.sampled_from(["ch_0", "ch_1"])),
        start_time=st.floats(0.0, 100.0),
        end_time=st.floats(0.0, 100.0),
    )


def _events_strategy():
    return st.lists(
        st.lists(_result_strategy(), max_size=3).map(_TranscriptEvent),
        max_size=6,
    )


def _split_count(res):
    """Number of FinalItems _drive emits for one non-partial result: one per
    contiguous speaker run when the items carry >=2 distinct speaker labels
    (mono diarization interleave), else 1. Mirrors live_clients._split_final."""
    items = list(res.alternatives[0].items or [])
    labels = {getattr(it, "speaker", None) for it in items
              if getattr(it, "speaker", None) is not None}
    if len(labels) < 2:
        return 1
    count = 0
    last_spk = None
    for it in items:
        spk = getattr(it, "speaker", None)
        is_punct = getattr(it, "item_type", None) == "punctuation"
        if count and (is_punct or last_spk == spk):
            continue
        count += 1
        last_spk = spk
    return count


def _expected_finals(events):
    """Finals the handler collects: non-partial results with >=1 alternative, in
    order. A mono result whose items span two speakers is split into one final
    per contiguous speaker run (live_clients._split_final, Req 1.7/1.10), so a
    two-speaker result contributes two finals; single-speaker/stereo results
    contribute one."""
    out = []
    for ev in events:
        for res in ev.transcript.results:
            if not res.alternatives:
                continue
            if res.is_partial:
                continue
            out.extend([res] * _split_count(res))
    return out


@settings(max_examples=150, deadline=None)
@given(events=_events_strategy())
def test_callback_completeness_and_order(events):
    received: list = []
    with _install_fake_transcribe(events):
        finals = asyncio.run(lc._drive(b"\x00\x00" * 10, 4, on_result=received.append))

    # returned finals equal the finals the callback received, element for element
    received_finals = [r for r in received if isinstance(r, lc.FinalItem)]
    assert received_finals == finals  # order and identity (Req 2.5, 2.6)
    assert len(received_finals) == len(_expected_finals(events))

    # every non-final result yields exactly one DisplayPartial (Req 2.4)
    received_partials = [r for r in received if isinstance(r, lc.DisplayPartial)]
    expected_partials = sum(
        1 for ev in events for res in ev.transcript.results
        if res.alternatives and res.is_partial
    )
    assert len(received_partials) == expected_partials

    # DisplayPartial is a distinct type from FinalItem (Req 2.7)
    assert not any(isinstance(p, lc.FinalItem) for p in received_partials)


@settings(max_examples=100, deadline=None)
@given(events=_events_strategy())
def test_on_result_none_is_unchanged_behavior(events):
    with _install_fake_transcribe(events):
        finals = asyncio.run(lc._drive(b"\x00\x00" * 10, 4))  # on_result=None
    # returns the finals-only list, in order, identical to pre-change behavior
    assert len(finals) == len(_expected_finals(events))
    assert all(isinstance(f, lc.FinalItem) for f in finals)
