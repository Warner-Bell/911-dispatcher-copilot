"""Test doubles for every external boundary.

Nothing here touches a live service. Only section 12 integration/smoke tasks
and the CAD-stub row in 9.6 use real AWS/CAD.

Requirements: 1.2, 2.8, 6.8, 10.2
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterator


# --- Controllable clock (both session-relative and wall-clock domains) -----


class FakeClock:
    """A monotonic-ish controllable clock for deterministic timing tests."""

    def __init__(self, epoch: datetime | None = None) -> None:
        self._epoch = epoch or datetime(2026, 1, 1, tzinfo=timezone.utc)
        self._now = self._epoch

    @property
    def epoch(self) -> datetime:
        return self._epoch

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> datetime:
        self._now = self._now + timedelta(seconds=seconds)
        return self._now

    def wall_of(self, offset_s: float) -> datetime:
        """Project a session-relative offset into the wall-clock domain."""
        return self._epoch + timedelta(seconds=offset_s)


# --- Fake Transcribe result stream -----------------------------------------


@dataclass
class FakeTranscribePayload:
    """A raw Transcribe-shaped payload. Fields may be missing to exercise the
    absent-attribute policy (Req 1.12)."""

    text: str
    channel: str | None
    confidence: float | None
    start_s: float
    end_s: float
    is_partial: bool = False
    item_id: str | None = None


class FakeTranscribeStream:
    """Emits raw payloads, including malformed ones (absent channel/confidence)."""

    def __init__(self, payloads: list[FakeTranscribePayload], open_delay_s: float = 0.0,
                 fail_open: bool = False, terminate_after: int | None = None) -> None:
        self._payloads = payloads
        self.open_delay_s = open_delay_s
        self.fail_open = fail_open
        self.terminate_after = terminate_after
        self.opened = False

    def open(self) -> None:
        if self.fail_open:
            raise TimeoutError("transcribe session failed to open")
        self.opened = True

    def __iter__(self) -> Iterator[FakeTranscribePayload]:
        for i, p in enumerate(self._payloads):
            if self.terminate_after is not None and i >= self.terminate_after:
                raise ConnectionError("transcribe session terminated mid-call")
            yield p


# --- Fake Bedrock ConverseStream -------------------------------------------


class FakeBedrockStream:
    """Token-level stream with controllable inter-token gaps and truncation.

    tokens: the list of string chunks the model 'emits'.
    truncate_at: if set, stop emitting after this many tokens (simulates a
      truncated / faulted response).
    raise_error: if set, raise on invoke to simulate an inference error.
    """

    def __init__(self, tokens: list[str], truncate_at: int | None = None,
                 raise_error: Exception | None = None,
                 gaps_s: list[float] | None = None,
                 clock: FakeClock | None = None) -> None:
        self._tokens = tokens
        self._truncate_at = truncate_at
        self._raise_error = raise_error
        self._gaps = gaps_s or []
        self._clock = clock
        self.invocations = 0
        self.last_model_id: str | None = None

    def invoke(self, prefix: Any, variable: str, model_id: str) -> Iterator[str]:
        self.invocations += 1
        self.last_model_id = model_id
        if self._raise_error is not None:
            raise self._raise_error
        limit = self._truncate_at if self._truncate_at is not None else len(self._tokens)
        for i, tok in enumerate(self._tokens[:limit]):
            if self._clock is not None and i < len(self._gaps):
                self._clock.advance(self._gaps[i])
            yield tok


# --- Fake CAD endpoint ------------------------------------------------------


@dataclass
class FakeCADResponse:
    ok: bool
    error: str | None = None


class FakeCAD:
    """error / success / delayed-success-past-5s, driven by scripted responses."""

    def __init__(self) -> None:
        self.writes: list[dict[str, Any]] = []
        self._scripted: list[FakeCADResponse] = []
        self._delays_s: list[float] = []

    def script(self, responses: list[FakeCADResponse], delays_s: list[float] | None = None) -> None:
        self._scripted = list(responses)
        self._delays_s = list(delays_s or [])

    def write(self, field_id: str, value: str) -> tuple[FakeCADResponse, float]:
        self.writes.append({"field_id": field_id, "value": value})
        idx = len(self.writes) - 1
        resp = self._scripted[idx] if idx < len(self._scripted) else FakeCADResponse(ok=True)
        delay = self._delays_s[idx] if idx < len(self._delays_s) else 0.0
        return resp, delay


# --- Fake Dispatcher_UI sink ------------------------------------------------


@dataclass
class UICall:
    method: str
    args: tuple[Any, ...]
    received_at: datetime | None


class FakeDispatcherUI:
    """Records every call with a receipt timestamp."""

    def __init__(self, clock: FakeClock | None = None) -> None:
        self.calls: list[UICall] = []
        self._clock = clock
        self.displayed_line: str | None = None
        self.words: list[str] = []

    def _stamp(self) -> datetime | None:
        return self._clock.now() if self._clock else None

    def relay_word(self, word: str) -> None:
        self.words.append(word)
        self.calls.append(UICall("relay_word", (word,), self._stamp()))

    def clear_line(self) -> None:
        self.words = []
        self.displayed_line = None
        self.calls.append(UICall("clear_line", (), self._stamp()))

    def render_open_fields(self, open_list: Any, states: Any) -> None:
        self.calls.append(UICall("render_open_fields", (open_list, states), self._stamp()))

    def present_candidate(self, c: Any) -> None:
        self.calls.append(UICall("present_candidate", (c,), self._stamp()))

    def method_calls(self, name: str) -> list[UICall]:
        return [c for c in self.calls if c.method == name]
