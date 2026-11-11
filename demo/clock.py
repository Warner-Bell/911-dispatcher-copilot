"""AudioClock: the demo's single clock (Requirements 4.6, 4.7, 4.8, 4.9, 16.1).

The Demo_Runner is the only clock owner. `now = session_epoch + audio_pos_s` is
handed to every engine call, live and in replay, so the engine's 10 s deflection
window and 5 s CAD timeout run on the audio clock rather than wall time. Calling
`datetime.now()` for anything the engine consumes is a defect against
Requirement 4.8.

`audio_pos_s` advances by FRAME_MS/1000 per frame sent (Requirement 4.7). `t0`
is the monotonic reading captured when the first frame is sent (Requirement
4.6), used only for frame pacing and latency measurement, never handed to the
engine. `on_tick` callbacks fire on every 500 ms `audio_pos_s` boundary
(Requirement 4.9); the Mock_CAD and the CAD timeout scheduler subscribe.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from typing import Callable

FRAME_MS = 100  # one frame is 100 ms of audio (engine live_clients.FRAME_MS)
TICK_S = 0.5  # clock events / hook boundary, every 500 ms of audio


class AudioClock:
    """Single clock: `session_epoch` (wall datetime of the first frame) plus
    `audio_pos_s` (seconds of audio sent so far)."""

    def __init__(self, session_epoch: datetime) -> None:
        self.session_epoch = session_epoch
        self.audio_pos_s: float = 0.0
        self.t0: float | None = None  # monotonic, set when the first frame is sent
        self.on_tick: list[Callable[[float], None]] = []
        self._last_tick_index = 0  # count of 500 ms boundaries already fired

    def start(self) -> None:
        """Capture `t0` at the moment the first frame is sent (Requirement 4.6)."""
        if self.t0 is None:
            self.t0 = time.monotonic()

    def now(self) -> datetime:
        """The engine clock: `session_epoch + audio_pos_s` (Requirement 4.8)."""
        return self.session_epoch + timedelta(seconds=self.audio_pos_s)

    def advance(self, frames: int = 1) -> None:
        """Advance `audio_pos_s` by `frames` frames of FRAME_MS each
        (Requirement 4.7) and fire `on_tick` for every 500 ms boundary crossed
        (Requirement 4.9). `audio_pos_s` is non-decreasing."""
        if self.t0 is None:
            self.start()
        self.audio_pos_s += frames * (FRAME_MS / 1000.0)
        self._fire_ticks()

    def set_pos(self, audio_pos_s: float) -> None:
        """Set `audio_pos_s` directly (replay reads it from recorded `clock`
        events). Fires `on_tick` for any 500 ms boundary crossed."""
        self.audio_pos_s = audio_pos_s
        self._fire_ticks()

    def _fire_ticks(self) -> None:
        target_index = int(self.audio_pos_s / TICK_S + 1e-9)
        while self._last_tick_index < target_index:
            self._last_tick_index += 1
            for cb in list(self.on_tick):
                cb(self.audio_pos_s)
