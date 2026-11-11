"""Recorder: append every Event to a JSONL Recording and keep an in-memory buffer.

Subscribes to the Event_Bus; on each Event appends one JSON line `{"t", "kind",
"payload"}` and flushes (Requirement 10.1), and retains it in `buffer` for
`GET /events` (Requirement 10.4). Default path is
`demo/recordings/<clip-stem>-<YYYYmmdd-HHMMSS>.jsonl` (Requirement 10.3). `t` is
seconds since the run's `start` Event, stamped by the bus (Requirement 10.5).

Requirements: 10.1, 10.2, 10.3, 10.4, 10.5
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .events import Event, EventBus

_RECORDINGS_DIR = Path(__file__).parent / "recordings"


def default_recording_path(clip: str) -> Path:
    """`demo/recordings/<clip-stem>-<YYYYmmdd-HHMMSS>.jsonl` (Requirement 10.3)."""
    stem = Path(clip).stem or "run"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return _RECORDINGS_DIR / f"{stem}-{stamp}.jsonl"


class Recorder:
    """Appends every Event to a Recording and keeps them in memory."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.buffer: list[dict] = []
        self._fh = self.path.open("w", encoding="utf-8")

    def subscribe_to(self, bus: EventBus) -> None:
        bus.subscribe(self._on_event)

    def _on_event(self, ev: Event) -> None:
        record = {"t": ev.t, "kind": ev.kind, "payload": ev.payload}
        self.buffer.append(record)
        if self._fh.closed:
            # after `end` the file is final, but the served dashboard keeps
            # rebuilding from `buffer` (post-end human confirms still resolve)
            return
        self._fh.write(json.dumps(record) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()
