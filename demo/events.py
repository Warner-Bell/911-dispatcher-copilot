"""Event and Event_Bus: the in-process publish channel shared by live and replay.

Every Event is `{t, kind, payload}` where `t` is float seconds since the run's
`start` Event (Requirement 16.1). `kind` is restricted to the 14 kinds in
`KINDS` (Requirement 16.2). The bus stamps `t` at publish time from a
caller-supplied `start` monotonic reference; the Recorder and the Server both
subscribe.

Requirements: 16.1, 16.2
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

# The 14 event kinds (Requirement 16.2). Any other kind is rejected at publish.
KINDS = frozenset(
    {
        "start",
        "clock",
        "partial",
        "final",
        "turn",
        "candidate",
        "state",
        "open_fields",
        "readback",
        "confirm",
        "refused",
        "reject",
        "cad_write",
        "end",
    }
)


@dataclass(frozen=True)
class Event:
    """One object on the Event_Bus (Requirement 16.1)."""

    t: float  # float seconds since the run's `start` Event
    kind: str
    payload: dict[str, Any]


class EventBus:
    """In-process publish channel. `subscribe(cb)` registers a callback invoked
    synchronously in emission order on every `publish`. `publish(kind, payload)`
    stamps `t` as seconds elapsed since `start` (a monotonic reference captured
    when the bus is constructed or reset via `mark_start`).
    """

    def __init__(self) -> None:
        self._subscribers: list[Callable[[Event], None]] = []
        self._start: float = time.monotonic()

    def mark_start(self) -> None:
        """Reset the `t` origin to now. Called when the run's `start` Event is
        about to be published so every subsequent `t` is measured from `start`."""
        self._start = time.monotonic()

    def subscribe(self, cb: Callable[[Event], None]) -> None:
        self._subscribers.append(cb)

    def publish(self, kind: str, payload: dict[str, Any]) -> Event:
        """Stamp `t` and fan the Event out to every subscriber in order.

        `kind` must be one of `KINDS`. The `start` Event resets the `t` origin so
        it always carries `t` near 0.0 and every later Event is relative to it.
        """
        if kind not in KINDS:
            raise ValueError(f"unknown event kind: {kind!r}")
        if kind == "start":
            self.mark_start()
        ev = Event(t=time.monotonic() - self._start, kind=kind, payload=payload)
        for cb in self._subscribers:
            cb(ev)
        return ev
