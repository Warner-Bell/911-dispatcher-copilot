"""Turn coalescing decision core (Requirement 6.1-6.3, 6.8).

The Demo_Runner runs at most one Turn at a time. A `final` that arrives while a
Turn is in flight does not start a concurrent Turn; its Transcript_Item stays in
the delta for the next scheduled Turn. This class isolates that decision so it
is testable in a stateful property (Property 5) and reused verbatim by the
runner, rather than reimplemented in the test.

`_uncommitted` mirrors the engine delta abstractly: it accumulates finals since
the last COMPLETE Turn and is cleared on a COMPLETE (the engine advances the
watermark) but retained on a FAULTED Turn (the watermark does not advance, so the
faulted Turn's items reappear in the next delta).
"""

from __future__ import annotations


class TurnCoalescer:
    def __init__(self) -> None:
        self.in_flight = False
        self.pending = False
        self._uncommitted: list = []
        # how many leading items of `_uncommitted` the in-flight Turn consumed
        # (the size of its start snapshot); its watermark advances past exactly
        # these on COMPLETE. Finals that arrive mid-Turn sit past this prefix.
        self._in_flight_consumed = 0
        # for observability / testing: the delta snapshot each started Turn consumed
        self.turns_started: list[list] = []

    def on_final(self, item) -> bool:
        """A final arrived. Returns True iff a Turn should start now."""
        self._uncommitted.append(item)
        if self.in_flight:
            self.pending = True
            return False
        self._begin()
        return True

    def _begin(self) -> None:
        if self.in_flight:
            raise AssertionError("at most one Turn in flight (coalescing invariant)")
        self.in_flight = True
        self.pending = False
        snapshot = list(self._uncommitted)
        self._in_flight_consumed = len(snapshot)
        self.turns_started.append(snapshot)

    def on_complete(self, faulted: bool) -> bool:
        """A Turn finished. On COMPLETE the watermark advances past exactly the
        items this Turn consumed (its start snapshot), so only that leading prefix
        clears; finals that arrived mid-Turn are retained for the next Turn's
        delta (Req 6.2). On FAULTED nothing clears (watermark does not advance),
        so the faulted Turn's items reappear in the next delta. Returns True iff a
        follow-on Turn starts now."""
        if not faulted:
            del self._uncommitted[: self._in_flight_consumed]
        self._in_flight_consumed = 0
        self.in_flight = False
        if self.pending:
            self._begin()
            return True
        return False

    @property
    def uncommitted_count(self) -> int:
        return len(self._uncommitted)
