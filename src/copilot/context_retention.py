"""Bounded retention for unmapped caller context (Req 4.3/4.4 remediation).

The design requires a caller-stated value that maps to no field to be RETAINED as
unmapped context and made available to the model on EVERY subsequent Turn
(extractor.py docstring; Req 4.3/4.4). Rendered verbatim into every Turn's
variable block (prompt_builder.build_variable -> the UNMAPPED_CONTEXT line), an
unbounded retention set grows the hot-path payload without limit over a long
call: linear token/latency cost that never comes back down. This is an open design risk to measure.

This module is the bounded retention component. It is used by the Turn loop:
TurnOrchestrator owns a RetentionBuffer, appends each COMPLETE/ABORTED Turn's
parsed CTX lines, and exposes unmapped_context_for_next_turn() (the config-bounded
snapshot the caller renders into the next Turn's variable block). The buffer
itself stays PURE (no I/O, deterministic); the bound comes from
Config.unmapped_context_max_items / _max_chars. A FAULTED Turn retains nothing.

Eviction policy: keep the MOST-RECENT items (a live call accumulates context and
recent context is the most relevant; oldest is evicted first). max_items is the
primary hard cap; max_chars is an optional secondary cap on the summed length of
retained strings. At least the single most-recent item is always kept when the
buffer is non-empty and a positive cap is set, so the newest context is never
dropped to satisfy a char cap.
"""

from __future__ import annotations

from typing import Iterable


class RetentionBuffer:
    """Append-only accumulator of unmapped-context strings with a bounded view."""

    def __init__(self, items: Iterable[str] | None = None) -> None:
        self._items: list[str] = list(items) if items is not None else []

    def append(self, new_items: Iterable[str]) -> None:
        for it in new_items:
            self._items.append(it)

    def __len__(self) -> int:
        return len(self._items)

    def all(self) -> list[str]:
        """The full retained set (unbounded, chronological). This is the current,
        unbounded behavior; snapshot() is the bounded replacement."""
        return list(self._items)

    def snapshot(self, *, max_items: int | None = None,
                 max_chars: int | None = None) -> list[str]:
        """Return the bounded, chronological view fed to build_variable.

        Keeps the most-recent items. max_items caps the count; max_chars caps the
        summed length of the kept strings. Both None -> the full set (unbounded).
        Always keeps >=1 item when non-empty and a positive cap is set.
        """
        items = self._items
        if not items:
            return []

        kept = items
        if max_items is not None:
            if max_items <= 0:
                return []
            kept = kept[-max_items:]

        if max_chars is not None:
            if max_chars <= 0:
                # keep only the single most-recent (never drop newest context)
                return [kept[-1]]
            selected: list[str] = []
            total = 0
            for it in reversed(kept):  # newest first
                if selected and total + len(it) > max_chars:
                    break
                selected.append(it)
                total += len(it)
            selected.reverse()  # back to chronological
            kept = selected

        return list(kept)


def bound_unmapped_context(items: Iterable[str], *, max_items: int | None = None,
                           max_chars: int | None = None) -> list[str]:
    """Stateless convenience wrapper over RetentionBuffer.snapshot for callers
    that already hold the full list and just need it bounded before rendering."""
    return RetentionBuffer(items).snapshot(max_items=max_items, max_chars=max_chars)
