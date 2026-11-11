"""Delta_Accumulator and submission watermark.

The watermark is over Transcript_Item identifiers. The first Turn's delta covers
every item received since the call began (Req 2.9). Per Req 2.4, the delta is
measured from the last item submitted to the previous inference THAT COMPLETED
WITHOUT any Req 2.8 fault condition. So the watermark advances ONLY on a
non-faulted Turn, and a faulted Turn's items are re-included in the next Turn's
delta — no item is permanently excluded from every inference by a transient
fault.

Mechanism: build_delta() returns the items after the committed watermark. The
watermark is advanced by commit_watermark() which the Turn calls ONLY when the
response is COMPLETE. A fault leaves the watermark where it was, so the next
delta re-includes the faulted Turn's items.

Requirements: 2.4, 2.9
"""

from __future__ import annotations

from ..models import TranscriptItem


class DeltaAccumulator:
    def __init__(self) -> None:
        self._items: list[TranscriptItem] = []
        self._committed_watermark = 0  # index into _items; items[:wm] already reconciled

    def add(self, item: TranscriptItem) -> None:
        self._items.append(item)

    def build_delta(self) -> list[TranscriptItem]:
        """Every item after the committed watermark. Includes a faulted Turn's
        items because the watermark did not advance for that Turn."""
        return self._items[self._committed_watermark :]

    def commit_watermark(self) -> None:
        """Advance the watermark to cover everything currently accumulated. Called
        ONLY on a COMPLETE (non-faulted) Turn."""
        self._committed_watermark = len(self._items)

    @property
    def watermark(self) -> int:
        return self._committed_watermark

    def all_items(self) -> list[TranscriptItem]:
        return list(self._items)

    def known_item_ids(self) -> frozenset[str]:
        """Every Transcript_Item id this accumulator has ever received (committed
        or not). This is the citation universe a Turn may legitimately reference:
        the Gap_Tracker rejects any proposal citing an id outside it
        ("unknown-citation"). Exposed so a self-assembling Turn can derive the set
        instead of relying on the caller to track it (a caller that omitted it saw
        every proposal silently rejected; observed 2026-09-10 on real audio)."""
        return frozenset(i.item_id for i in self._items)
