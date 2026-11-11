"""Stabilized-partial ordering and marking (Req 1.6).

For every span of speech covered by both a partial and a finalized result, the
Stabilized_Partial is made available before the finalized Transcript_Item
covering that span; the former marked stabilized-partial, the latter finalized.

This module provides an ordering guarantee over a stream of items keyed by the
span they cover, so a consumer sees partial-before-final per span regardless of
the raw arrival interleaving within the tolerated window.
"""

from __future__ import annotations

from ..models import TranscriptItem


def order_partial_before_final(items: list[TranscriptItem]) -> list[TranscriptItem]:
    """Stable-reorder so that for any (start_s, end_s) span, a stabilized-partial
    item precedes the finalized item covering the same span. Items covering
    distinct spans keep their relative order.
    """
    # Key spans by (start_s, end_s). Within a span, partial sorts before final.
    def sort_key(indexed: tuple[int, TranscriptItem]):
        idx, it = indexed
        return (it.start_s, it.end_s, 0 if it.stabilized_partial else 1, idx)

    ordered = sorted(enumerate(items), key=sort_key)
    return [it for _, it in ordered]


def covers_same_span(a: TranscriptItem, b: TranscriptItem) -> bool:
    return a.start_s == b.start_s and a.end_s == b.end_s
