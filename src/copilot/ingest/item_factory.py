"""Transcript_Item construction, clock domains, and channel attribution.

Emits item text, channel label, per-item confidence in 0.0-1.0, session-relative
start/end timestamps, and the wall-clock projection session_epoch + offset for
each. Channel attribution comes from the Transcribe channel label, never from
acoustic separation, for every timestamp-overlap geometry (Req 1.5). Dispatcher
speech is ch_0, Caller speech is ch_1.

Requirements: 1.2, 1.5, 1.7, 1.10
"""

from __future__ import annotations

from datetime import datetime, timedelta

from ..models import TranscriptItem
from .attributes import resolve_attributes


def build_item(
    *,
    item_id: str,
    text: str,
    raw_channel: str | None,
    raw_confidence: float | None,
    start_s: float,
    end_s: float,
    session_epoch: datetime,
    stabilized_partial: bool,
    mono: bool = False,
    diarization_caveat: str | None = None,
) -> TranscriptItem:
    """Build one Transcript_Item.

    In dual-channel mode attribution is channel-id and comes from the label.
    In mono mode attribution is diarization-derived (see diarization.py, which is
    the entry point for mono); this factory carries the flag through.
    """
    attrs = resolve_attributes(raw_channel, raw_confidence)
    attribution = "diarization-derived" if mono else "channel-id"
    return TranscriptItem(
        item_id=item_id,
        text=text,
        channel=attrs.channel,  # type: ignore[arg-type]
        confidence=attrs.confidence,
        start_s=start_s,
        end_s=end_s,
        start_wall=session_epoch + timedelta(seconds=start_s),
        end_wall=session_epoch + timedelta(seconds=end_s),
        stabilized_partial=stabilized_partial,
        attribution=attribution,  # type: ignore[arg-type]
        diarization_caveat=diarization_caveat if mono else None,
    )
