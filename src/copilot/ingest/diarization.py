"""Mono-channel diarization fallback labelling (Req 1.8, 1.9).

One-channel audio attributes speech by speaker diarization; every resulting
attribution is labelled diarization-derived and carries the configured accuracy
caveat. The label travels with the item so a state derived from diarized
attribution is visibly weaker evidence than one derived from a channel label.

OPEN RISK (carried from the GOLDEN register at Medium severity): diarization
accuracy on real PSAP audio is unmeasured. Requirement 9's Dispatcher-precedence
logic and Requirement 3.3's ch_1 evidence rule both key on attribution, so mono
deployments operate with a weaker guarantee than dual-channel deployments. This
is a deployment-time disclosure, not a UI nicety, and no test here measures it.
"""

from __future__ import annotations

from datetime import datetime

from ..models import TranscriptItem
from .item_factory import build_item


def build_diarized_item(
    *,
    item_id: str,
    text: str,
    speaker_channel: str,  # diarization's best guess: "ch_0" or "ch_1"
    raw_confidence: float | None,
    start_s: float,
    end_s: float,
    session_epoch: datetime,
    stabilized_partial: bool,
    diarization_caveat: str,
) -> TranscriptItem:
    """Build a mono-derived item. attribution is always diarization-derived and
    the caveat is always attached."""
    return build_item(
        item_id=item_id,
        text=text,
        raw_channel=speaker_channel,
        raw_confidence=raw_confidence,
        start_s=start_s,
        end_s=end_s,
        session_epoch=session_epoch,
        stabilized_partial=stabilized_partial,
        mono=True,
        diarization_caveat=diarization_caveat,
    )
