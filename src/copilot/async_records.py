"""TurnRecord capture into the Async_Lane (Req 11.2, 11.4, 11.5).

One record per Turn keyed by Turn and capture time, containing every
Transcript_Item of the Turn, every Field_Candidate with its covering confidences
and Verifier classification, the Suggested_Line, and every Dispatcher
confirmation with the candidate it applies to, retrievable within 5 seconds. Also
captured: TurnTiming, abort reasons, stop-latency breaches, grammar violations,
rejected proposals, model substitutions, rejected config values.

PII posture (design): records carry raw transcript. Encrypt at rest under a
customer-managed key, classify transcript/confidence as sensitive, scope read to
the retrospective-QA role, apply retention + classification to the Dispatcher
identity on each Confirmation. This module models the record shape and the
5-second failure-recording contract; the encryption/CMK/schema classification is
a deployment concern realized in the store (section 12).

Requirements: 11.2, 11.4, 11.5
"""

from __future__ import annotations

from datetime import datetime
from typing import Sequence

from .async_lane import AsyncLane, FailureRecord, compute_retain_until
from .models import (
    Confirmation,
    FieldCandidate,
    SuggestedLine,
    TranscriptItem,
    TurnRecord,
    TurnTiming,
)


def capture_turn(
    lane: AsyncLane,
    *,
    turn_id: str,
    captured_at: datetime,
    transcript_items: Sequence[TranscriptItem],
    candidates: Sequence[FieldCandidate],
    suggested_line: SuggestedLine | None,
    confirmations: Sequence[Confirmation],
    timing: TurnTiming,
    faults: Sequence[str],
    retention_days: int,
) -> TurnRecord:
    """Build and submit the Turn record. submit() never blocks."""
    record = TurnRecord(
        turn_id=turn_id,
        captured_at=captured_at,
        transcript_items=tuple(transcript_items),
        candidates=tuple(candidates),
        suggested_line=suggested_line,
        confirmations=tuple(confirmations),
        timing=timing,
        faults=tuple(faults),
        retain_until=compute_retain_until(captured_at, retention_days),
    )
    lane.submit(record)
    return record


def record_async_failure(
    lane: AsyncLane,
    *,
    operation: str,
    turn_id: str | None,
    unstored_elements: Sequence[str],
    now: datetime,
) -> FailureRecord:
    """Record an Async_Lane failure outside the hot path within 5 seconds,
    naming the failed operation, the affected Turn, and the unstored elements
    (Req 11.4)."""
    fr = FailureRecord(
        operation=operation,
        turn_id=turn_id,
        unstored_elements=tuple(unstored_elements),
        recorded_at=now,
    )
    lane.submit(fr)
    return fr
