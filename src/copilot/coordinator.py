"""Coordinator: arbitration, atomic emission, unified abort, supersede watch.

Arbitration (Req 8.1-8.4): a Turn with >=1 candidate line emits exactly one
Suggested_Line; more than one is ranked by Open_Field_List position of the
addressed field, unaddressed candidates last, then latest cited ch_1 end
timestamp; discarded candidates never reach the UI. Emission is atomic: line and
Field_Candidate set leave in one emission, including an empty set and no line.

Unified abort (Req 9.3-9.9): one abort_line with three callers — ch_0 supersede,
prohibited-assertion, second LINE block. Each stops relay, clears the partial,
retains every Field_Candidate + confirmation state, records the abort. The stop
is UNCONDITIONAL; 250 ms is a recorded bound, not a deadline. A ch_0 supersede
stop completing later than 250 ms records a stop-latency breach naming the Turn
and elapsed ms (Req 9.9); it does not excuse or abandon the stop.

Supersede test (Req 9.3): a ch_0 item (incl Stabilized_Partial) whose start
timestamp is at or after first_line_token_delivered_at supersedes the line.

Requirements: 8.1, 8.2, 8.3, 8.4, 9.3, 9.4, 9.7, 9.8, 9.9
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Callable, Sequence

from .models import FieldCandidate, SuggestedLine, TranscriptItem

STOP_BOUND_MS = 250.0


class AbortReason(Enum):
    CH0_SUPERSEDE = "ch_0_supersede"
    PROHIBITED_ASSERTION = "prohibited_assertion"
    SECOND_LINE_BLOCK = "second_LINE_block"


@dataclass
class CandidateLine:
    """A candidate Suggested_Line before arbitration."""

    text: str
    form: str  # question | restatement
    addressed_field_id: str | None
    cited_ch1_end_s: float | None  # latest cited ch_1 end timestamp, or None
    composition_attempts: int


@dataclass
class TurnEmission:
    suggested_line: SuggestedLine | None
    candidates: tuple[FieldCandidate, ...]


@dataclass
class StopRecord:
    turn_id: str
    reason: AbortReason
    stop_requested_at: datetime
    stop_completed_at: datetime
    elapsed_ms: float
    is_breach: bool  # only ch_0 supersede over 250 ms is a Req 9.9 breach


def rank_candidate_lines(
    candidates: Sequence[CandidateLine], open_field_list: Sequence[str]
) -> list[CandidateLine]:
    """Req 8.2 ranking: open-list position of addressed field; unaddressed last;
    ties by latest cited ch_1 end timestamp (descending)."""
    position = {fid: i for i, fid in enumerate(open_field_list)}

    def key(c: CandidateLine):
        if c.addressed_field_id in position:
            pos = position[c.addressed_field_id]
            addressed_rank = 0
        else:
            pos = 0
            addressed_rank = 1  # unaddressed after every addressed
        # later ch_1 end timestamp ranks first -> negate for ascending sort
        ts = -(c.cited_ch1_end_s if c.cited_ch1_end_s is not None else float("-inf"))
        return (addressed_rank, pos, ts)

    return sorted(candidates, key=key)


class Coordinator:
    def __init__(
        self,
        turn_id: str,
        async_submit: Callable[[object], None] = lambda r: None,
        ui_clear: Callable[[], None] = lambda: None,
    ) -> None:
        self._turn_id = turn_id
        self._async = async_submit
        self._ui_clear = ui_clear
        self._first_line_token_delivered_at: datetime | None = None
        self._relaying = False
        self._retained_candidates: tuple[FieldCandidate, ...] = ()
        self._stopped = False

    def mark_first_token(self, at: datetime) -> None:
        self._first_line_token_delivered_at = at
        self._relaying = True

    def is_superseded_by(self, ch0_item: TranscriptItem) -> bool:
        """A ch_0 item at or after the first-token instant supersedes the line."""
        if self._first_line_token_delivered_at is None:
            return False
        return ch0_item.start_wall >= self._first_line_token_delivered_at

    def emit(
        self,
        candidate_lines: Sequence[CandidateLine],
        candidates: Sequence[FieldCandidate],
        open_field_list: Sequence[str],
    ) -> TurnEmission:
        """Arbitrate and emit exactly one line (or none) plus the candidate set,
        atomically."""
        self._retained_candidates = tuple(candidates)
        if not candidate_lines:
            return TurnEmission(None, tuple(candidates))
        ranked = rank_candidate_lines(candidate_lines, open_field_list)
        winner = ranked[0]
        line = SuggestedLine(
            turn_id=self._turn_id,
            form=winner.form,  # type: ignore[arg-type]
            text=winner.text,
            addressed_field_id=winner.addressed_field_id,
            citing_item_ids=(),
            composition_attempts=winner.composition_attempts,
        )
        # discarded candidates are never surfaced (they simply are not emitted)
        return TurnEmission(line, tuple(candidates))

    def abort_line(
        self,
        reason: AbortReason,
        *,
        stop_requested_at: datetime,
        stop_completed_at: datetime,
    ) -> StopRecord:
        """Stop relay, clear the partial, retain candidates + confirmation state,
        record. The stop is unconditional: this method always completes it."""
        self._relaying = False
        self._stopped = True
        self._ui_clear()  # UI clears the partial within 250 ms (Req 9.7)
        elapsed_ms = (stop_completed_at - stop_requested_at).total_seconds() * 1000.0
        is_breach = reason is AbortReason.CH0_SUPERSEDE and elapsed_ms > STOP_BOUND_MS
        record = StopRecord(
            turn_id=self._turn_id,
            reason=reason,
            stop_requested_at=stop_requested_at,
            stop_completed_at=stop_completed_at,
            elapsed_ms=elapsed_ms,
            is_breach=is_breach,
        )
        if is_breach:
            # Req 9.9 stop-latency breach to the Async_Lane
            self._async(
                {"kind": "stop_latency_breach", "turn_id": self._turn_id,
                 "elapsed_ms": elapsed_ms}
            )
        # candidates + confirmation state are retained across the abort (Req 9.8):
        # they live in self._retained_candidates untouched.
        return record

    @property
    def retained_candidates(self) -> tuple[FieldCandidate, ...]:
        return self._retained_candidates

    @property
    def stopped(self) -> bool:
        return self._stopped
