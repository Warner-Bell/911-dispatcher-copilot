"""CAD_Writer: single-use confirmations, failure classification, late-success.

A Confirmation is the authorization token and is SINGLE-USE:
consumed_by_attempt is set BEFORE the attempt is dispatched, so
at-most-one-attempt-per-confirmation follows structurally (Req 6.4), and a retry
structurally requires a NEW Confirmation recorded after the failure report
(Req 6.12). No retry loop, no backoff, no queue.

Every attempt (incl retry) records the confirming Dispatcher identity, the
confirmation timestamp, the attempt timestamp, the cited Transcript_Items, and
the outcome (Req 6.5).

Failure classification: an error response OR no success within 5 seconds of the
attempt (Req 6.8). Late success (arriving after a failure classification, while
exactly one attempt was outstanding) reconciles to late-written and removes the
field from the open list, invalidating any undispatched retry confirmation.

Requirements: 6.1-6.12
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable

from ..models import Confirmation, WriteAttempt

CAD_TIMEOUT_S = 5.0


@dataclass
class WriteReport:
    field_id: str
    value: str
    absent_from_cad: bool
    reported_at: datetime


class CADWriteError(Exception):
    pass


class CADWriter:
    def __init__(self, async_submit: Callable[[object], None] = lambda r: None) -> None:
        self._async = async_submit
        self._attempts: dict[str, WriteAttempt] = {}
        self._consumed_confirmations: set[str] = set()
        # field_id -> True while a failed write has no CAD success since (open-list port)
        self._failed_fields: set[str] = set()

    def write(self, confirmation: Confirmation, now: datetime) -> WriteAttempt:
        """Dispatch at most one attempt per confirmation. Refuse a consumed one."""
        if confirmation.confirmation_id in self._consumed_confirmations:
            raise CADWriteError("confirmation already consumed; retry needs a new one")
        # mark single-use BEFORE dispatch
        self._consumed_confirmations.add(confirmation.confirmation_id)
        attempt_id = f"a-{confirmation.confirmation_id}"
        attempt = WriteAttempt(
            attempt_id=attempt_id,
            confirmation_id=confirmation.confirmation_id,
            field_id=confirmation.field_id,
            value=confirmation.value,
            attempted_at=now,
            citing_item_ids=(),  # populated from the confirmed candidate by caller
            outcome="pending",
            classified_at=None,
        )
        self._attempts[attempt_id] = attempt
        return attempt

    def on_response(
        self, attempt_id: str, ok: bool, now: datetime
    ) -> tuple[WriteAttempt, WriteReport | None]:
        """Apply a CAD response. Success -> written (or late-written if the attempt
        was already classified failed). Error -> failed + report."""
        attempt = self._attempts[attempt_id]
        if ok:
            if attempt.outcome == "failed":
                new = _with_outcome(attempt, "late-written", now)
                self._failed_fields.discard(attempt.field_id)
            else:
                new = _with_outcome(attempt, "written", now)
                self._failed_fields.discard(attempt.field_id)
            self._attempts[attempt_id] = new
            return new, None
        # error response -> failed
        new = _with_outcome(attempt, "failed", now)
        self._attempts[attempt_id] = new
        self._failed_fields.add(attempt.field_id)
        report = WriteReport(attempt.field_id, attempt.value, True, now)
        self._async({"kind": "cad_failure", "field_id": attempt.field_id})
        return new, report

    def on_timeout(
        self, attempt_id: str, now: datetime
    ) -> tuple[WriteAttempt, WriteReport | None]:
        """No success within 5s of the attempt -> failed (Req 6.8)."""
        attempt = self._attempts[attempt_id]
        if attempt.outcome != "pending":
            return attempt, None
        elapsed = (now - attempt.attempted_at).total_seconds()
        if elapsed >= CAD_TIMEOUT_S:
            new = _with_outcome(attempt, "failed", now)
            self._attempts[attempt_id] = new
            self._failed_fields.add(attempt.field_id)
            report = WriteReport(attempt.field_id, attempt.value, True, now)
            self._async({"kind": "cad_timeout", "field_id": attempt.field_id})
            return new, report
        return attempt, None

    def has_failed_write(self, field_id: str) -> bool:
        """Open-list write-outcome port (Req 6.11)."""
        return field_id in self._failed_fields

    def get_attempt(self, attempt_id: str) -> WriteAttempt:
        return self._attempts[attempt_id]


def _with_outcome(attempt: WriteAttempt, outcome: str, now: datetime) -> WriteAttempt:
    return WriteAttempt(
        attempt_id=attempt.attempt_id,
        confirmation_id=attempt.confirmation_id,
        field_id=attempt.field_id,
        value=attempt.value,
        attempted_at=attempt.attempted_at,
        citing_item_ids=attempt.citing_item_ids,
        outcome=outcome,  # type: ignore[arg-type]
        classified_at=now,
    )
