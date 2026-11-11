"""Transcribe streaming session lifecycle.

Host-side session policy, independent of the live SDK (wired in section 12). A
session opens with channel identification enabled and channel count 2, bounded
at 2 seconds from call answer, applying the configured stabilization level. The
stabilization level is drawn from configuration ONLY for an allowlisted value
(Low/Medium/High) and applied verbatim (Req 1.3); every other value falls to
Medium with the supplied value recorded as rejected (Req 1.4) — that fallback is
already handled in config.load_config, so this module consumes the resolved
Config value.

Open failure or mid-call termination reports to the Dispatcher_UI and records
the affected audio interval as untranscribed; the Copilot continues in
field-tracking-only mode (Req 1.11).

Requirements: 1.1, 1.3, 1.4, 1.11
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

OPEN_BUDGET_S = 2.0


@dataclass(frozen=True)
class SessionHandle:
    call_id: str
    channels: int
    stabilization_level: str
    session_epoch: datetime
    channel_identification: bool


@dataclass
class UntranscribedInterval:
    start_wall: datetime
    end_wall: datetime | None  # None == open-ended (session never opened / ended)
    reason: str


@dataclass
class SessionSummary:
    call_id: str
    opened: bool
    untranscribed: list[UntranscribedInterval] = field(default_factory=list)


class SessionError(Exception):
    """Raised on open-timeout or mid-call termination; carries the interval."""

    def __init__(self, message: str, interval: UntranscribedInterval) -> None:
        super().__init__(message)
        self.interval = interval


def open_session(
    *,
    call_id: str,
    channels: int,
    stabilization_level: str,
    call_answer_wall: datetime,
    open_completed_wall: datetime,
    session_epoch: datetime,
) -> SessionHandle:
    """Validate the open against the 2s budget and channel policy.

    channels==2 enables channel identification; channels==1 signals the mono
    diarization fallback path (handled by ingest.diarization). open_completed_wall
    is the instant the underlying stream reported open; if it exceeds the budget
    from call_answer_wall, this raises SessionError (Req 1.11).
    """
    elapsed = (open_completed_wall - call_answer_wall).total_seconds()
    if elapsed > OPEN_BUDGET_S:
        raise SessionError(
            f"session open exceeded {OPEN_BUDGET_S}s ({elapsed:.3f}s)",
            UntranscribedInterval(call_answer_wall, None, "open-timeout"),
        )
    return SessionHandle(
        call_id=call_id,
        channels=channels,
        stabilization_level=stabilization_level,
        session_epoch=session_epoch,
        channel_identification=(channels == 2),
    )


def on_mid_call_termination(
    handle: SessionHandle, termination_wall: datetime
) -> UntranscribedInterval:
    """Record the interval from termination onward as untranscribed (Req 1.11)."""
    return UntranscribedInterval(termination_wall, None, "mid-call-termination")
