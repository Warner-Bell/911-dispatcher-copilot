"""Unit and edge-case tests for session configuration and failure (task 2.11).

Criterion 1.3: each allowlisted stabilization level applied to the session.
Criterion 1.11: session open timeout and mid-call termination produce the UI
                report plus the untranscribed-interval record.
"""

from datetime import datetime, timedelta, timezone

import pytest

from copilot.ingest.session import (
    SessionError,
    on_mid_call_termination,
    open_session,
)

EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize("level", ["Low", "Medium", "High"])
def test_allowlisted_stabilization_applied_verbatim(level):
    # criterion 1.3
    handle = open_session(
        call_id="c1",
        channels=2,
        stabilization_level=level,
        call_answer_wall=EPOCH,
        open_completed_wall=EPOCH + timedelta(seconds=1),
        session_epoch=EPOCH,
    )
    assert handle.stabilization_level == level
    assert handle.channel_identification is True
    assert handle.channels == 2


def test_open_timeout_records_untranscribed_interval():
    # criterion 1.11 — open exceeds the 2s budget
    with pytest.raises(SessionError) as exc:
        open_session(
            call_id="c1",
            channels=2,
            stabilization_level="Medium",
            call_answer_wall=EPOCH,
            open_completed_wall=EPOCH + timedelta(seconds=2.5),
            session_epoch=EPOCH,
        )
    interval = exc.value.interval
    assert interval.reason == "open-timeout"
    assert interval.start_wall == EPOCH
    assert interval.end_wall is None  # open-ended


def test_mid_call_termination_records_interval():
    # criterion 1.11 — session terminates mid-call
    handle = open_session(
        call_id="c1",
        channels=2,
        stabilization_level="Medium",
        call_answer_wall=EPOCH,
        open_completed_wall=EPOCH + timedelta(seconds=0.5),
        session_epoch=EPOCH,
    )
    term = EPOCH + timedelta(seconds=42)
    interval = on_mid_call_termination(handle, term)
    assert interval.reason == "mid-call-termination"
    assert interval.start_wall == term


def test_mono_channel_disables_channel_identification():
    # channels==1 signals the mono diarization path
    handle = open_session(
        call_id="c1",
        channels=1,
        stabilization_level="Medium",
        call_answer_wall=EPOCH,
        open_completed_wall=EPOCH + timedelta(seconds=1),
        session_epoch=EPOCH,
    )
    assert handle.channel_identification is False
