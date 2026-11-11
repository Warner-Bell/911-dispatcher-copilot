"""Property 45: Retention is enforced at the configured boundary.
Validates: Requirements 11.5
"""

from datetime import datetime, timedelta, timezone

from hypothesis import given, settings
from hypothesis import strategies as st

from copilot.async_lane import RetentionStore, compute_retain_until
from copilot.models import (
    SuggestedLine,
    TurnRecord,
    TurnTiming,
)

_EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _make_record(turn_id: str, captured_at: datetime, retention_days: int) -> TurnRecord:
    timing = TurnTiming(
        turn_id=turn_id,
        trigger_end_wall=captured_at,
        first_line_token_at=None,
        final_line_token_at=None,
        met_2s_bound=True,
        budget_breach=False,
        superseded=False,
        hot_path_inference_count=1,
        model_id="fake",
    )
    return TurnRecord(
        turn_id=turn_id,
        captured_at=captured_at,
        transcript_items=(),
        candidates=(),
        suggested_line=None,
        confirmations=(),
        timing=timing,
        faults=(),
        retain_until=compute_retain_until(captured_at, retention_days),
    )


# Feature: 911-dispatcher-copilot, Property 45: Retention is enforced at the configured boundary
@settings(max_examples=100)
@given(
    retention_days=st.integers(min_value=1, max_value=3650),
    age_days=st.floats(min_value=0.0, max_value=4000.0),
)
def test_retention_boundary(retention_days, age_days):
    store = RetentionStore()
    rec = _make_record("t1", _EPOCH, retention_days)
    store.put(rec)

    now = _EPOCH + timedelta(days=age_days)
    retrieved = store.get("t1", now)

    within = now < rec.retain_until
    if within:
        assert retrieved is not None and retrieved.turn_id == "t1"
    else:
        assert retrieved is None
