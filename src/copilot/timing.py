"""TurnTiming records and budget-breach classification (Req 10.6, 10.7, 10.10).

Exactly one timing record per Turn (complete, faulted, aborted, superseded),
carrying elapsed ms from the triggering utterance's end timestamp to first line
token and to final token, computed in the single wall-clock domain. Elapsed
values are non-negative; the met-2s flag is consistent with them.

A Turn is a budget breach IFF the Coordinator emitted a Suggested_Line, no ch_0
item superseded it, and no complete line was delivered within 2 seconds. Every
breach stays in the reported timing population.

Requirements: 10.6, 10.7, 10.10
"""

from __future__ import annotations

from datetime import datetime

from .models import TurnTiming

BUDGET_S = 2.0


def build_timing(
    *,
    turn_id: str,
    trigger_end_wall: datetime,
    first_line_token_at: datetime | None,
    final_line_token_at: datetime | None,
    line_emitted: bool,
    superseded: bool,
    hot_path_inference_count: int,
    model_id: str,
) -> TurnTiming:
    """Compute the timing record with a consistent met-2s flag and breach flag."""
    if final_line_token_at is not None:
        elapsed_final_s = (final_line_token_at - trigger_end_wall).total_seconds()
        met_2s = elapsed_final_s <= BUDGET_S
    else:
        met_2s = False  # no complete line delivered

    # budget breach: line emitted, not superseded, and complete line not within 2s
    budget_breach = line_emitted and not superseded and not met_2s

    return TurnTiming(
        turn_id=turn_id,
        trigger_end_wall=trigger_end_wall,
        first_line_token_at=first_line_token_at,
        final_line_token_at=final_line_token_at,
        met_2s_bound=met_2s,
        budget_breach=budget_breach,
        superseded=superseded,
        hot_path_inference_count=hot_path_inference_count,
        model_id=model_id,
    )


def elapsed_ms(origin: datetime, event: datetime | None) -> float | None:
    if event is None:
        return None
    return (event - origin).total_seconds() * 1000.0


def median_and_max(values: list[float]) -> tuple[float | None, float | None]:
    """Report median and max over a population. None for an empty population."""
    if not values:
        return None, None
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        median = s[mid]
    else:
        median = (s[mid - 1] + s[mid]) / 2.0
    return median, s[-1]
