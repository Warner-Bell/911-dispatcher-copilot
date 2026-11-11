"""Corpus scorecard: aggregate per-seeded-error detections into per-class and
overall detection rates WITH coverage (Req 12.12/12.13 discipline preserved).

Per-scenario scoring (scoring.make_rate) answers "did this one seeded error get
detected?". A regression scorecard rolls those up across the whole corpus into a
per-class rate (mis-transcription / dropped detail / ambiguity) and an overall
rate, each carrying its denominator and scored-scenario count. A class with no
scored errors is reported as NOT-COMPUTED (value None), never 0.0/1.0 -- the same
zero-denominator rule the per-scenario path enforces.

Feed it results from any mode: the deterministic classes (host-side) and the
live mis-transcription runs both produce SeededErrorResult rows.
"""

from __future__ import annotations

from dataclasses import dataclass

from .scoring import CLASS_VALUES, RateReport, make_rate


@dataclass(frozen=True)
class SeededErrorResult:
    """One seeded error's outcome, from any scoring mode."""

    scenario_id: str
    error_class: str  # one of scoring.CLASS_VALUES
    detected: bool


@dataclass(frozen=True)
class Scorecard:
    per_class: dict[str, RateReport]  # keyed by every CLASS_VALUES member
    overall: RateReport
    total_scenarios: int

    def summary(self) -> dict:
        """JSON-friendly view; not-computed classes render value None."""
        return {
            "overall": {
                "rate": self.overall.value, "numerator": self.overall.numerator,
                "denominator": self.overall.denominator,
                "scored_scenarios": self.overall.scored_calls,
            },
            "per_class": {
                cls: {
                    "rate": r.value, "numerator": r.numerator,
                    "denominator": r.denominator, "computed": r.computed,
                }
                for cls, r in self.per_class.items()
            },
            "total_scenarios": self.total_scenarios,
        }


def build_scorecard(results: list[SeededErrorResult]) -> Scorecard:
    """Aggregate results into per-class and overall RateReports.

    Every CLASS_VALUES member appears in per_class; a class with no rows is
    not-computed (denominator 0 -> value None), never fabricated as 0 or 1.
    """
    for r in results:
        if r.error_class not in CLASS_VALUES:
            raise ValueError(f"unknown error_class {r.error_class!r} (valid: {CLASS_VALUES})")

    all_scenarios = {r.scenario_id for r in results}
    per_class: dict[str, RateReport] = {}
    for cls in CLASS_VALUES:
        rows = [r for r in results if r.error_class == cls]
        numerator = sum(1 for r in rows if r.detected)
        scenarios = {r.scenario_id for r in rows}
        per_class[cls] = make_rate(
            numerator=numerator, denominator=len(rows),
            scored_calls=len(scenarios), scored_seeded_errors=len(rows),
        )

    overall = make_rate(
        numerator=sum(1 for r in results if r.detected),
        denominator=len(results),
        scored_calls=len(all_scenarios),
        scored_seeded_errors=len(results),
    )
    return Scorecard(per_class=per_class, overall=overall,
                     total_scenarios=len(all_scenarios))
