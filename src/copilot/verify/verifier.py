"""Verifier decision procedure — a total function over text + confidences.

The Verifier NEVER consults audio. Its input is the cited source transcript text
S, the per-item confidence values covering S, and the configured Veto_Threshold
(None == fail-closed). The five steps, in order:

  1. Enumerate N(S) from the declared transform table.
  2. Any part of S uncovered by a confidence value, OR threshold None/out-of-range
     -> vetoed (Req 5.10).
  3. |N(S)| > 1 -> ambiguous, in precedence over vetoed, emitting every reading
     (Req 5.4).
  4. |N(S)| == 1 and any covering confidence below threshold -> vetoed (Req 5.2).
  5. |N(S)| == 1 and every covering confidence >= threshold -> writable (Req 5.9).

Location candidates run this same procedure with no special casing (Req 5.7).

Requirements: 5.1, 5.2, 5.3, 5.4, 5.7, 5.8, 5.9, 5.10
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import Classification
from .normalization import normalizations


@dataclass(frozen=True)
class VerifierResult:
    classification: Classification
    value: str | None  # None iff ambiguous
    readings: tuple[str, ...]  # non-empty iff ambiguous, host-sorted
    veto_reason: str | None


def classify(
    source_text: str,
    covering_confidences: tuple[float | None, ...],
    veto_threshold: float | None,
) -> VerifierResult:
    """Total function. Always returns exactly one classification."""
    norms = normalizations(source_text)

    # Step 2: uncovered confidence, or invalid/absent threshold -> vetoed.
    # (Threshold validity is enforced at config load, but re-check here so the
    # Verifier is total over its declared inputs and fail-closed.)
    threshold_invalid = (
        veto_threshold is None or not (0.0 <= veto_threshold <= 1.0)
    )
    any_uncovered = any(c is None for c in covering_confidences) or len(
        covering_confidences
    ) == 0

    # Step 3: ambiguity takes precedence over vetoed.
    if len(norms) > 1:
        return VerifierResult("ambiguous", None, norms, None)

    # From here |N(S)| == 1, so a single canonical value exists. A vetoed
    # candidate still carries that value (the value that WOULD be written if the
    # audio supported it); vetoed means "known value, untrusted confidence",
    # which keeps the data-model biconditional (value is None iff ambiguous).
    single = norms[0]

    if any_uncovered:
        return VerifierResult("vetoed", single, (), "uncovered")
    if threshold_invalid:
        return VerifierResult("vetoed", single, (), "threshold_invalid")

    below = any(float(c) < veto_threshold for c in covering_confidences)  # type: ignore[arg-type]
    if below:
        return VerifierResult("vetoed", single, (), "low_conf")

    return VerifierResult("writable", single, (), None)
