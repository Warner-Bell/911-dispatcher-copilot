"""Absent-attribute policy (Req 1.12).

A payload missing a channel label, a confidence value, or both yields the
attribute marked unavailable and left unpopulated. No default, no zero, no
inferred value. Downstream, an uncovered confidence forces a veto (Req 5.10), so
the absence propagates into a fail-closed outcome rather than a guess.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResolvedAttributes:
    channel: str | None  # None == unavailable
    confidence: float | None  # None == unavailable
    channel_available: bool
    confidence_available: bool


def resolve_attributes(
    raw_channel: str | None, raw_confidence: float | None
) -> ResolvedAttributes:
    """Pass through present values; mark absent ones unavailable without
    substitution. A channel label must be one of ch_0/ch_1 to count as present."""
    channel_ok = raw_channel in ("ch_0", "ch_1")
    conf_ok = isinstance(raw_confidence, (int, float)) and not isinstance(
        raw_confidence, bool
    )
    return ResolvedAttributes(
        channel=raw_channel if channel_ok else None,
        confidence=float(raw_confidence) if conf_ok else None,
        channel_available=channel_ok,
        confidence_available=conf_ok,
    )
