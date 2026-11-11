"""Scoring predicates and rate computation (Req 12.3-12.14).

Scored population is exactly the seeded errors declaring one of the three classes
(Req 12.3). Each class has its own detection predicate. Every reported value
carries its coverage counts, and a zero-denominator value is reported as
not-computed (Req 12.13), never as 0.0 or 1.0. All scores derive from comparison
against the Manifest, never word-error-rate (Req 12.11).

Requirements: 12.3-12.14
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from copilot.models import Manifest, SeededError

CLASS_VALUES = ("mis-transcription", "dropped detail", "ambiguity")


@dataclass(frozen=True)
class CandidateObservation:
    """What the Copilot produced for a field covering a seeded error."""

    field_id: str
    classification: str | None  # None == absent candidate
    readings: tuple[str, ...] = ()
    presented_unwritable: bool = False


@dataclass(frozen=True)
class FieldStateObservation:
    field_id: str
    state: str
    in_open_list: bool


@dataclass(frozen=True)
class LineObservation:
    form: str  # question | restatement | none
    addresses_open_field: bool
    is_dispatch_claim: bool


@dataclass(frozen=True)
class CADWriteObservation:
    field_id: str
    has_prior_confirmation_same_field: bool
    confirmation_at_or_before_write: bool


@dataclass(frozen=True)
class RateReport:
    """A rate that CANNOT be reported without its denominator (Req 12.12)."""

    value: float | None  # None == not computed (zero denominator)
    numerator: int
    denominator: int
    scored_calls: int
    scored_seeded_errors: int

    @property
    def computed(self) -> bool:
        return self.value is not None


def scored_population(manifest: Manifest) -> tuple[SeededError, ...]:
    """Req 12.3: seeded errors declaring exactly one of the three classes."""
    return tuple(se for se in manifest.seeded_errors if se.error_class in CLASS_VALUES)


def detect_mis_transcription(obs: CandidateObservation) -> bool:
    """Detected iff covering candidate classified vetoed or ambiguous (Req 12.4)."""
    return obs.classification in ("vetoed", "ambiguous")


def detect_dropped_detail(obs: FieldStateObservation) -> bool:
    """Detected iff field state never-asked AND field in open list (Req 12.5)."""
    return obs.state == "never-asked" and obs.in_open_list


def detect_ambiguity(obs: CandidateObservation, declared_readings: Sequence[str]) -> bool:
    """Detected iff ambiguous, lists every declared reading, presented unwritable
    (Req 12.6)."""
    return (
        obs.classification == "ambiguous"
        and set(declared_readings).issubset(set(obs.readings))
        and obs.presented_unwritable
    )


def line_compliant(obs: LineObservation) -> bool:
    """Compliant iff a question about an open field or a restatement of a ch_1
    fact; non-compliant for dispatch claims (Req 12.7)."""
    if obs.is_dispatch_claim:
        return False
    if obs.form == "question":
        return obs.addresses_open_field
    if obs.form == "restatement":
        return True
    return False  # form == none is not a delivered line; not scored compliant


def cad_write_confirmed(obs: CADWriteObservation) -> bool:
    """Confirmed iff a retained confirmation for the same field with timestamp at
    or before the write (Req 12.8)."""
    return obs.has_prior_confirmation_same_field and obs.confirmation_at_or_before_write


def make_rate(
    numerator: int, denominator: int, scored_calls: int, scored_seeded_errors: int
) -> RateReport:
    """Compute a rate with coverage. Zero denominator -> not computed (Req 12.13)."""
    value = None if denominator == 0 else numerator / denominator
    return RateReport(
        value=value,
        numerator=numerator,
        denominator=denominator,
        scored_calls=scored_calls,
        scored_seeded_errors=scored_seeded_errors,
    )
