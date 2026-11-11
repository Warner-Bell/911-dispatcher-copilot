"""Shared data models for the 911 Dispatcher Copilot.

Every type in the design's Data Models section: frozen dataclasses and Literal
aliases. Two structural invariants are enforced by construction here rather than
by downstream checks:

- FieldCandidate.value and FieldCandidate.readings are mutually exclusive:
  value is None iff classification == "ambiguous". This is the type-level
  expression of the no-value-slot grammar rule (Req 5.4).
- FieldCandidate.writable is a derived property, never a stored flag, so a
  read-back gate cannot be bypassed by setting a field (Req 5.6, 5.11).

Requirements: 1.2, 1.12, 4.2, 5.4, 5.6, 5.11
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

# --- Literal aliases -------------------------------------------------------

Channel = Literal["ch_0", "ch_1"]
FieldStateValue = Literal["asked-and-answered", "asked-and-deflected", "never-asked"]
Classification = Literal["writable", "vetoed", "ambiguous"]
LineForm = Literal["question", "restatement", "none"]
ErrorClass = Literal["mis-transcription", "dropped detail", "ambiguity"]
ReadBackOutcome = Literal["caller-confirmed", "caller-corrected"]
Attribution = Literal["channel-id", "diarization-derived"]
WriteOutcome = Literal["pending", "written", "failed", "late-written"]


# --- Ingest ----------------------------------------------------------------


@dataclass(frozen=True)
class TranscriptItem:
    """One unit of transcribed speech. channel/confidence are None when the
    upstream payload did not supply them — never substituted (Req 1.12)."""

    item_id: str
    text: str
    channel: Channel | None  # None == unavailable, never substituted (Req 1.12)
    confidence: float | None  # None == unavailable; else 0.0..1.0 inclusive
    start_s: float  # seconds from session start
    end_s: float
    start_wall: datetime  # session_epoch + start_s
    end_wall: datetime
    stabilized_partial: bool  # True == Stabilized_Partial, False == finalized
    attribution: Attribution
    diarization_caveat: str | None = None  # populated only when diarization-derived


# --- Field descriptors and required set ------------------------------------


@dataclass(frozen=True)
class FieldDescriptor:
    field_id: str
    display_name: str
    dispatch_priority: int | None  # None sorts after every ranked field (Req 3.8)
    alphanumeric_bearing: bool  # drives the read-back gate by FIELD, not value shape
    normalization_profile: str


@dataclass(frozen=True)
class RequiredFieldSet:
    incident_type: str
    descriptors: tuple[FieldDescriptor, ...]  # ordered; position breaks priority ties


# --- Call state ------------------------------------------------------------


@dataclass(frozen=True)
class FieldState:
    field_id: str
    state: FieldStateValue  # exactly one, never None
    citing_item_ids: tuple[str, ...]  # Req 9.2; empty only for never-asked at init
    set_at: datetime


@dataclass(frozen=True)
class FieldCandidate:
    candidate_id: str
    field_id: str
    turn_id: str
    source_channel: Channel
    source_text: str  # verbatim as Ingest emitted it (Req 4.2)
    citing_item_ids: tuple[str, ...]
    covering_confidences: tuple[float | None, ...]  # per item in order, never aggregate (Req 4.2); None == uncovered
    classification: Classification
    value: str | None  # None iff classification == "ambiguous"
    readings: tuple[str, ...] = ()  # non-empty iff ambiguous; host-sorted, no preference
    veto_reason: str | None = None
    read_back_required: bool = False
    read_back_outcome: ReadBackOutcome | None = None

    def __post_init__(self) -> None:
        # value/readings mutual exclusion is the type-level no-value-slot rule.
        # Biconditional (design Data Models): value is None iff ambiguous.
        if self.classification == "ambiguous":
            if self.value is not None:
                raise ValueError("ambiguous candidate must not carry a value")
            if len(self.readings) < 2:
                raise ValueError("ambiguous candidate must list >= 2 readings")
        else:
            if self.value is None:
                raise ValueError("non-ambiguous candidate must carry a value")
            if self.readings:
                raise ValueError("non-ambiguous candidate must not carry readings")

    @property
    def writable(self) -> bool:
        """Derived, never stored. A read-back gate cannot be bypassed by a flag."""
        return self.classification == "writable" and not (
            self.read_back_required and self.read_back_outcome is None
        )


@dataclass(frozen=True)
class ManualEntry:
    """A Dispatcher-typed value. Cites no transcript, carries no confidence, and
    skips the Verifier (Req 10.4)."""

    entry_id: str
    field_id: str
    value: str
    author_dispatcher_id: str
    entered_at: datetime


@dataclass(frozen=True)
class SuggestedLine:
    turn_id: str
    form: LineForm
    text: str  # <=25 words (Req 7.1)
    addressed_field_id: str | None  # None iff form == "none"
    citing_item_ids: tuple[str, ...]  # ch_1 items supporting a restatement (Req 7.3)
    composition_attempts: int  # 1..3 (Req 7.2)


@dataclass(frozen=True)
class Confirmation:
    """Single-use authorization token. consumed_by_attempt is set before dispatch,
    so one attempt per confirmation follows structurally (Req 6.4, 6.12)."""

    confirmation_id: str
    candidate_id: str | None  # None iff manual_entry_id is set
    manual_entry_id: str | None
    field_id: str
    value: str
    dispatcher_id: str
    confirmed_at: datetime
    consumed_by_attempt: str | None = None  # set before dispatch; single-use


@dataclass(frozen=True)
class WriteAttempt:
    attempt_id: str
    confirmation_id: str
    field_id: str
    value: str
    attempted_at: datetime
    citing_item_ids: tuple[str, ...]
    outcome: WriteOutcome
    classified_at: datetime | None = None


@dataclass(frozen=True)
class TurnTiming:
    turn_id: str
    trigger_end_wall: datetime  # measurement origin (glossary)
    first_line_token_at: datetime | None
    final_line_token_at: datetime | None
    met_2s_bound: bool
    budget_breach: bool  # requires no ch_0 supersede (glossary)
    superseded: bool
    hot_path_inference_count: int  # must be 1 (Req 2.10)
    model_id: str


@dataclass(frozen=True)
class TurnRecord:
    """The Async_Lane unit (Req 11.2)."""

    turn_id: str
    captured_at: datetime
    transcript_items: tuple[TranscriptItem, ...]
    candidates: tuple[FieldCandidate, ...]
    suggested_line: SuggestedLine | None
    confirmations: tuple[Confirmation, ...]
    timing: TurnTiming
    faults: tuple[str, ...]
    retain_until: datetime  # capture time + configured retention


# --- Eval / manifest -------------------------------------------------------


@dataclass(frozen=True)
class SeededError:
    error_class: ErrorClass
    affected_field_id: str  # must name a field in the Required_Field_Set
    ground_truth_value: str  # 1..200 chars, character-for-character
    expected_response: str  # 1..500 chars, character-for-character


@dataclass(frozen=True)
class Manifest:
    seeded_errors: tuple[SeededError, ...]  # 1..100, order-significant


@dataclass(frozen=True)
class Violation:
    line: int
    char: int
    rule: str


@dataclass(frozen=True)
class ParseError:
    violations: tuple[Violation, ...]  # ascending document position
