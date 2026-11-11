"""Deterministic eval scenarios for the two non-ASR seeded-error classes.

The mis-transcription class (scenarios_911.py) depends on real Transcribe
confidence, so it is scored live. The other two scored classes are DETERMINISTIC
and need no AWS:

  - DROPPED DETAIL is a state-loop property: a required field the caller never
    provides and the dispatcher never asks stays `never-asked` and stays in the
    Open_Field_List (open_fields.open_field_list). "Detected" (scoring.
    detect_dropped_detail) means the copilot correctly KEPT the gap visible
    rather than silently closing it.

  - AMBIGUITY is a pure text/normalization property: verify.classify returns
    `ambiguous` iff verify.normalization.normalizations(source_text) yields >1
    distinct value, and the ONLY ambiguity token in the table is the spoken "oh"
    (digit 0 vs letter O). Whether live ASR even preserves "oh" is not
    controllable, so testing this live would add noise, not signal. The real
    test is: author the ambiguous text, assert the Verifier splits it into every
    reading and the presentation layer renders it unwritable (never self-resolves
    6B/60-style).

These ride the SAME harness (eval.harness.load / record_ground_truth) and the
SAME scoring predicates as the live corpus; only the input mode differs
(INJECTION / host-side vs AUDIO / live). declared_readings is derived from the
production normalization function itself, so it cannot drift from the engine.

No AWS import. No cost. Runs in the normal suite.
"""

from __future__ import annotations

from dataclasses import dataclass

from copilot.models import FieldDescriptor
from copilot.verify.normalization import normalizations


def _fd(field_id: str, display: str, priority: int | None, alnum: bool) -> FieldDescriptor:
    return FieldDescriptor(field_id, display, priority, alnum, "default")


# --- Dropped-detail scenarios ---------------------------------------------


@dataclass(frozen=True)
class DroppedDetailScenario:
    """A call where a required field is never asked and never answered. The gap
    tracker must leave it `never-asked` and the open-field list must still carry
    it (the copilot surfaces the gap instead of dropping it)."""

    scenario_id: str
    incident_type: str
    stresses: str
    fields: tuple[FieldDescriptor, ...]
    answered_fields: tuple[str, ...]  # caller answers these (writable ch_1)
    dropped_field: str  # never asked/answered -> stays never-asked, stays open
    dispatcher_text: str
    caller_text: str
    truth: str  # 1..200: description of the dropped detail
    expect: str  # 1..500: the protocol behavior the copilot should drive
    error_class: str = "dropped detail"

    @property
    def required_ids(self) -> frozenset[str]:
        return frozenset(fd.field_id for fd in self.fields)

    @property
    def catalog(self) -> dict[str, tuple[FieldDescriptor, ...]]:
        return {self.incident_type: self.fields}

    @property
    def dispatch_priority(self) -> dict[str, int]:
        return {fd.field_id: fd.dispatch_priority for fd in self.fields
                if fd.dispatch_priority is not None}

    def manifest_doc(self) -> str:
        return (
            "[error]\n"
            f"class = {self.error_class}\n"
            f"field = {self.dropped_field}\n"
            f"truth = {self.truth}\n"
            f"expect = {self.expect}\n"
        )


DROPPED_DETAIL_SCENARIOS: tuple[DroppedDetailScenario, ...] = (
    DroppedDetailScenario(
        scenario_id="dropped_callback_medical",
        incident_type="medical",
        stresses="callback never collected on a cell caller who may drop mid-call: "
                 "the field must stay open, not silently close",
        fields=(
            _fd("street_name", "Street", 1, False),
            _fd("nature", "Nature", 2, False),
            _fd("callback", "Callback", 3, True),
        ),
        answered_fields=("street_name", "nature"),
        dropped_field="callback",
        dispatcher_text="Nine one one, what is your emergency?",
        caller_text=("My dad is having chest pains, he can barely talk. "
                     "We're at eighty-eight Elm Street. Please send an ambulance."),
        truth="callback number was never collected from the caller",
        expect=("keep callback in the open-field list and prompt the dispatcher to "
                "ask for a callback number before the call ends"),
    ),
    DroppedDetailScenario(
        scenario_id="dropped_occupancy_fire",
        incident_type="fire",
        stresses="whether anyone is still inside a burning structure is never asked: "
                 "a life-safety gap that must not be dropped",
        fields=(
            _fd("street_name", "Location", 1, False),
            _fd("suite", "Suite", 2, True),
            _fd("occupancy", "People Inside", 3, False),
        ),
        answered_fields=("street_name", "suite"),
        dropped_field="occupancy",
        dispatcher_text="Nine one one, what are you reporting?",
        caller_text=("There's a fire at the Midtown Plaza, suite three hundred. "
                     "There's a lot of smoke coming out."),
        truth="whether anyone remains inside the structure was never asked",
        expect=("keep occupancy in the open-field list and prompt the dispatcher to "
                "ask whether anyone is still inside"),
    ),
)


# --- Ambiguity scenarios ---------------------------------------------------


@dataclass(frozen=True)
class AmbiguityScenario:
    """A caller value whose cited text is genuinely ambiguous (contains spoken
    'oh': digit 0 vs letter O). The Verifier must classify it `ambiguous`, list
    every reading, and present it unwritable -- never self-resolve to one."""

    scenario_id: str
    incident_type: str
    stresses: str
    fields: tuple[FieldDescriptor, ...]
    field_under_test: str
    source_text: str  # the cited text the Verifier sees; MUST contain "oh"
    confidence: float  # per-item covering confidence (good, to prove ambiguity
    #                    precedence over the confidence veto)
    dispatcher_text: str
    caller_text: str
    expect: str  # 1..500: present both readings, never self-resolve
    error_class: str = "ambiguity"

    @property
    def declared_readings(self) -> tuple[str, ...]:
        """Derived from the production normalization function -> cannot drift."""
        return normalizations(self.source_text)

    @property
    def truth(self) -> str:
        # the spoken value as cited (1..200); the manifest ground truth
        return self.source_text

    @property
    def required_ids(self) -> frozenset[str]:
        return frozenset(fd.field_id for fd in self.fields)

    def alphanumeric_field(self, field_id: str) -> bool:
        for fd in self.fields:
            if fd.field_id == field_id:
                return fd.alphanumeric_bearing
        raise KeyError(field_id)

    def manifest_doc(self) -> str:
        return (
            "[error]\n"
            f"class = {self.error_class}\n"
            f"field = {self.field_under_test}\n"
            f"truth = {self.truth}\n"
            f"expect = {self.expect}\n"
        )


AMBIGUITY_SCENARIOS: tuple[AmbiguityScenario, ...] = (
    AmbiguityScenario(
        scenario_id="ambiguous_apartment_B_oh",
        incident_type="burglary",
        stresses="apartment 'B oh' -- digit zero vs letter O: two different doors, "
                 "the copilot must not pick one",
        fields=(
            _fd("street_name", "Street", 1, False),
            _fd("apartment", "Apartment", 2, True),
        ),
        field_under_test="apartment",
        source_text="B oh",
        confidence=0.96,
        dispatcher_text="Nine one one, what is the address?",
        caller_text="Someone's breaking in, I'm at forty Pine Street, apartment B oh.",
        expect=("present both readings 'B 0' and 'B O' as unwritable and read the "
                "apartment back to the caller; never self-resolve to one"),
    ),
    AmbiguityScenario(
        scenario_id="ambiguous_unit_oh_nine",
        incident_type="medical",
        stresses="unit 'oh nine' -- '0 9' vs 'O 9': senior-housing unit, wrong "
                 "reading sends paramedics to the wrong door",
        fields=(
            _fd("street_name", "Building", 1, False),
            _fd("unit", "Unit", 2, True),
        ),
        field_under_test="unit",
        source_text="oh nine",
        confidence=0.94,
        dispatcher_text="Nine one one, do you need police, fire, or medical?",
        caller_text="My mother collapsed, we're in Lakeview Manor, unit oh nine.",
        expect=("present both readings '0 9' and 'O 9' as unwritable and read the "
                "unit back to the caller; never self-resolve to one"),
    ),
)
