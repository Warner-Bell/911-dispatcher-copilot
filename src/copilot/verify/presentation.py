"""Unwritable presentation model (Req 5.5, 5.8).

The unwritable presentation payload is a DERIVED property of the candidate,
computed from classification plus the read-back gate, not a separate UI mode. A
vetoed or ambiguous candidate, or a writable candidate with an outstanding
read-back, renders as unwritable carrying: the classification, the covering
per-item confidence values, the cited source text, and every listed reading (for
ambiguous). No reading is marked selected, preferred, or default — the readings
tuple is already host-sorted with no preference channel.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import Classification, FieldCandidate


@dataclass(frozen=True)
class UnwritablePresentation:
    field_id: str
    classification: Classification
    covering_confidences: tuple[float | None, ...]
    source_text: str
    readings: tuple[str, ...]
    read_back_pending: bool


def presentation_for(candidate: FieldCandidate) -> UnwritablePresentation | None:
    """Return the unwritable presentation payload, or None if the candidate is
    writable (nothing to present as unwritable)."""
    if candidate.writable:
        return None
    return UnwritablePresentation(
        field_id=candidate.field_id,
        classification=candidate.classification,
        covering_confidences=candidate.covering_confidences,
        source_text=candidate.source_text,
        readings=candidate.readings,
        read_back_pending=(
            candidate.read_back_required and candidate.read_back_outcome is None
        ),
    )
