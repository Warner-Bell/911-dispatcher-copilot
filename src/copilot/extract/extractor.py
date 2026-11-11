"""Extractor candidate assembly and unmapped-context retention.

Exactly one Field_Candidate per supplied field per Turn, carrying the value from
the most recent Transcript_Item covering that field (Req 4.1). Attaches the
source channel label, source text character-for-character as Ingest emitted it,
and the INDIVIDUAL per-item confidence of every covering item in order, never an
aggregate (Req 4.2).

A caller-stated value mapping to no field is retained as unmapped context
available to the model on every subsequent Turn and omitted from the candidate
set (Req 4.3, 4.4). A value with no citable Transcript_Item is omitted (Req 4.5).

The Extractor produces "raw" candidate inputs; the Verifier classification and
read-back gate are applied by the assembly step in build_candidate below so a
FieldCandidate is never constructed without a classification (Req 5.1).

Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 5.1, 5.3
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..models import Channel, FieldCandidate, TranscriptItem
from ..verify.read_back import read_back_required
from ..verify.verifier import classify


@dataclass(frozen=True)
class FieldMapping:
    """A model-proposed mapping of a caller utterance to a field, with the
    covering transcript items. field_id is None for unmapped context."""

    field_id: str | None
    source_channel: Channel
    source_text: str
    covering_items: tuple[TranscriptItem, ...]


@dataclass
class ExtractionResult:
    candidates: list[FieldCandidate] = field(default_factory=list)
    unmapped_context: list[str] = field(default_factory=list)


def build_candidate(
    *,
    candidate_id: str,
    field_id: str,
    turn_id: str,
    source_channel: Channel,
    source_text: str,
    covering_items: tuple[TranscriptItem, ...],
    veto_threshold: float | None,
    field_alphanumeric_bearing: bool,
) -> FieldCandidate:
    """Assemble a fully-classified FieldCandidate. Confidences are per item,
    in order, never aggregated."""
    citing_item_ids = tuple(it.item_id for it in covering_items)
    covering_confidences: tuple[float | None, ...] = tuple(
        it.confidence for it in covering_items  # per item, in order; None == uncovered
    )

    result = classify(source_text, covering_confidences, veto_threshold)
    rb = read_back_required(
        field_alphanumeric_bearing=field_alphanumeric_bearing,
        value=result.value,
        source_text=source_text,
    )
    return FieldCandidate(
        candidate_id=candidate_id,
        field_id=field_id,
        turn_id=turn_id,
        source_channel=source_channel,
        source_text=source_text,
        citing_item_ids=citing_item_ids,
        covering_confidences=covering_confidences,
        classification=result.classification,
        value=result.value,
        readings=result.readings,
        veto_reason=result.veto_reason,
        read_back_required=rb,
        read_back_outcome=None,
    )


def extract(
    turn_id: str,
    mappings: list[FieldMapping],
    veto_threshold: float | None,
    alphanumeric_fields: frozenset[str],
) -> ExtractionResult:
    """Build the Turn's candidate set plus unmapped context.

    Deduplicate to one candidate per field, keeping the mapping whose covering
    items have the latest end timestamp (the most recent Transcript_Item covering
    that field, Req 4.1).
    """
    res = ExtractionResult()

    # unmapped context first (field_id is None), and drop mappings with no items
    latest_by_field: dict[str, FieldMapping] = {}
    for m in mappings:
        if not m.covering_items:  # no citable item -> omit (Req 4.5)
            continue
        if m.field_id is None:
            res.unmapped_context.append(m.source_text)  # Req 4.3/4.4
            continue
        prev = latest_by_field.get(m.field_id)
        if prev is None or _latest_end(m) > _latest_end(prev):
            latest_by_field[m.field_id] = m

    for i, (fid, m) in enumerate(latest_by_field.items()):
        res.candidates.append(
            build_candidate(
                candidate_id=f"{turn_id}-c{i}",
                field_id=fid,
                turn_id=turn_id,
                source_channel=m.source_channel,
                source_text=m.source_text,
                covering_items=m.covering_items,
                veto_threshold=veto_threshold,
                field_alphanumeric_bearing=(fid in alphanumeric_fields),
            )
        )
    return res


def _latest_end(m: FieldMapping) -> float:
    return max(it.end_s for it in m.covering_items)
