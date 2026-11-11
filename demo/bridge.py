"""Bridge: project one Turn outcome into Field_Candidates and Events (Requirement 7).

`present(outcome, ctx)` is the deterministic post-Turn step. It builds a
FieldMapping per parsed CAND line, runs the engine's `extract` (the only way a
Field_Candidate is constructed, Requirement 7.2), calls `present_candidate` on
each before emitting its `candidate` Event (Requirement 7.4), computes the open
field list, builds one CandidateLine and runs it through the engine Coordinator,
then emits `turn`, `candidate*`, `state`, and `open_fields`. It performs no model
inference (Requirement 7.13).

Attribute names verified from source (2026-09-10):
  - TurnOutcome: result (TurnResult enum), reader_outcome, faults (list).
  - ReaderOutcome: line_text, parsed (ParsedResponse).
  - ParsedResponse: candidates (list[ParsedCandidate]), line_header (ParsedLineHeader|None).
  - ParsedCandidate: field_id, classification, value, readings, cites.
  - ParsedLineHeader: form, field_id, cites, attempts.

Requirements: 7.1-7.13, 6.7, 6.9
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from copilot.coordinator import CandidateLine, Coordinator
from copilot.extract.extractor import FieldMapping, extract
from copilot.state.open_fields import open_field_list
from copilot.turn import TurnOutcome, TurnResult


@dataclass
class BridgeContext:
    """The run context the Bridge projects a Turn outcome against."""

    cp: Any  # the assembled Copilot
    required: Any  # RequiredFieldSet
    alnum_fields: frozenset[str]
    veto_threshold: float | None
    dispatch_priority: dict[str, int]
    items_by_id: dict[str, Any]  # item_id -> TranscriptItem
    emit: Callable[[str, dict], Any]  # bus.publish


def _presentation_payload(pres) -> dict | None:
    if pres is None:
        return None
    return {
        "field_id": pres.field_id,
        "classification": pres.classification,
        "covering_confidences": list(pres.covering_confidences),
        "source_text": pres.source_text,
        "readings": list(pres.readings),
        "read_back_pending": pres.read_back_pending,
    }


def _cited_ch1_end_s(cites, items_by_id) -> float | None:
    ends = [items_by_id[i].end_s for i in cites if i in items_by_id]
    return max(ends) if ends else None


def present(
    outcome: TurnOutcome,
    ctx: BridgeContext,
    *,
    turn_id: str,
    latency_ms: float | None = None,
) -> None:
    """Project `outcome` into events. Emits turn, candidate*, state, open_fields."""
    faults: list[str] = list(outcome.faults or [])

    ro = outcome.reader_outcome
    parsed = ro.parsed if ro is not None else None

    # A FAULTED Turn commits nothing: emit the faulted turn event and the current
    # (unchanged) state/open_fields so the board still refreshes (Req 6.7).
    if outcome.result is TurnResult.FAULTED or parsed is None:
        ctx.emit("turn", {
            "turn_id": turn_id,
            "result": outcome.result.value,
            "latency_ms": latency_ms,
            "line_text": "",
            "line_form": "none",
            "addressed_field": None,
            "faults": faults + ([outcome.fault_reason] if outcome.fault_reason else []),
        })
        _emit_state_and_open(ctx)
        return

    # 1. FieldMapping per parsed CAND line; unknown cites dropped and named (Req 7.1, 7.3)
    mappings: list[FieldMapping] = []
    for c in parsed.candidates:
        covering = []
        for cid in c.cites:
            item = ctx.items_by_id.get(cid)
            if item is None:
                faults.append(f"unknown-cite:{cid}")
                continue
            covering.append(item)
        source_text = c.value if c.value is not None else "|".join(c.readings)
        mappings.append(FieldMapping(
            field_id=c.field_id,
            source_channel="ch_1",
            source_text=source_text,
            covering_items=tuple(covering),
        ))

    # 2. Field_Candidates only via extract (Req 7.2)
    result = extract(turn_id, mappings, ctx.veto_threshold, ctx.alnum_fields)

    # 3. present_candidate before emitting each candidate event (Req 7.4)
    candidate_events: list[dict] = []
    for cand in result.candidates:
        pres = ctx.cp.ui.present_candidate(cand)
        payload = {
            "candidate_id": cand.candidate_id,
            "turn_id": turn_id,
            "field": cand.field_id,
            "classification": cand.classification,
            "value": cand.value,
            "readings": list(cand.readings),
            "conf": list(cand.covering_confidences),
            "cites": list(cand.citing_item_ids),
            "read_back_required": cand.read_back_required,
            "writable": cand.writable,
            "presentation": _presentation_payload(pres),
        }
        candidate_events.append(payload)

    # 4. open field list computed before the CandidateLine (Req 7.7)
    states = ctx.cp.store.snapshot()
    open_list = open_field_list(
        ctx.required, states, ctx.dispatch_priority, ctx.cp.cad.has_failed_write,
    )

    # 5. one CandidateLine through the Coordinator (Req 7.8)
    header = parsed.line_header
    line_text = ro.line_text or ""
    line_form = header.form if header is not None else "none"
    addressed_field = header.field_id if header is not None else None
    attempts = header.attempts if header is not None else 1
    header_cites = header.cites if header is not None else ()

    lines = []
    if line_form != "none" and line_text:
        lines.append(CandidateLine(
            text=line_text,
            form=line_form,
            addressed_field_id=addressed_field,
            cited_ch1_end_s=_cited_ch1_end_s(header_cites, ctx.items_by_id),
            composition_attempts=attempts,
        ))
    Coordinator(turn_id, ctx.cp.async_lane.submit, ctx.cp.ui.clear_line).emit(
        lines, result.candidates, open_list,
    )

    # 6. emit turn, candidate*, state, open_fields
    emitted_text = line_text if line_form != "none" else ""  # Req 7.10
    ctx.emit("turn", {
        "turn_id": turn_id,
        "result": outcome.result.value,
        "latency_ms": latency_ms,
        "line_text": emitted_text,
        "line_form": line_form,
        "addressed_field": addressed_field,
        "faults": faults,
    })
    for payload in candidate_events:
        ctx.emit("candidate", payload)
    ctx.emit("state", {fid: fs.state for fid, fs in states.items()})
    ctx.emit("open_fields", list(open_list))


def _emit_state_and_open(ctx: BridgeContext) -> None:
    states = ctx.cp.store.snapshot()
    open_list = open_field_list(
        ctx.required, states, ctx.dispatch_priority, ctx.cp.cad.has_failed_write,
    )
    ctx.emit("state", {fid: fs.state for fid, fs in states.items()})
    ctx.emit("open_fields", list(open_list))
