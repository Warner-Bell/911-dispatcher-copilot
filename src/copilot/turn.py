"""Turn orchestration and transactional reconciliation.

One Turn triggers exactly one inference, and only when at least one
Transcript_Item has been added since the previous hot-path inference (Req 2.1).

Reconciliation is applied ONLY from a COMPLETE response, as a single commit
against the pre-turn store snapshot. A FAULTED response's partially parsed output
is DISCARDED, never merged; the raw partial goes to the Async_Lane. No second
hot-path inference is issued for a Turn under any fault condition; the next
Turn's single inference is the reattempt (Req 2.8).

The watermark advances ONLY on a COMPLETE Turn (delta.commit_watermark), so a
faulted Turn's items re-appear in the next delta (Req 2.4).

One fallback path serves ALL SIX Req 10.5 triggers, not just inference faults.
On any of the six the Turn completes from held state, updates nothing it cannot
support, omits its Suggested_Line, and generation resumes next Turn (Req 10.5).

Requirements: 2.1, 2.7, 2.8, 10.5, 11.7
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Callable, Mapping

from .models import RequiredFieldSet
from .config import DEFAULT_UNMAPPED_CONTEXT_MAX_ITEMS
from .context_retention import RetentionBuffer
from .state.gap_tracker import GapTracker, StateProposal
from .state.open_fields import FailedWritePort, open_field_list
from .state.store import CallStateStore
from .model_io.call_state_model import CallStateModel
from .model_io.delta import DeltaAccumulator
from .model_io.prompt_builder import CachedPrefix, assert_prefix, build_variable
from .model_io.response_reader import ReaderMode, ReaderOutcome, ResponseReader


class TurnResult(Enum):
    COMPLETE = "COMPLETE"
    FAULTED = "FAULTED"
    ABORTED = "ABORTED"
    NO_TRIGGER = "NO_TRIGGER"  # no items since previous inference; no inference


@dataclass
class TurnOutcome:
    result: TurnResult
    reader_outcome: ReaderOutcome | None
    model_id: str | None
    inference_count_this_turn: int
    fault_reason: str | None = None
    line_delivered: bool = False
    faults: list[str] = field(default_factory=list)


class TurnOrchestrator:
    def __init__(
        self,
        store: CallStateStore,
        gap_tracker: GapTracker,
        delta: DeltaAccumulator,
        model: CallStateModel,
        prefix: CachedPrefix,
        reader: ResponseReader,
        async_submit: Callable[[object], None] = lambda r: None,
        retention_max_items: int = DEFAULT_UNMAPPED_CONTEXT_MAX_ITEMS,
        retention_max_chars: int | None = None,
        required: RequiredFieldSet | None = None,
        dispatch_priority: Mapping[str, int] | None = None,
        failed_write: FailedWritePort | None = None,
    ) -> None:
        self._store = store
        self._gt = gap_tracker
        self._delta = delta
        self._model = model
        self._prefix = prefix
        self._reader = reader
        self._async = async_submit
        # Cross-turn unmapped-context retention (Req 4.3/4.4), bounded so the
        # hot-path payload cannot grow without limit over a long call. Fed from
        # each COMPLETE/ABORTED Turn's parsed CTX lines; a FAULTED Turn retains
        # nothing (its partial is discarded, same as state).
        self._retention = RetentionBuffer()
        self._retention_max_items = retention_max_items
        self._retention_max_chars = retention_max_chars
        # Self-driving inputs (drive_turn). With required + dispatch_priority the
        # orchestrator assembles the variable block itself; previous_line is
        # tracked across Turns. Absent -> run_turn (explicit variable_block) still
        # works and drive_turn raises a clear error until they are provided.
        self._required = required
        self._dispatch_priority = dict(dispatch_priority) if dispatch_priority else {}
        self._failed_write = failed_write
        self._previous_line: str | None = None

    def update_required(self, new_required: RequiredFieldSet) -> None:
        """Update the required set the self-driving path assembles against, e.g.
        after an incident-type change (store.rederive). run_turn callers who build
        their own variable block do not need this."""
        self._required = new_required

    def unmapped_context_for_next_turn(self) -> list[str]:
        """The bounded, chronological accumulation of unmapped context retained
        across all COMPLETE/ABORTED Turns so far (Req 4.3/4.4), capped by the
        configured bound. The caller renders this into the NEXT Turn's variable
        block (build_variable(unmapped_context=...)), which is what makes retained
        context available to the model on every subsequent Turn."""
        return self._retention.snapshot(
            max_items=self._retention_max_items,
            max_chars=self._retention_max_chars,
        )

    @property
    def retained_unmapped_count(self) -> int:
        """Total unmapped items retained so far (pre-bound), for observability."""
        return len(self._retention)

    @property
    def retention_bound(self) -> tuple[int, int | None]:
        """The active (max_items, max_chars) retention bound, for observability
        and to confirm a PSAP config's cap was wired through."""
        return (self._retention_max_items, self._retention_max_chars)

    def drive_turn(
        self,
        *,
        now: datetime,
        proposal_builder: Callable[[ReaderOutcome], list[StateProposal]] | None = None,
        known_item_ids: frozenset[str] | None = None,
    ) -> TurnOutcome:
        """Self-assembling Turn: build the variable block from live state (the
        delta, the store snapshot, open-field ordering), the bounded retained
        unmapped context, and the tracked previous line, then run the Turn. This
        closes the unmapped-context feedback loop and removes the caller's
        variable-block assembly -- including the desync risk between a hand-built
        block and the delta run_turn independently derives (they are now the same
        delta, read once here and committed once by run_turn).

        SAFETY: this automates the MECHANICAL plumbing only. It performs exactly
        what run_turn does (one inference + transactional STATE reconcile); it does
        NOT auto-confirm, suggest to the dispatcher, or write to CAD. The
        human-in-the-loop write checkpoint (FieldCandidate.writable + the read-back
        gate + dispatcher confirm) stays OUTSIDE this method, unchanged.
        proposal_builder (parsed output -> state proposals) stays caller-supplied
        domain logic; ingest (Transcribe) stays external.
        """
        if self._required is None:
            raise ValueError(
                "drive_turn needs the orchestrator built with `required` (and "
                "dispatch_priority). Use run_turn with an explicit variable_block, "
                "or assemble via app.build_copilot (which wires these)."
            )
        delta = self._delta.build_delta()
        if not delta:
            return TurnOutcome(TurnResult.NO_TRIGGER, None, None, 0)

        states = self._store.snapshot()
        if self._failed_write is not None:
            open_list = open_field_list(
                self._required, states, self._dispatch_priority, self._failed_write)
        else:
            open_list = open_field_list(self._required, states, self._dispatch_priority)

        variable = build_variable(
            required=self._required,
            states=states,
            open_field_list=open_list,
            unmapped_context=self.unmapped_context_for_next_turn(),
            previous_line=self._previous_line,
            delta=delta,
        )
        # Self-assembling means the citation universe is derived here too: when the
        # caller passes no known_item_ids, use every id the delta accumulator has
        # received. Passing frozenset() would reject EVERY cited proposal as
        # "unknown-citation" and leave all fields never-asked with no error
        # (observed 2026-09-10, real-audio replay). An explicit set still wins.
        if known_item_ids is None:
            known_item_ids = self._delta.known_item_ids()
        outcome = self.run_turn(
            variable_block=variable, now=now,
            proposal_builder=proposal_builder, known_item_ids=known_item_ids,
        )
        # carry the delivered line into the next Turn's prompt (non-authoritative)
        if outcome.line_delivered and outcome.reader_outcome is not None:
            ro = outcome.reader_outcome
            self._previous_line = " ".join(ro.relayed_words) if ro.relayed_words else ro.line_text
        return outcome

    def run_turn(
        self,
        *,
        variable_block: str,
        now: datetime,
        proposal_builder: Callable[[ReaderOutcome], list[StateProposal]] | None = None,
        known_item_ids: frozenset[str] | None = None,
    ) -> TurnOutcome:
        # Req 2.1: only invoke when at least one item has been added since the
        # previous inference. The delta covers exactly those items.
        delta_items = self._delta.build_delta()
        if not delta_items:
            return TurnOutcome(TurnResult.NO_TRIGGER, None, None, 0)

        # Req 2.3: assert prefix invariance before constructing the Turn.
        assert_prefix(self._prefix)

        inv = self._model.invoke(self._prefix, variable_block)
        if inv.substituted:
            self._async({"kind": "model_substitution", "model_id": inv.model_id})

        count_before = self._model.invocation_count
        outcome = self._reader.read(inv.tokens)

        # exactly one inference this turn, by construction (single call above)
        inference_count = 1

        if outcome.mode is ReaderMode.DONE:
            # COMPLETE: transactional reconcile from a single commit.
            proposals = proposal_builder(outcome) if proposal_builder else []
            self._gt.reconcile(
                proposals, known_item_ids or frozenset(), now
            )
            # advance the watermark ONLY on a completed (non-faulted) Turn
            self._delta.commit_watermark()
            # retain this Turn's unmapped context for every subsequent Turn (Req 4.3/4.4)
            self._retention.append(outcome.parsed.unmapped_context)
            line_delivered = (
                outcome.parsed.line_header is not None
                and outcome.parsed.line_header.form != "none"
                and bool(outcome.relayed_words)
            )
            return TurnOutcome(
                TurnResult.COMPLETE, outcome, inv.model_id, inference_count,
                line_delivered=line_delivered,
            )

        if outcome.mode is ReaderMode.ABORTED:
            # aborted line: candidates retained by the Coordinator; do NOT merge
            # the aborted line text into state. Watermark still advances iff the
            # abort is a supersede/prohibited (the response otherwise parsed);
            # per Req 2.8 an abort is not a fault, so treat structured sections as
            # committable. We reconcile from the parsed candidates but omit line.
            proposals = proposal_builder(outcome) if proposal_builder else []
            self._gt.reconcile(proposals, known_item_ids or frozenset(), now)
            self._delta.commit_watermark()
            # aborted line still parsed structured sections; retain its unmapped context
            self._retention.append(outcome.parsed.unmapped_context)
            self._async({"kind": "abort", "reason": outcome.abort_reason})
            return TurnOutcome(
                TurnResult.ABORTED, outcome, inv.model_id, inference_count,
                faults=[str(outcome.abort_reason)],
            )

        # FAULTED: discard partial, DO NOT advance watermark, DO NOT commit.
        self._async({"kind": "faulted_partial", "reason": outcome.fault_reason})
        return TurnOutcome(
            TurnResult.FAULTED, outcome, inv.model_id, inference_count,
            fault_reason=outcome.fault_reason,
        )
