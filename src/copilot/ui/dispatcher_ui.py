"""Dispatcher_UI: display and confirmation. Holds no authority over state.

Zero or exactly one Suggested_Line displayed at any instant, and ZERO held
awaiting display (Req 8.5). There is no queue, which is what makes the
zero-awaiting clause structurally true. A newer Turn's line replaces the
displayed one within 200 ms of that new line's first token (Req 8.6); with no
newer line the current one persists (Req 8.7).

Confirmation is scoped to exactly one candidate; there is no confirm-all
(Req 6.1, 6.2). Manual entry creates a ManualEntry, not a Field_Candidate: it
carries the Dispatcher as author, cites no transcript, skips the Verifier, and is
written on confirmation through the same single-use Confirmation path (Req 10.4).

After a budget overrun, the Open_Field_List AND every Field_State are displayed
TOGETHER as one payload (Req 10.3 requires both), a no-suggestion indicator is
shown (Req 10.8), and any held partial line is marked incomplete (Req 10.9).

Requirements: 5.5, 5.11, 6.1, 6.2, 8.5, 8.6, 8.7, 9.7, 10.3, 10.4, 10.8, 10.9
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Mapping, Sequence

from ..models import (
    Confirmation,
    FieldCandidate,
    FieldState,
    ManualEntry,
    ReadBackOutcome,
)
from ..verify.presentation import UnwritablePresentation, presentation_for


class ConfirmationRefused(Exception):
    """confirm() refused to mint an authorization token because the candidate is
    not writable: an unknown/never-presented candidate (fail-closed), a
    vetoed/ambiguous candidate, or an alphanumeric-bearing candidate whose
    Read_Back_Prompt has no recorded outcome. This is the un-bypassable read-back
    gate at the CAD authorization boundary (Req 5.6, 5.11)."""


@dataclass
class OpenFieldsDisplay:
    """The Req 10.3 payload: open list AND every field state, together."""

    open_field_list: tuple[str, ...]
    field_states: Mapping[str, str]
    no_suggestion_indicator: bool = False
    partial_line_incomplete: bool = False


class DispatcherUI:
    def __init__(self) -> None:
        self._displayed_line: str | None = None
        self._current_words: list[str] = []
        self._partial_incomplete = False
        self.presented_candidates: dict[str, FieldCandidate] = {}
        self.read_back_outcomes: dict[str, ReadBackOutcome] = {}
        self.confirmations: list[Confirmation] = []
        self.manual_entries: list[ManualEntry] = []
        self.open_fields_display: OpenFieldsDisplay | None = None

    # --- line display ---

    def relay_word(self, word: str) -> None:
        self._current_words.append(word)
        self._displayed_line = " ".join(self._current_words)
        self._partial_incomplete = True

    def line_complete(self) -> None:
        self._partial_incomplete = False

    def clear_line(self) -> None:
        self._current_words = []
        self._displayed_line = None
        self._partial_incomplete = False

    def replace_line(self, first_word: str) -> None:
        """A newer Turn's line replaces the displayed one (Req 8.6). No queue."""
        self._current_words = [first_word]
        self._displayed_line = first_word
        self._partial_incomplete = True

    @property
    def displayed_line(self) -> str | None:
        return self._displayed_line

    @property
    def lines_awaiting_display(self) -> int:
        return 0  # structural: there is no queue

    # --- candidate presentation + confirmation ---

    def present_candidate(self, c: FieldCandidate) -> UnwritablePresentation | None:
        self.presented_candidates[c.candidate_id] = c
        return presentation_for(c)  # None if writable

    def confirm(
        self, candidate_id: str, dispatcher_id: str, value: str, field_id: str,
        now: datetime, confirmation_id: str,
    ) -> Confirmation:
        """Mint a single-use CAD authorization token for exactly one candidate
        (Req 6.2). No confirm-all exists.

        This is the un-bypassable read-back gate at the authorization boundary
        (Req 5.6, 5.11). A Confirmation is the sole authorization token the
        CAD_Writer will act on, so refusing to mint one for a non-writable
        candidate closes the write path structurally. The gate is fail-closed:

          - an unknown / never-presented candidate is refused (a Confirmation can
            only authorize a candidate the UI has actually seen classified);
          - a vetoed or ambiguous candidate is refused;
          - an alphanumeric-bearing candidate whose Read_Back_Prompt has no
            recorded outcome is refused, at ANY confidence including 1.0 and for
            a candidate the Verifier classified writable.

        Writability is read from the candidate's derived ``writable`` property,
        never a stored flag, so it cannot be spoofed.
        """
        cand = self.presented_candidates.get(candidate_id)
        if cand is None:
            raise ConfirmationRefused(
                f"no presented candidate {candidate_id!r}; cannot authorize a write "
                "for a candidate the UI never classified (fail-closed)"
            )
        if not cand.writable:
            pending = cand.read_back_required and cand.read_back_outcome is None
            reason = (
                "read-back outstanding" if pending
                else f"classification={cand.classification!r}"
            )
            raise ConfirmationRefused(
                f"candidate {candidate_id!r} is not writable ({reason}); "
                "no CAD authorization token will be minted"
            )
        conf = Confirmation(
            confirmation_id=confirmation_id,
            candidate_id=candidate_id,
            manual_entry_id=None,
            field_id=field_id,
            value=value,
            dispatcher_id=dispatcher_id,
            confirmed_at=now,
        )
        self.confirmations.append(conf)
        return conf

    def record_read_back(self, candidate_id: str, outcome: ReadBackOutcome) -> None:
        """Record the Dispatcher-observed Read_Back_Prompt outcome and fold it into
        the stored candidate so the derived ``writable`` property recomputes. A
        caller-confirmed outcome clears the read-back hold; a caller-corrected
        outcome is recorded too (the corrected value is a fresh candidate in a
        later Turn — this only lifts the pending hold on THIS candidate)."""
        self.read_back_outcomes[candidate_id] = outcome
        cand = self.presented_candidates.get(candidate_id)
        if cand is not None:
            self.presented_candidates[candidate_id] = replace(
                cand, read_back_outcome=outcome
            )

    def manual_entry(
        self, field_id: str, value: str, dispatcher_id: str, now: datetime, entry_id: str
    ) -> ManualEntry:
        entry = ManualEntry(
            entry_id=entry_id, field_id=field_id, value=value,
            author_dispatcher_id=dispatcher_id, entered_at=now,
        )
        self.manual_entries.append(entry)
        return entry

    # --- open fields / degradation display ---

    def render_open_fields(
        self, open_list: Sequence[str], states: Mapping[str, FieldState]
    ) -> None:
        self.open_fields_display = OpenFieldsDisplay(
            open_field_list=tuple(open_list),
            field_states={fid: fs.state for fid, fs in states.items()},
        )

    def render_budget_overrun(
        self, open_list: Sequence[str], states: Mapping[str, FieldState]
    ) -> None:
        """Req 10.3 + 10.8 + 10.9: open list AND field states together, plus the
        no-suggestion indicator, plus mark any held partial incomplete."""
        self.open_fields_display = OpenFieldsDisplay(
            open_field_list=tuple(open_list),
            field_states={fid: fs.state for fid, fs in states.items()},
            no_suggestion_indicator=True,
            partial_line_incomplete=self._partial_incomplete,
        )
