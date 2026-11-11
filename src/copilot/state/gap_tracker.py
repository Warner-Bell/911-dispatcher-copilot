"""Gap_Tracker reducer, deflection-window timer, and state transition table.

reconcile() accepts state proposals and candidates, validates each proposal, and
commits through the enum-typed reducer. Proposals naming an unknown field, an
unknown state, or citing an item id the store has never seen are rejected and
recorded to the Async_Lane; the field keeps the state it held (Req 3.2 survives
an inconsistent response).

Transition table (Req 3.3, 3.4, 3.7):
  - writable ch_1 candidate           -> asked-and-answered  (regardless of prior
                                          ask or channel overlap)
  - vetoed/ambiguous candidate        -> asked-and-deflected where a ch_0 utterance
                                          asked, never-asked where none did; never
                                          closes the field
  - ch_0 ask, no writable candidate
    within 10s deflection window      -> asked-and-deflected

Emitting a Suggested_Line is not asking (Req 9.6): a field addressed by a line
with no ch_0 ask keeps its prior state and stays open. ch_0 asks update state
identically whether the text reproduces the line word-for-word or paraphrases it
(Req 9.1) — this reducer keys on "did a ch_0 item ask for the field", supplied by
the caller, not on the line text.

Requirements: 3.3, 3.4, 3.7, 3.9, 3.10, 9.1, 9.2, 9.6
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from ..models import Classification, FieldStateValue
from .store import CallStateStore, Transition


@dataclass(frozen=True)
class StateProposal:
    """Model-side proposal: the field an utterance asks for or answers, with the
    supporting item ids and the channel that supports the transition."""

    field_id: str
    classification: Classification | None  # candidate class, or None for a bare ask
    source_channel: str | None  # "ch_0" | "ch_1" | None
    asked_on_ch0: bool  # did a ch_0 utterance ask for this field
    citing_item_ids: tuple[str, ...]


@dataclass(frozen=True)
class RejectedProposal:
    field_id: str
    reason: str


@dataclass
class CommitResult:
    transitions: list[Transition]
    rejected: list[RejectedProposal]


def _target_state(p: StateProposal) -> FieldStateValue | None:
    """Pure transition function. Returns the target state, or None if the
    proposal implies no state change (e.g. a suggestion-only reference)."""
    if p.classification == "writable" and p.source_channel == "ch_1":
        return "asked-and-answered"
    if p.classification in ("vetoed", "ambiguous"):
        return "asked-and-deflected" if p.asked_on_ch0 else "never-asked"
    if p.classification is None and p.asked_on_ch0:
        # bare ch_0 ask with no candidate yet; deflection resolved by the timer,
        # not here. No immediate state change.
        return None
    return None


class GapTracker:
    def __init__(self, store: CallStateStore) -> None:
        self._store = store
        # deflection timers: field_id -> (armed_at_wall, window_s)
        self._deflection: dict[str, tuple[datetime, float]] = {}

    def reconcile(
        self,
        proposals: list[StateProposal],
        known_item_ids: frozenset[str],
        now: datetime,
    ) -> CommitResult:
        transitions: list[Transition] = []
        rejected: list[RejectedProposal] = []
        valid_fields = set(self._store.field_ids())

        for p in proposals:
            if p.field_id not in valid_fields:
                rejected.append(RejectedProposal(p.field_id, "unknown-field"))
                continue
            # citation must reference items the store has seen
            if p.citing_item_ids and not set(p.citing_item_ids).issubset(known_item_ids):
                rejected.append(RejectedProposal(p.field_id, "unknown-citation"))
                continue
            target = _target_state(p)
            if target is None:
                continue
            transitions.append(Transition(p.field_id, target, p.citing_item_ids))

        # apply atomically
        if transitions:
            self._store.commit(transitions, now)
            # a field that became answered disarms its deflection timer
            for t in transitions:
                if t.state == "asked-and-answered":
                    self._deflection.pop(t.field_id, None)
        return CommitResult(transitions=transitions, rejected=rejected)

    # --- deflection window timer (fires on a clock, not a Turn) ---

    def arm_deflection(self, field_id: str, window_s: float, now: datetime) -> None:
        """Arm at the end of a ch_0 utterance that asked for a field (Req 3.4)."""
        self._deflection[field_id] = (now, window_s)

    def disarm_deflection(self, field_id: str) -> None:
        self._deflection.pop(field_id, None)

    def on_clock_tick(self, now: datetime) -> list[Transition]:
        """Fire deflection timeouts whose window has elapsed with no writable
        answer (the answer would have disarmed the timer). A timer for a field
        that re-derivation has dropped from the store is discarded, not fired."""
        fired: list[Transition] = []
        valid = set(self._store.field_ids())
        for field_id, (armed_at, window_s) in list(self._deflection.items()):
            if field_id not in valid:
                del self._deflection[field_id]  # stale timer for a dropped field
                continue
            if (now - armed_at).total_seconds() >= window_s:
                fired.append(Transition(field_id, "asked-and-deflected", ()))
                del self._deflection[field_id]
        if fired:
            self._store.commit(fired, now)
        return fired
