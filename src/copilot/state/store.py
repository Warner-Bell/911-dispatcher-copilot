"""Call_State_Store: a host-owned total map from field_id to exactly one FieldState.

Construction establishes the exactly-one invariant (Req 3.2): every field in the
Required_Field_Set is initialized to never-asked. commit() is the only mutator;
there is no set(), no delete(), and no path that accepts a raw string state. A
model proposal cannot add a key, remove a key, or set two values, because it
never touches the store directly — it flows through the enum-typed reducer.

Requirements: 3.1, 3.2, 3.5, 3.10
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Mapping, get_args

from ..models import FieldState, FieldStateValue, RequiredFieldSet

_VALID_STATES = frozenset(get_args(FieldStateValue))


@dataclass(frozen=True)
class Transition:
    """One field's state change, citing the Transcript_Items that support it."""

    field_id: str
    state: FieldStateValue
    citing_item_ids: tuple[str, ...]


class CallStateStore:
    """Total map: every field in the Required_Field_Set holds exactly one FieldState."""

    def __init__(self, required: RequiredFieldSet, now: datetime) -> None:
        self._field_ids: tuple[str, ...] = tuple(d.field_id for d in required.descriptors)
        self._states: dict[str, FieldState] = {
            fid: FieldState(fid, "never-asked", (), now) for fid in self._field_ids
        }

    def field_ids(self) -> tuple[str, ...]:
        return self._field_ids

    def get(self, field_id: str) -> FieldState:
        return self._states[field_id]  # KeyError on unknown field, by design

    def snapshot(self) -> Mapping[str, FieldState]:
        return dict(self._states)

    def commit(self, transitions: list[Transition], now: datetime) -> None:
        """Atomic, enum-typed. Rejects unknown field/state up front so a partial
        commit is impossible: validate all, then apply all."""
        for t in transitions:
            if t.field_id not in self._states:
                raise KeyError(f"unknown field: {t.field_id}")
            if t.state not in _VALID_STATES:
                raise ValueError(f"invalid state: {t.state}")
        for t in transitions:
            self._states[t.field_id] = FieldState(
                t.field_id, t.state, t.citing_item_ids, now
            )

    def rederive(self, new_required: RequiredFieldSet, now: datetime) -> None:
        """Incident-type change (Req 3.12): retain surviving fields' exact state,
        initialize newly added fields to never-asked, drop absent fields."""
        new_ids = tuple(d.field_id for d in new_required.descriptors)
        new_states: dict[str, FieldState] = {}
        for fid in new_ids:
            if fid in self._states:
                new_states[fid] = self._states[fid]  # retained exactly
            else:
                new_states[fid] = FieldState(fid, "never-asked", (), now)
        self._field_ids = new_ids
        self._states = new_states
