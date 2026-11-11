"""Open_Field_List derivation and ordering.

Derived on read from the store, never stored, so it cannot drift (Req 3.6, 3.11).

Membership: a field is open iff its Field_State is asked-and-deflected or
never-asked, OR the field holds a confirmed value whose CAD write was classified
failed with no CAD success since. The write-outcome source is an injected port
so this is buildable and testable before the CAD_Writer exists (wired in 9.7).

Ordering: configured dispatch priority; every unranked field after every ranked
field; equal-priority ties broken by position in the Required_Field_Set;
invariant under permutation of input field order.

Requirements: 3.6, 3.8, 3.11, 6.11
"""

from __future__ import annotations

from typing import Callable, Mapping, Protocol

from ..models import FieldState, RequiredFieldSet

# port: field_id -> True if that field has a failed CAD write with no success since
FailedWritePort = Callable[[str], bool]


def _no_failed_writes(field_id: str) -> bool:
    return False


def open_field_list(
    required: RequiredFieldSet,
    states: Mapping[str, FieldState],
    dispatch_priority: Mapping[str, int],
    failed_write: FailedWritePort = _no_failed_writes,
) -> list[str]:
    """Return the ordered open field id list."""
    # position in the Required_Field_Set (tie-breaker)
    position = {d.field_id: i for i, d in enumerate(required.descriptors)}

    members = []
    for d in required.descriptors:
        fid = d.field_id
        st = states[fid].state
        is_open = st in ("asked-and-deflected", "never-asked") or failed_write(fid)
        if is_open:
            members.append(fid)

    # ranked fields first (by priority asc), unranked after, ties by position
    def sort_key(fid: str):
        pri = dispatch_priority.get(fid)
        ranked = pri is not None
        # ranked -> (0, pri, position); unranked -> (1, 0, position)
        return (0 if ranked else 1, pri if ranked else 0, position[fid])

    return sorted(members, key=sort_key)
