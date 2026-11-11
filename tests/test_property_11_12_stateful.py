"""Stateful state property tests.

Property 11: Every field holds exactly one Field_State at all times
             (Reqs 3.1, 3.2, 3.5, 3.10) — NOT optional.
Property 12: Open_Field_List membership follows exactly from state and write
             outcome (Reqs 3.6, 3.11, 6.11).
"""

from datetime import timedelta

from hypothesis import settings
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule
from hypothesis import strategies as st

from copilot.state.gap_tracker import GapTracker, StateProposal
from copilot.state.open_fields import open_field_list
from copilot.state.store import CallStateStore
from tests.helpers import EPOCH, make_field_set

_VALID_STATES = {"asked-and-answered", "asked-and-deflected", "never-asked"}


# Feature: 911-dispatcher-copilot, Property 11: Every field holds exactly one Field_State at all times
class CallStateMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.rfs = make_field_set(
            "medical",
            [("f0", 1, False), ("f1", 2, False), ("f2", None, True)],
        )
        self.store = CallStateStore(self.rfs, EPOCH)
        self.gt = GapTracker(self.store)
        self.known = {"i1", "i2", "i3"}
        self.t = 0
        # track failed-write fields for the open-list port
        self.failed_writes: set[str] = set()

    def _now(self):
        self.t += 1
        return EPOCH + timedelta(seconds=self.t)

    @rule(
        field=st.sampled_from(["f0", "f1", "f2"]),
        cls=st.sampled_from(["writable", "vetoed", "ambiguous"]),
        chan=st.sampled_from(["ch_0", "ch_1"]),
        asked=st.booleans(),
    )
    def propose(self, field, cls, chan, asked):
        self.gt.reconcile(
            [StateProposal(field, cls, chan, asked, ("i1",))], frozenset(self.known), self._now()
        )
        if cls == "writable" and chan == "ch_1":
            self.failed_writes.discard(field)

    @rule(field=st.sampled_from(["f0", "f1"]), window=st.floats(0.1, 2.0))
    def arm_and_fire_deflection(self, field, window):
        self.gt.arm_deflection(field, window, self._now())
        self.t += 5  # advance well past the window
        self.gt.on_clock_tick(EPOCH + timedelta(seconds=self.t))

    @rule()
    def rederive_same(self):
        # incident change to a set that keeps f0, drops f1/f2, adds f3
        new_rfs = make_field_set("fire", [("f0", 1, False), ("f3", 2, False)])
        self.rfs = new_rfs
        self.store.rederive(new_rfs, self._now())
        self.failed_writes &= set(self.store.field_ids())

    @rule(field=st.sampled_from(["f0", "f1", "f2"]))
    def mark_failed_write(self, field):
        if field in self.store.field_ids():
            self.failed_writes.add(field)

    @invariant()
    def exactly_one_state_per_field(self):
        snap = self.store.snapshot()
        # key set equals the active field set exactly
        assert set(snap.keys()) == set(self.store.field_ids())
        for fid, fs in snap.items():
            assert fs.state in _VALID_STATES
            assert fs.state is not None

    # Feature: 911-dispatcher-copilot, Property 12: Open_Field_List membership follows exactly from state and write outcome
    @invariant()
    def open_list_membership_biconditional(self):
        snap = self.store.snapshot()
        dp = {"f0": 1, "f1": 2}
        port = lambda fid: fid in self.failed_writes
        ol = set(open_field_list(self.rfs, snap, dp, port))
        for fid in self.store.field_ids():
            st_val = snap[fid].state
            expected = st_val in ("asked-and-deflected", "never-asked") or (
                fid in self.failed_writes
            )
            assert (fid in ol) == expected, (fid, st_val, fid in self.failed_writes)


TestCallStateMachine = CallStateMachine.TestCase
TestCallStateMachine.settings = settings(max_examples=100, stateful_step_count=20)
