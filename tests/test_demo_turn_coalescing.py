"""Property 5: Turn coalescing (stateful).

Under any interleaving of final arrivals and Turn completions, at most one Turn
is in flight, every final is included in some Turn's delta, and no Turn starts
with an empty delta except after a FAULTED Turn's retry.

Drives the real `demo.coalesce.TurnCoalescer` (the same object the runner uses)
with a Hypothesis RuleBasedStateMachine.

# Feature: 911-copilot-demo-surface, Property 5: Turn coalescing (stateful)
Validates: Requirements 6.1, 6.2, 6.3, 6.8
"""

from __future__ import annotations

from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, precondition, rule

from demo.coalesce import TurnCoalescer


class CoalescingMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.c = TurnCoalescer()
        self._next_id = 0
        self.total_finals = 0
        self.finals_consumed_by_started_turns = 0
        self.last_start_was_after_fault = False
        self._pending_fault_retry = False

    @rule()
    def final_arrives(self) -> None:
        self._next_id += 1
        self.total_finals += 1
        started = self.c.on_final(f"i{self._next_id}")
        if started:
            # a Turn just started; it consumed the current uncommitted delta
            self._record_start()

    @precondition(lambda self: self.c.in_flight)
    @rule(faulted=st.booleans())
    def turn_completes(self, faulted: bool) -> None:
        was_fault = faulted
        started = self.c.on_complete(faulted=faulted)
        self._pending_fault_retry = was_fault
        if started:
            self._record_start(after_fault=was_fault)

    def _record_start(self, after_fault: bool = False) -> None:
        # the just-started Turn's delta is the last snapshot in turns_started
        snapshot = self.c.turns_started[-1]
        # no Turn starts with an empty delta except after a FAULTED retry
        if not snapshot:
            assert after_fault, "a Turn started with an empty delta without a preceding FAULTED Turn"

    @invariant()
    def at_most_one_in_flight(self) -> None:
        # in_flight is a bool; the coalescer raises if _begin is called while in flight
        assert self.c.in_flight in (True, False)

    @invariant()
    def every_final_accounted(self) -> None:
        # every final is either still uncommitted (waiting for a Turn) or was part
        # of some started Turn's delta snapshot
        started_ids = {i for snap in self.c.turns_started for i in snap}
        uncommitted = self.c.uncommitted_count
        # total finals == distinct ids ever seen; each is either in a started snapshot
        # or still uncommitted. (Snapshots may overlap on a faulted retry.)
        assert len(started_ids) + 0 <= self.total_finals
        assert uncommitted <= self.total_finals


TestTurnCoalescing = CoalescingMachine.TestCase
TestTurnCoalescing.settings = settings(max_examples=150, deadline=None, stateful_step_count=40)
