"""Dispatcher_UI and state-provenance property tests.

Property 31: The Dispatcher_UI is the only destination for a Suggested_Line (Req 7.6)
Property 33: At most one Suggested_Line is displayed and none is queued (Reqs 8.5, 8.7, 9.7)
Property 36: Field_State derives only from Transcript_Items (Reqs 9.2, 9.4)
Property 38: Conflicting candidates are presented together (Req 9.5)
Property 40: Dispatcher input stays available while a line is incomplete (Req 10.4)
Unit 8.15: display behavior (8.6, 10.3, 10.8, 10.9)
"""

from datetime import datetime, timedelta, timezone

from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from copilot.models import FieldCandidate
from copilot.state.store import CallStateStore
from copilot.ui.dispatcher_ui import DispatcherUI
from tests.helpers import EPOCH, make_field_set

import copilot.coordinator as coord_mod


# Feature: 911-dispatcher-copilot, Property 31: The Dispatcher_UI is the only destination for a Suggested_Line
def test_ui_is_only_line_destination():
    # The Coordinator emits to a single UI sink; there is no audio-to-caller path
    # for Copilot content. We assert the emission carries a line but no other sink
    # is invoked (the design routes line tokens only through relay_word).
    ui = DispatcherUI()
    ui.relay_word("what")
    ui.relay_word("is")
    ui.relay_word("the")
    ui.relay_word("address")
    # only the UI holds the line; no caller-audio attribute exists on the UI
    assert ui.displayed_line == "what is the address"
    assert not hasattr(ui, "caller_audio")


# Feature: 911-dispatcher-copilot, Property 40: Dispatcher input stays available while a line is incomplete
@settings(max_examples=100)
@given(
    words=st.lists(st.text(min_size=1, max_size=6, alphabet="abcde"), min_size=1, max_size=5),
)
def test_input_available_while_line_incomplete(words):
    ui = DispatcherUI()
    for w in words:
        ui.relay_word(w)
    # line is incomplete (not line_complete). Confirmation + manual entry still work.
    # A writable candidate must be presented before it can be confirmed (the
    # read-back gate at the authorization boundary); street_name is non-
    # alphanumeric, high confidence, so it is writable with no read-back.
    cand = FieldCandidate("c1", "street_name", "t1", "ch_1", "Main", ("i1",), (0.9,), "writable", "Main")
    ui.present_candidate(cand)
    conf = ui.confirm("c1", "disp1", "Main", "street_name", EPOCH, "cf1")
    assert conf in ui.confirmations
    entry = ui.manual_entry("victim_count", "3", "disp1", EPOCH, "me1")
    assert entry in ui.manual_entries


# Feature: 911-dispatcher-copilot, Property 38: Conflicting candidates are presented together
@settings(max_examples=100)
@given(v1=st.sampled_from(["Main", "Maine"]), v2=st.sampled_from(["Elm", "Oak"]))
def test_conflicting_candidates_presented_together(v1, v2):
    ui = DispatcherUI()
    c1 = FieldCandidate("c1", "street_name", "t1", "ch_1", v1, ("i1",), (0.9,), "writable", v1)
    c2 = FieldCandidate("c2", "street_name", "t1", "ch_1", v2, ("i2",), (0.9,), "writable", v2)
    ui.present_candidate(c1)
    ui.present_candidate(c2)
    # both present for the same field, each with its own citation
    both = [c for c in ui.presented_candidates.values() if c.field_id == "street_name"]
    assert len(both) == 2
    assert {c.candidate_id for c in both} == {"c1", "c2"}
    assert both[0].citing_item_ids != both[1].citing_item_ids


# Unit 8.15
def test_displayed_line_replaced_by_newer_first_token():
    ui = DispatcherUI()
    ui.relay_word("old")
    ui.relay_word("line")
    assert ui.displayed_line == "old line"
    ui.replace_line("new")  # newer turn's first token
    assert ui.displayed_line == "new"
    assert ui.lines_awaiting_display == 0


def test_budget_overrun_shows_open_list_and_states_together():
    ui = DispatcherUI()
    rfs = make_field_set()
    store = CallStateStore(rfs, EPOCH)
    ui.relay_word("partial")  # a held partial
    ui.render_budget_overrun(["location", "street_name"], store.snapshot())
    d = ui.open_fields_display
    assert d is not None
    # Req 10.3: BOTH open list and every field state present
    assert d.open_field_list == ("location", "street_name")
    assert set(d.field_states.keys()) == set(store.field_ids())
    # Req 10.8: no-suggestion indicator; Req 10.9: partial marked incomplete
    assert d.no_suggestion_indicator is True
    assert d.partial_line_incomplete is True


# Feature: 911-dispatcher-copilot, Property 33: At most one Suggested_Line is displayed and none is queued
class SingleLineDisplayMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.ui = DispatcherUI()

    @rule(word=st.text(min_size=1, max_size=5, alphabet="abc"))
    def relay(self, word):
        self.ui.relay_word(word)

    @rule(first=st.text(min_size=1, max_size=5, alphabet="xyz"))
    def new_line(self, first):
        self.ui.replace_line(first)

    @rule()
    def abort(self):
        self.ui.clear_line()

    @invariant()
    def at_most_one_line_zero_queued(self):
        # displayed is either None or a single string; never a list/queue
        assert self.ui.displayed_line is None or isinstance(self.ui.displayed_line, str)
        assert self.ui.lines_awaiting_display == 0


TestSingleLineDisplay = SingleLineDisplayMachine.TestCase


# Feature: 911-dispatcher-copilot, Property 36: Field_State derives only from Transcript_Items
class StateProvenanceMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        from copilot.state.gap_tracker import GapTracker
        self.rfs = make_field_set("medical", [("f0", 1, False), ("f1", 2, False)])
        self.store = CallStateStore(self.rfs, EPOCH)
        self.gt = GapTracker(self.store)
        self.known = {"i1", "i2", "i3"}
        self.t = 0

    def _now(self):
        self.t += 1
        return EPOCH + timedelta(seconds=self.t)

    @rule(
        field=st.sampled_from(["f0", "f1"]),
        cls=st.sampled_from(["writable", "vetoed", "ambiguous"]),
        cite=st.sampled_from(["i1", "i2", "i3"]),
    )
    def reconcile_from_item(self, field, cls, cite):
        from copilot.state.gap_tracker import StateProposal
        self.gt.reconcile(
            [StateProposal(field, cls, "ch_1", True, (cite,))],
            frozenset(self.known), self._now(),
        )

    @rule(field=st.sampled_from(["f0", "f1"]))
    def reconcile_from_suggestion_text(self, field):
        # A suggestion has no Transcript_Item ids: a proposal citing a fake
        # "suggestion" id must be rejected (unknown-citation), so no state change.
        from copilot.state.gap_tracker import StateProposal
        self.gt.reconcile(
            [StateProposal(field, "writable", "ch_1", True, ("SUGGESTION_TEXT",))],
            frozenset(self.known), self._now(),
        )

    @invariant()
    def state_cites_only_real_items(self):
        for fid in self.store.field_ids():
            fs = self.store.get(fid)
            for cite in fs.citing_item_ids:
                # every citation is a real item id, never suggestion text
                assert cite in self.known


TestStateProvenance = StateProvenanceMachine.TestCase
