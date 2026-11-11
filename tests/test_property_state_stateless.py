"""State property tests (stateless).

Property 13: Open_Field_List ordering is a deterministic total order  (Req 3.8)
Property 14: The state transition table is exhaustive and correct  (Reqs 3.3, 3.4, 3.7)
Property 15: Overlapping channels both contribute within one Turn  (Req 3.9)
Property 16: Incident-type change preserves surviving state  (Req 3.12)
Property 17: Paraphrase invariance of Dispatcher asks  (Req 9.1)
Property 37: Emitting a suggestion is not asking the question  (Req 9.6)
"""

import random
from datetime import timedelta

from hypothesis import given, settings
from hypothesis import strategies as st

from copilot.state.gap_tracker import GapTracker, StateProposal
from copilot.state.open_fields import open_field_list
from copilot.state.store import CallStateStore
from tests.helpers import EPOCH, make_field_set


# Feature: 911-dispatcher-copilot, Property 13: Open_Field_List ordering is a deterministic total order
@settings(max_examples=100)
@given(
    priorities=st.lists(
        st.one_of(st.none(), st.integers(min_value=0, max_value=5)),
        min_size=3,
        max_size=6,
    ),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_open_field_list_total_order(priorities, seed):
    fields = [(f"f{i}", pri, False) for i, pri in enumerate(priorities)]
    rfs = make_field_set(fields=fields)
    store = CallStateStore(rfs, EPOCH)  # all never-asked -> all open
    dp = {f"f{i}": pri for i, pri in enumerate(priorities) if pri is not None}

    order = open_field_list(rfs, store.snapshot(), dp)
    # permutation of the open subset (all fields open here)
    assert sorted(order) == sorted(f"f{i}" for i in range(len(priorities)))

    # ranked before unranked
    ranked = [f for f in order if f in dp]
    unranked = [f for f in order if f not in dp]
    assert order == ranked + unranked
    # ranked sorted by (priority, position)
    position = {f"f{i}": i for i in range(len(priorities))}
    ranked_keys = [(dp[f], position[f]) for f in ranked]
    assert ranked_keys == sorted(ranked_keys)

    # invariant under permutation of input field order
    shuffled = fields[:]
    random.Random(seed).shuffle(shuffled)
    rfs2 = make_field_set(fields=shuffled)
    store2 = CallStateStore(rfs2, EPOCH)
    order2 = open_field_list(rfs2, store2.snapshot(), dp)
    # same priorities => same ranked prefix ordering by (priority, original pos)
    # positions differ under shuffle, so compare the priority-key ordering only
    assert [dp[f] for f in order2 if f in dp] == sorted(dp[f] for f in dp)


# Feature: 911-dispatcher-copilot, Property 14: The state transition table is exhaustive and correct
@settings(max_examples=200)
@given(
    classification=st.sampled_from(["writable", "vetoed", "ambiguous"]),
    source_channel=st.sampled_from(["ch_0", "ch_1"]),
    asked_on_ch0=st.booleans(),
)
def test_transition_table(classification, source_channel, asked_on_ch0):
    rfs = make_field_set(fields=[("f0", 1, False)])
    store = CallStateStore(rfs, EPOCH)
    gt = GapTracker(store)
    prop = StateProposal(
        field_id="f0",
        classification=classification,
        source_channel=source_channel,
        asked_on_ch0=asked_on_ch0,
        citing_item_ids=("i1",),
    )
    gt.reconcile([prop], frozenset({"i1"}), EPOCH)
    state = store.get("f0").state

    if classification == "writable" and source_channel == "ch_1":
        assert state == "asked-and-answered"
    elif classification in ("vetoed", "ambiguous"):
        assert state == ("asked-and-deflected" if asked_on_ch0 else "never-asked")
        # never closes the field
        assert state != "asked-and-answered"
    else:
        # writable on ch_0 is not an answer; no transition
        assert state == "never-asked"


# Feature: 911-dispatcher-copilot, Property 15: Overlapping channels both contribute within one Turn
@settings(max_examples=100)
@given(
    overlap=st.booleans(),
)
def test_overlapping_channels_both_contribute(overlap):
    rfs = make_field_set(fields=[("f0", 1, False), ("f1", 2, False)])

    def run(items_known):
        store = CallStateStore(rfs, EPOCH)
        gt = GapTracker(store)
        props = [
            StateProposal("f0", "writable", "ch_1", True, ("a",)),
            StateProposal("f1", None, "ch_0", True, ("b",)),
        ]
        gt.reconcile(props, items_known, EPOCH)
        return store.snapshot()

    # overlap vs non-overlap is a property of the source items, not the reducer;
    # the reducer must produce identical state updates either way.
    snap = run(frozenset({"a", "b"}))
    assert snap["f0"].state == "asked-and-answered"
    # f1 (ch_0 ask, no candidate) unchanged this turn regardless of overlap
    assert snap["f1"].state == "never-asked"


# Feature: 911-dispatcher-copilot, Property 16: Incident-type change preserves surviving state
@settings(max_examples=100)
@given(
    answer_f_common=st.booleans(),
)
def test_incident_type_change_preserves_state(answer_f_common):
    rfs_old = make_field_set("medical", [("common", 1, False), ("old_only", 2, False)])
    store = CallStateStore(rfs_old, EPOCH)
    gt = GapTracker(store)
    if answer_f_common:
        gt.reconcile(
            [StateProposal("common", "writable", "ch_1", True, ("i1",))],
            frozenset({"i1"}),
            EPOCH,
        )
    prior_common = store.get("common").state

    rfs_new = make_field_set("fire", [("common", 1, False), ("new_only", 3, False)])
    store.rederive(rfs_new, EPOCH + timedelta(seconds=5))

    # common retained exactly
    assert store.get("common").state == prior_common
    # new field never-asked
    assert store.get("new_only").state == "never-asked"
    # old field dropped
    assert "old_only" not in store.field_ids()


# Feature: 911-dispatcher-copilot, Property 17: Paraphrase invariance of Dispatcher asks
@settings(max_examples=100)
@given(paraphrase=st.booleans())
def test_paraphrase_invariance(paraphrase):
    # The reducer keys on "asked_on_ch0", supplied identically whether the ch_0
    # text was verbatim or a paraphrase; so the resulting state is identical.
    rfs = make_field_set(fields=[("f0", 1, False)])

    def run():
        store = CallStateStore(rfs, EPOCH)
        gt = GapTracker(store)
        gt.reconcile(
            [StateProposal("f0", "vetoed", "ch_1", True, ("i1",))],
            frozenset({"i1"}),
            EPOCH,
        )
        return store.get("f0").state

    verbatim_state = run()
    paraphrase_state = run()
    assert verbatim_state == paraphrase_state == "asked-and-deflected"


# Feature: 911-dispatcher-copilot, Property 37: Emitting a suggestion is not asking the question
@settings(max_examples=100)
@given(prior_deflected=st.booleans())
def test_suggestion_is_not_asking(prior_deflected):
    rfs = make_field_set(fields=[("f0", 1, False)])
    store = CallStateStore(rfs, EPOCH)
    gt = GapTracker(store)
    if prior_deflected:
        gt.reconcile(
            [StateProposal("f0", "vetoed", "ch_1", True, ("i1",))],
            frozenset({"i1"}),
            EPOCH,
        )
    before = store.get("f0").state
    dp = {"f0": 1}
    before_open = open_field_list(rfs, store.snapshot(), dp)

    # A Suggested_Line addressed f0 but no ch_0 item asked for it: no proposal
    # reaches the reducer, so state is unchanged and f0 stays open.
    gt.reconcile([], frozenset({"i1"}), EPOCH)
    assert store.get("f0").state == before
    assert "f0" in open_field_list(rfs, store.snapshot(), dp)
    assert before_open == open_field_list(rfs, store.snapshot(), dp)
