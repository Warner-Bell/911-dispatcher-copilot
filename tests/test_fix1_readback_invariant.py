"""Fix 1 (SAFETY) invariant: the read-back gate is UN-BYPASSABLE.

INVARIANT UNDER TEST
--------------------
No alphanumeric-bearing field can reach the CAD write path with an authorized
(minted-Confirmation) write unless a Read_Back_Prompt outcome has been recorded
for the confirming candidate -- at ANY confidence (including 1.0), for ANY
Verifier classification (writable / vetoed / ambiguous), via ANY authorization
path (direct confirm, supersede-retained candidate, retry, manual entry).

WHY THIS TEST EXISTS
--------------------
The FieldCandidate.writable derived property was correct, but nothing on the
authorization -> CAD path consulted it: DispatcherUI.confirm() minted a
Confirmation for any candidate_id, and CADWriter.write() dispatched any
Confirmation. So a confident-wrong all-digit value on an alphanumeric field
(the 2026-08-26 "six B" -> "60" @ 0.9972 finding) could be confirmed and written
with no read-back. This was a real defense-in-depth bug. The gate
now lives at the Confirmation-minting boundary, which is the sole authorization
token the CAD_Writer acts on.

The Confirmation is the ONLY authorization token CADWriter.write() accepts, and
CADWriter has no other write entry point, so gating Confirmation minting closes
every path to the CAD write. This test drives each path and asserts the block,
then asserts the gate lifts exactly when (and only when) a read-back outcome is
recorded.

Requirements: 5.6, 5.11, 6.1, 6.2, 6.4, 6.12, 10.4
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from copilot.cad.writer import CADWriter
from copilot.coordinator import AbortReason, Coordinator
from copilot.extract.extractor import build_candidate
from copilot.models import FieldCandidate, TranscriptItem
from copilot.ui.dispatcher_ui import ConfirmationRefused, DispatcherUI

EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)
THRESHOLD = 0.5

# The alphanumeric-bearing field is the load-bearing case. "apartment" is
# declared alphanumeric-bearing in the standard field set.
ALNUM_FIELD = "apartment"


def _item(item_id: str, text: str, conf: float) -> TranscriptItem:
    return TranscriptItem(
        item_id=item_id, text=text, channel="ch_1", confidence=conf,
        start_s=0.0, end_s=1.0, start_wall=EPOCH, end_wall=EPOCH,
        stabilized_partial=False, attribution="channel-id",
    )


def _alnum_candidate(value_text: str, conf: float, cid: str = "c1") -> FieldCandidate:
    """A candidate on an alphanumeric-bearing field: read-back always required."""
    return build_candidate(
        candidate_id=cid, field_id=ALNUM_FIELD, turn_id="t1",
        source_channel="ch_1", source_text=value_text,
        covering_items=(_item("i1", value_text, conf),),
        veto_threshold=THRESHOLD, field_alphanumeric_bearing=True,
    )


# --------------------------------------------------------------------------
# The confident-wrong case, driven through EVERY path to CAD.
# --------------------------------------------------------------------------

# all-digit values a shape-keyed gate would wave through, plus letter-digit mixes
CONFIDENT_WRONG_VALUES = ["60", "40", "6", "101", "6B", "12 C"]


@settings(max_examples=200)
@given(
    value_text=st.sampled_from(CONFIDENT_WRONG_VALUES),
    conf=st.sampled_from([1.0, 0.9972, 0.75, 0.5, 0.2]),  # includes conf 1.0
)
def test_confident_wrong_blocked_direct_confirm(value_text, conf):
    """Path 1: direct present -> confirm. Blocked with no read-back outcome."""
    ui = DispatcherUI()
    cand = _alnum_candidate(value_text, conf)
    # The candidate itself is not writable at any confidence (field-keyed gate).
    assert cand.read_back_required is True
    assert cand.writable is False
    ui.present_candidate(cand)
    with pytest.raises(ConfirmationRefused):
        ui.confirm("c1", "disp1", cand.value or value_text, ALNUM_FIELD, EPOCH, "cf1")
    # No authorization token was minted -> nothing can reach CADWriter.
    assert ui.confirmations == []


@settings(max_examples=100)
@given(conf=st.sampled_from([1.0, 0.9972, 0.6]))
def test_confident_wrong_blocked_via_supersede_retained(conf):
    """Path 2: candidate retained across a ch_0 supersede abort, then confirm.
    Retention must not launder writability."""
    ui = DispatcherUI()
    cand = _alnum_candidate("60", conf, cid="cR")
    coord = Coordinator("t1")
    # candidate is retained by the Coordinator across the unified abort
    coord.mark_first_token(EPOCH)
    coord.emit([], [cand], [ALNUM_FIELD])
    coord.abort_line(
        AbortReason.CH0_SUPERSEDE,
        stop_requested_at=EPOCH, stop_completed_at=EPOCH + timedelta(milliseconds=10),
    )
    retained = coord.retained_candidates
    assert len(retained) == 1 and retained[0].candidate_id == "cR"
    # present the retained candidate and try to confirm it: still blocked
    ui.present_candidate(retained[0])
    with pytest.raises(ConfirmationRefused):
        ui.confirm("cR", "disp1", "60", ALNUM_FIELD, EPOCH, "cf1")
    assert ui.confirmations == []


@settings(max_examples=100)
@given(conf=st.sampled_from([1.0, 0.9972, 0.6]))
def test_confident_wrong_blocked_on_retry(conf):
    """Path 3: retry. A retry structurally needs a NEW Confirmation (Req 6.12);
    minting that new Confirmation runs the SAME gate, so a retry cannot bypass."""
    ui = DispatcherUI()
    cand = _alnum_candidate("60", conf, cid="cRetry")
    ui.present_candidate(cand)
    # first authorization attempt refused
    with pytest.raises(ConfirmationRefused):
        ui.confirm("cRetry", "disp1", "60", ALNUM_FIELD, EPOCH, "cf1")
    # "retry" == mint another Confirmation for the same candidate: also refused
    with pytest.raises(ConfirmationRefused):
        ui.confirm("cRetry", "disp1", "60", ALNUM_FIELD, EPOCH + timedelta(seconds=1), "cf2")
    assert ui.confirmations == []


def test_confident_wrong_blocked_unknown_candidate_fail_closed():
    """Path 4: forge a confirmation for a candidate the UI never presented.
    Fail-closed: an unknown candidate_id cannot be authorized. This is the exact
    original bypass (confirm() used to mint for any id)."""
    ui = DispatcherUI()
    with pytest.raises(ConfirmationRefused):
        ui.confirm("ghost", "disp1", "60", ALNUM_FIELD, EPOCH, "cf1")
    assert ui.confirmations == []


# --------------------------------------------------------------------------
# The gate LIFTS only after a read-back outcome is recorded (both outcomes).
# --------------------------------------------------------------------------

@settings(max_examples=100)
@given(
    value_text=st.sampled_from(CONFIDENT_WRONG_VALUES),
    outcome=st.sampled_from(["caller-confirmed", "caller-corrected"]),
)
def test_gate_lifts_after_read_back_recorded(value_text, outcome):
    """After a Dispatcher records a read-back outcome, the SAME candidate becomes
    writable and confirm() mints exactly one authorization token that CADWriter
    accepts. This proves the gate is a gate, not a wall."""
    ui = DispatcherUI()
    # underlying Verifier classification must be writable for the value to be
    # writable once the read-back hold lifts; a high-confidence single-norm value.
    cand = build_candidate(
        candidate_id="c1", field_id=ALNUM_FIELD, turn_id="t1",
        source_channel="ch_1", source_text=value_text,
        covering_items=(_item("i1", value_text, 0.99),),
        veto_threshold=THRESHOLD, field_alphanumeric_bearing=True,
    )
    ui.present_candidate(cand)
    # blocked before read-back
    with pytest.raises(ConfirmationRefused):
        ui.confirm("c1", "disp1", cand.value or value_text, ALNUM_FIELD, EPOCH, "cf1")
    # record the outcome; the stored candidate now recomputes writable
    ui.record_read_back("c1", outcome)  # type: ignore[arg-type]
    stored = ui.presented_candidates["c1"]
    if stored.classification == "writable":
        conf = ui.confirm("c1", "disp1", stored.value or value_text, ALNUM_FIELD,
                          EPOCH + timedelta(seconds=1), "cf2")
        assert conf in ui.confirmations
        # and CADWriter accepts exactly this token, one attempt
        w = CADWriter()
        attempt = w.write(conf, EPOCH + timedelta(seconds=2))
        assert attempt.value == (stored.value or value_text)
        assert attempt.outcome == "pending"
    else:
        # vetoed/ambiguous underlying value stays unwritable even after read-back
        with pytest.raises(ConfirmationRefused):
            ui.confirm("c1", "disp1", value_text, ALNUM_FIELD,
                       EPOCH + timedelta(seconds=1), "cf2")


# --------------------------------------------------------------------------
# Cross-check: a non-alphanumeric, high-confidence, writable value needs NO
# read-back and confirms straight through (guards against the gate becoming a
# wall that blocks legitimate writes).
# --------------------------------------------------------------------------

def test_non_alphanumeric_writable_confirms_without_read_back():
    ui = DispatcherUI()
    cand = build_candidate(
        candidate_id="c1", field_id="street_name", turn_id="t1",
        source_channel="ch_1", source_text="Main",
        covering_items=(_item("i1", "Main", 0.99),),
        veto_threshold=THRESHOLD, field_alphanumeric_bearing=False,
    )
    assert cand.read_back_required is False
    assert cand.writable is True
    ui.present_candidate(cand)
    conf = ui.confirm("c1", "disp1", "Main", "street_name", EPOCH, "cf1")
    assert conf in ui.confirmations
    w = CADWriter()
    attempt = w.write(conf, EPOCH + timedelta(seconds=1))
    assert attempt.value == "Main"
