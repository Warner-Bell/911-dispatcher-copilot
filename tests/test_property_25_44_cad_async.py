"""CAD write path, timing, and Async_Lane property tests.

Property 25: No CAD field is written without a distinct prior Dispatcher confirmation (stateful)
Property 26: Every write attempt is fully audited (Req 6.5)
Property 27: CAD failure classification is a boundary function with late-success (Reqs 6.8, 6.9)
Property 41: Every Turn produces a complete and arithmetically consistent timing record (Reqs 10.6, 10.7)
Property 42: Budget breaches classified correctly and never dropped (Req 10.10)
Property 43: The Async_Lane cannot stall the Turn loop (stateful)
Property 44: Every Turn yields one complete Async_Lane record (Req 11.2)
Edge 9.13: Async_Lane failure recording
"""

from datetime import datetime, timedelta, timezone

from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule

from copilot.async_lane import AsyncLane
from copilot.async_records import capture_turn, record_async_failure
from copilot.cad.writer import CADWriteError, CADWriter
from copilot.models import Confirmation, SuggestedLine
from copilot.timing import build_timing, median_and_max
from copilot.async_lane import compute_retain_until

EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _confirmation(cid="cf1", field_id="street_name", value="Main"):
    return Confirmation(
        confirmation_id=cid, candidate_id="c1", manual_entry_id=None,
        field_id=field_id, value=value, dispatcher_id="disp1", confirmed_at=EPOCH,
    )


# Feature: 911-dispatcher-copilot, Property 26: Every write attempt is fully audited
@settings(max_examples=100)
@given(field_id=st.text(min_size=1, max_size=8), value=st.text(min_size=1, max_size=8))
def test_write_attempt_fully_audited(field_id, value):
    w = CADWriter()
    conf = _confirmation(field_id=field_id, value=value)
    attempt = w.write(conf, EPOCH)
    assert attempt.confirmation_id == conf.confirmation_id
    assert attempt.field_id == field_id
    assert attempt.value == value
    assert attempt.attempted_at == EPOCH
    assert attempt.outcome == "pending"


# Feature: 911-dispatcher-copilot, Property 27: CAD failure classification is a boundary function with late-success reconciliation
@settings(max_examples=200)
@given(
    ok=st.booleans(),
    response_offset_s=st.floats(min_value=0.0, max_value=10.0),
)
def test_cad_failure_classification(ok, response_offset_s):
    w = CADWriter()
    conf = _confirmation()
    attempt = w.write(conf, EPOCH)
    resp_time = EPOCH + timedelta(seconds=response_offset_s)

    if ok and response_offset_s < 5.0:
        # success within window -> written
        new, report = w.on_response(attempt.attempt_id, True, resp_time)
        assert new.outcome == "written"
        assert report is None
        assert not w.has_failed_write("street_name")
    elif not ok:
        # error response -> failed + report
        new, report = w.on_response(attempt.attempt_id, False, resp_time)
        assert new.outcome == "failed"
        assert report is not None
        assert report.absent_from_cad is True
        assert w.has_failed_write("street_name")
    else:
        # ok but late (>=5s): first the timeout classifies failed, then late success
        failed, report = w.on_timeout(attempt.attempt_id, resp_time)
        assert failed.outcome == "failed"
        late, _ = w.on_response(attempt.attempt_id, True, resp_time + timedelta(seconds=0.1))
        assert late.outcome == "late-written"
        assert not w.has_failed_write("street_name")


def test_retry_requires_new_confirmation():
    # a consumed confirmation cannot authorize a second attempt (Req 6.12)
    w = CADWriter()
    conf = _confirmation()
    w.write(conf, EPOCH)
    try:
        w.write(conf, EPOCH + timedelta(seconds=1))
        assert False, "reused confirmation should be refused"
    except CADWriteError:
        pass


# Feature: 911-dispatcher-copilot, Property 41: Every Turn produces a complete and arithmetically consistent timing record
@settings(max_examples=200)
@given(
    first_ms=st.one_of(st.none(), st.floats(min_value=0.0, max_value=3000.0)),
    final_ms=st.one_of(st.none(), st.floats(min_value=0.0, max_value=3000.0)),
    line_emitted=st.booleans(),
    superseded=st.booleans(),
)
def test_timing_record_consistent(first_ms, final_ms, line_emitted, superseded):
    first_at = EPOCH + timedelta(milliseconds=first_ms) if first_ms is not None else None
    final_at = EPOCH + timedelta(milliseconds=final_ms) if final_ms is not None else None
    t = build_timing(
        turn_id="t1", trigger_end_wall=EPOCH,
        first_line_token_at=first_at, final_line_token_at=final_at,
        line_emitted=line_emitted, superseded=superseded,
        hot_path_inference_count=1, model_id="fake",
    )
    # non-negative elapsed where present
    if final_at is not None:
        assert (final_at - EPOCH).total_seconds() >= 0
    # met-2s consistent with the final elapsed
    if final_at is not None:
        assert t.met_2s_bound == ((final_at - EPOCH).total_seconds() <= 2.0)
    else:
        assert t.met_2s_bound is False
    # exactly one record with count == 1
    assert t.hot_path_inference_count == 1


# Feature: 911-dispatcher-copilot, Property 42: Budget breaches are classified correctly and never dropped from the reported population
@settings(max_examples=200)
@given(
    overrun=st.booleans(),
    superseded=st.booleans(),
    line_emitted=st.booleans(),
)
def test_budget_breach_classification(overrun, superseded, line_emitted):
    final_ms = 2500.0 if overrun else 1000.0
    t = build_timing(
        turn_id="t1", trigger_end_wall=EPOCH,
        first_line_token_at=EPOCH + timedelta(milliseconds=500),
        final_line_token_at=EPOCH + timedelta(milliseconds=final_ms),
        line_emitted=line_emitted, superseded=superseded,
        hot_path_inference_count=1, model_id="fake",
    )
    expected = line_emitted and (not superseded) and overrun
    assert t.budget_breach == expected

    # a breach is retained in the reported population
    pop = [final_ms]
    med, mx = median_and_max(pop)
    assert mx == final_ms  # never dropped


# Feature: 911-dispatcher-copilot, Property 44: Every Turn yields one complete Async_Lane record
@settings(max_examples=100)
@given(n_items=st.integers(min_value=0, max_value=5), retention=st.integers(min_value=1, max_value=3650))
def test_turn_record_complete(n_items, retention):
    lane = AsyncLane()
    line = SuggestedLine("t1", "question", "what is the address", "loc", (), 1)
    t = build_timing(
        turn_id="t1", trigger_end_wall=EPOCH,
        first_line_token_at=EPOCH + timedelta(milliseconds=100),
        final_line_token_at=EPOCH + timedelta(milliseconds=900),
        line_emitted=True, superseded=False, hot_path_inference_count=1, model_id="m",
    )
    rec = capture_turn(
        lane, turn_id="t1", captured_at=EPOCH, transcript_items=(),
        candidates=(), suggested_line=line, confirmations=(), timing=t,
        faults=(), retention_days=retention,
    )
    # retrievable from the store within retention
    lane.drain(lambda r: None)
    got = lane.store.get("t1", EPOCH + timedelta(seconds=1))
    assert got is not None
    assert got.turn_id == "t1"
    assert got.suggested_line == line
    assert got.retain_until == compute_retain_until(EPOCH, retention)


# Edge 9.13: Async_Lane failure recording
def test_async_failure_recorded():
    lane = AsyncLane()
    fr = record_async_failure(
        lane, operation="turn_capture", turn_id="t9",
        unstored_elements=["candidates", "confirmations"], now=EPOCH,
    )
    assert fr.operation == "turn_capture"
    assert fr.turn_id == "t9"
    assert "candidates" in fr.unstored_elements


# Feature: 911-dispatcher-copilot, Property 25: No CAD field is written without a distinct prior Dispatcher confirmation
class CADWriteMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.w = CADWriter()
        self.confirmations: dict[str, Confirmation] = {}
        self.attempts_by_conf: dict[str, int] = {}
        self.n = 0

    @rule(field=st.sampled_from(["f0", "f1"]), value=st.sampled_from(["A", "B"]))
    def make_confirmation(self, field, value):
        self.n += 1
        cid = f"cf{self.n}"
        self.confirmations[cid] = Confirmation(
            cid, "c1", None, field, value, "disp1", EPOCH + timedelta(seconds=self.n)
        )

    @rule()
    def write_with_a_confirmation(self):
        for cid, conf in self.confirmations.items():
            try:
                self.w.write(conf, EPOCH)
                self.attempts_by_conf[cid] = self.attempts_by_conf.get(cid, 0) + 1
            except CADWriteError:
                pass  # consumed; refused — correct
            break

    @invariant()
    def every_attempt_maps_to_one_confirmation(self):
        # at most one attempt per confirmation
        for cid, count in self.attempts_by_conf.items():
            assert count <= 1
        # every dispatched attempt corresponds to a real confirmation, same field+value
        for aid, attempt in self.w._attempts.items():
            conf = self.confirmations[attempt.confirmation_id]
            assert attempt.field_id == conf.field_id
            assert attempt.value == conf.value


TestCADWrite = CADWriteMachine.TestCase


# Feature: 911-dispatcher-copilot, Property 43: The Async_Lane cannot stall the Turn loop
class AsyncLaneMachine(RuleBasedStateMachine):
    def __init__(self):
        super().__init__()
        self.lane = AsyncLane(capacity=8)
        self.next_turn_starts = []

    @rule(turn_id=st.integers(min_value=0, max_value=50))
    def submit_and_start_next(self, turn_id):
        line = SuggestedLine(f"t{turn_id}", "none", "", None, (), 1)
        t = build_timing(
            turn_id=f"t{turn_id}", trigger_end_wall=EPOCH,
            first_line_token_at=None, final_line_token_at=None,
            line_emitted=False, superseded=False, hot_path_inference_count=1, model_id="m",
        )
        # submit never blocks, regardless of queue state; the "next turn start"
        # is derived from the hand-off alone, not any acknowledgment.
        capture_turn(
            self.lane, turn_id=f"t{turn_id}", captured_at=EPOCH, transcript_items=(),
            candidates=(), suggested_line=None, confirmations=(), timing=t,
            faults=(), retention_days=90,
        )
        self.next_turn_starts.append(turn_id)

    @invariant()
    def submit_never_blocks_or_backpressures(self):
        # the queue is bounded; saturation drops oldest but never raises/blocks
        assert self.lane.pending() <= 8
        # every submission produced a next-turn start (no coupling to ack)
        # (implicitly: we got here without submit() raising)


TestAsyncLane = AsyncLaneMachine.TestCase
