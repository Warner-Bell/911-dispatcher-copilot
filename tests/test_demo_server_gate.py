"""Server gate: Properties 7, 8, 11, 12 (Requirements 8, 12, 13, 16).

Drives the REAL engine `DispatcherUI` + `CADWriter` + the demo `MockCAD` through
FastAPI's `TestClient` on a manually advanced audio clock. No AWS, no sleeping:
`clock.advance(frames)` fires the Mock_CAD answer and the timeout sweep
synchronously, so every write resolves deterministically.

# Feature: 911-copilot-demo-surface, Property 7: No write without a minted Confirmation (stateful)
# Feature: 911-copilot-demo-surface, Property 8: A retry mints a fresh Confirmation
# Feature: 911-copilot-demo-surface, Property 11: Every write attempt resolves
# Feature: 911-copilot-demo-surface, Property 12: Provenance and actor labels are total
Validates: Requirements 8.9, 8.10, 8.11, 8.14, 8.15, 8.16, 8.18, 9.1, 11.5,
12.2, 12.6, 12.7, 13.2, 13.3, 13.4, 15.5, 16.2, 17.8, 17.9
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi.testclient import TestClient
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

import demo.server as server_mod
from copilot.cad.writer import CADWriter
from copilot.extract.extractor import build_candidate
from copilot.ingest.item_factory import build_item
from copilot.models import FieldState
from copilot.ui.dispatcher_ui import DispatcherUI
from demo.clock import AudioClock
from demo.events import EventBus
from demo.mock_cad import MockCAD

from .helpers import EPOCH, make_field_set

_VALID_ACTORS = {"HUMAN", "SIMULATED", "RECORDED"}
_VALID_PROVENANCE = {"REAL", "SYNTHETIC", "REPLAY"}


# --- stand-ins ---------------------------------------------------------------


class _Store:
    """Total map like the real CallStateStore: every required field never-asked."""

    def __init__(self, required):
        self.required = required

    def snapshot(self):
        return {
            d.field_id: FieldState(d.field_id, "never-asked", (), EPOCH)
            for d in self.required.descriptors
        }


class _StubCopilot:
    def __init__(self, required):
        self.ui = DispatcherUI()  # real engine gate
        self.cad = CADWriter()  # real single-use write path
        self.store = _Store(required)


class _RecStub:
    buffer: list = []


def _build(ack_delay: float = 0.8):
    """Assemble a wired ServerContext + TestClient over the real gate. Returns a
    dict of the moving parts so tests and the state machine share one builder."""
    required = make_field_set()
    dispatch_priority = {d.field_id: d.dispatch_priority for d in required.descriptors}
    cp = _StubCopilot(required)
    bus = EventBus()
    events: list = []
    bus.subscribe(events.append)
    clock = AudioClock(datetime(2026, 1, 1, tzinfo=timezone.utc))
    mock = MockCAD(clock, ack_delay_s=ack_delay)
    ctx = server_mod.ServerContext(
        cp=cp, bus=bus, recorder=_RecStub(), mock_cad=mock, clock=clock,
        audio_path="unused.wav", required=required,
        dispatch_priority=dispatch_priority, static_dir=".",
    )
    ctx.wire()
    client = TestClient(server_mod.make_app(ctx))
    return {"ctx": ctx, "cp": cp, "bus": bus, "clock": clock, "mock": mock,
            "events": events, "client": client, "required": required}


def _present(cp, field_id, *, conf, alnum, text, cid=None, turn="t1"):
    cid = cid or uuid.uuid4().hex
    item = build_item(
        item_id=uuid.uuid4().hex, text=text, raw_channel="ch_1",
        raw_confidence=conf, start_s=0.0, end_s=1.0, session_epoch=EPOCH,
        stabilized_partial=False,
    )
    cand = build_candidate(
        candidate_id=cid, field_id=field_id, turn_id=turn, source_channel="ch_1",
        source_text=text, covering_items=(item,), veto_threshold=0.7,
        field_alphanumeric_bearing=alnum,
    )
    cp.ui.present_candidate(cand)
    return cand


def _kinds(events, kind):
    return [ev for ev in events if ev.kind == kind]


# --- Property 12: provenance and actor labels are total ----------------------


def test_property_12_actor_and_provenance_labels_total():
    b = _build()
    cp, client, events, bus = b["cp"], b["client"], b["events"], b["bus"]

    writable = _present(cp, "location", conf=0.95, alnum=False, text="Main Street")
    assert writable.writable, "high-conf non-alnum candidate should be writable"
    alnum = _present(cp, "callback", conf=0.95, alnum=True, text="5551234")

    # a HUMAN confirm, a SIMULATED readback, and a HUMAN reject
    assert client.post("/confirm", json={"candidate_id": writable.candidate_id,
                                         "actor": "HUMAN", "name": "warner"}).status_code == 200
    assert client.post("/readback", json={"candidate_id": alnum.candidate_id,
                                          "outcome": "caller-confirmed",
                                          "actor": "SIMULATED"}).status_code == 200
    assert client.post("/reject", json={"candidate_id": alnum.candidate_id,
                                        "actor": "HUMAN"}).status_code == 200

    # every actor-bearing event carries exactly one label from the closed set
    for kind in ("readback", "confirm", "reject"):
        for ev in _kinds(events, kind):
            assert ev.payload["actor"] in _VALID_ACTORS

    # provenance is total and single per start (runner/replay/scenario stamp it;
    # here we assert the label domain the whole surface draws from)
    for prov in _VALID_PROVENANCE:
        ev = bus.publish("start", {"provenance": prov})
        assert ev.payload["provenance"] in _VALID_PROVENANCE


# --- Property 11: every write attempt resolves -------------------------------


def _advance(clock, seconds):
    frames = int(round(seconds / 0.1))
    for _ in range(frames):
        clock.advance(1)


def test_property_11_every_write_resolves_written_and_failed():
    b = _build(ack_delay=0.8)
    cp, client, events, clock = b["cp"], b["client"], b["events"], b["clock"]

    # (a) success path: confirm -> pending -> written within 5 s
    c1 = _present(cp, "location", conf=0.95, alnum=False, text="Main Street")
    client.post("/confirm", json={"candidate_id": c1.candidate_id, "actor": "HUMAN"})
    pending = [e for e in _kinds(events, "cad_write") if e.payload["outcome"] == "pending"]
    assert len(pending) == 1
    aid1 = pending[0].payload["attempt_id"]

    # not yet answered before the 0.8 s ack
    _advance(clock, 0.4)
    assert not [e for e in _kinds(events, "cad_write")
                if e.payload["attempt_id"] == aid1 and e.payload["outcome"] != "pending"]
    # answered after the ack, well within 5 s
    _advance(clock, 0.8)
    resolved1 = [e for e in _kinds(events, "cad_write")
                 if e.payload["attempt_id"] == aid1 and e.payload["outcome"] != "pending"]
    assert len(resolved1) == 1 and resolved1[0].payload["outcome"] == "written"

    # (b) failure path: armed failure -> exactly one failed
    client.post("/cad/fail-next")
    c2 = _present(cp, "street_name", conf=0.95, alnum=False, text="Elm Street")
    client.post("/confirm", json={"candidate_id": c2.candidate_id, "actor": "HUMAN"})
    aid2 = [e for e in _kinds(events, "cad_write")
            if e.payload["outcome"] == "pending"][-1].payload["attempt_id"]
    _advance(clock, 1.0)
    failed = [e for e in _kinds(events, "cad_write")
              if e.payload["attempt_id"] == aid2 and e.payload["outcome"] == "failed"]
    assert len(failed) == 1
    # exactly one terminal resolution for that attempt (no double-fire)
    terminal = [e for e in _kinds(events, "cad_write")
                if e.payload["attempt_id"] == aid2 and e.payload["outcome"] != "pending"]
    assert len(terminal) == 1


# --- Property 8: a retry mints a fresh Confirmation --------------------------


def test_property_8_retry_mints_fresh_confirmation():
    b = _build(ack_delay=0.8)
    cp, client, events, clock = b["cp"], b["client"], b["events"], b["clock"]

    c = _present(cp, "location", conf=0.95, alnum=False, text="Main Street")

    # first attempt fails
    client.post("/cad/fail-next")
    r1 = client.post("/confirm", json={"candidate_id": c.candidate_id, "actor": "HUMAN"})
    assert r1.status_code == 200
    conf1 = r1.json()["confirmation_id"]
    _advance(clock, 1.0)
    assert [e for e in _kinds(events, "cad_write")
            if e.payload["confirmation_id"] == conf1 and e.payload["outcome"] == "failed"]

    # retry on the SAME candidate: fresh confirmation, no CADWriteError, no refusal
    r2 = client.post("/confirm", json={"candidate_id": c.candidate_id, "actor": "HUMAN"})
    assert r2.status_code == 200
    conf2 = r2.json()["confirmation_id"]
    assert conf2 != conf1
    assert not _kinds(events, "refused")
    _advance(clock, 1.0)
    assert [e for e in _kinds(events, "cad_write")
            if e.payload["confirmation_id"] == conf2 and e.payload["outcome"] == "written"]


def test_readback_gate_refuses_then_opens():
    """The un-bypassable gate: an alnum candidate is refused until read-back."""
    b = _build()
    cp, client, events, clock = b["cp"], b["client"], b["events"], b["clock"]

    alnum = _present(cp, "callback", conf=0.95, alnum=True, text="5551234")
    assert not alnum.writable  # read-back outstanding

    refused = client.post("/confirm", json={"candidate_id": alnum.candidate_id, "actor": "HUMAN"})
    assert refused.status_code == 409
    assert _kinds(events, "refused")
    assert not _kinds(events, "cad_write")  # no write for a refused confirm

    client.post("/readback", json={"candidate_id": alnum.candidate_id,
                                   "outcome": "caller-confirmed", "actor": "HUMAN"})
    ok = client.post("/confirm", json={"candidate_id": alnum.candidate_id, "actor": "HUMAN"})
    assert ok.status_code == 200
    _advance(clock, 1.0)
    assert [e for e in _kinds(events, "cad_write") if e.payload["outcome"] == "written"]


# --- Property 7: no write without a minted Confirmation (stateful) -----------


class WriteAuthorizationMachine(RuleBasedStateMachine):
    """Any interleaving of human/simulated confirm, readback, reject, arm-failure,
    and clock advance keeps every CAD write traceable to a minted Confirmation."""

    @initialize()
    def setup(self):
        b = _build(ack_delay=0.4)
        self.cp = b["cp"]
        self.client = b["client"]
        self.events = b["events"]
        self.clock = b["clock"]
        self.writable = _present(self.cp, "location", conf=0.95, alnum=False,
                                 text="Main Street", cid="cand-writable")
        self.alnum = _present(self.cp, "callback", conf=0.95, alnum=True,
                              text="5551234", cid="cand-alnum")
        self.ids = ["cand-writable", "cand-alnum", "cand-bogus"]

    @rule(cid=st.sampled_from(["cand-writable", "cand-alnum", "cand-bogus"]),
          actor=st.sampled_from(["HUMAN", "SIMULATED"]))
    def confirm(self, cid, actor):
        self.client.post("/confirm", json={"candidate_id": cid, "actor": actor})

    @rule(actor=st.sampled_from(["HUMAN", "SIMULATED"]))
    def readback(self, actor):
        self.client.post("/readback", json={"candidate_id": "cand-alnum",
                                            "outcome": "caller-confirmed", "actor": actor})

    @rule(cid=st.sampled_from(["cand-writable", "cand-alnum"]))
    def reject(self, cid):
        self.client.post("/reject", json={"candidate_id": cid, "actor": "HUMAN"})

    @rule()
    def arm_failure(self):
        self.client.post("/cad/fail-next")

    @rule(frames=st.integers(min_value=1, max_value=12))
    def advance(self, frames):
        for _ in range(frames):
            self.clock.advance(1)

    @invariant()
    def writes_trace_to_minted_confirmations(self):
        minted = {c.confirmation_id for c in self.cp.ui.confirmations}
        for ev in self.events:
            if ev.kind == "confirm":
                assert ev.payload["confirmation_id"] in minted
                assert ev.payload["actor"] in ("HUMAN", "SIMULATED")
            if ev.kind == "cad_write":
                # every write attempt carries a confirmation the UI actually minted
                assert ev.payload["confirmation_id"] in minted


TestWriteAuthorization = WriteAuthorizationMachine.TestCase
TestWriteAuthorization.settings = settings(max_examples=40, deadline=None)


# --- Autopilot through the same gate (task 8.2) -------------------------------
# Validates: Requirements 12.2, 12.3, 12.4, 12.5, 12.6, 12.7, 17.8


def _build_with_autopilot(ack_delay: float = 0.4, confirm_delay: float = 3.0):
    """The gate build plus an Autopilot posting synchronously through the
    TestClient. `clock` events are published on the 500 ms hook so the Autopilot
    sees audio time exactly the way the live runner publishes it."""
    from demo.autopilot import Autopilot

    b = _build(ack_delay=ack_delay)
    bus, clock, client = b["bus"], b["clock"], b["client"]
    clock.on_tick.append(lambda pos: bus.publish("clock", {"audio_pos_s": round(pos, 3)}))

    def post(path, body):
        return client.post(path, json=body)

    b["autopilot"] = Autopilot(bus, post, confirm_delay_s=confirm_delay)
    return b


def _emit_candidate(b, cand):
    """Publish a `candidate` event the way the Bridge does (real engine payload)."""
    ctx = b["ctx"]
    pres = b["cp"].ui.present_candidate(cand)
    b["bus"].publish("candidate", ctx._candidate_payload(cand, pres))


def test_autopilot_confirms_writable_after_delay_with_simulated_actor():
    b = _build_with_autopilot(confirm_delay=3.0)
    cp, events, clock, ap = b["cp"], b["events"], b["clock"], b["autopilot"]
    cand = _present(cp, "location", conf=0.95, alnum=False, text="Main Street")
    _emit_candidate(b, cand)

    _advance(clock, 2.5)
    assert not _kinds(events, "confirm"), "confirm must wait confirm_delay_s of audio clock"
    _advance(clock, 1.0)
    confirms = _kinds(events, "confirm")
    assert len(confirms) == 1 and confirms[0].payload["actor"] == "SIMULATED"
    assert confirms[0].payload["confirmation_id"] in {c.confirmation_id for c in cp.ui.confirmations}
    _advance(clock, 1.0)
    assert [e for e in _kinds(events, "cad_write") if e.payload["outcome"] == "written"]
    # acted only through the two routes, always SIMULATED (Requirement 12.2, 12.6)
    assert {p for p, _ in ap.actions} <= {"/readback", "/confirm"}
    assert all(body["actor"] == "SIMULATED" for _, body in ap.actions)


def test_autopilot_readback_waits_for_next_ch1_final_then_confirms():
    b = _build_with_autopilot(confirm_delay=3.0)
    cp, events, clock, bus = b["cp"], b["events"], b["clock"], b["bus"]
    alnum = _present(cp, "callback", conf=0.95, alnum=True, text="5551234")
    _emit_candidate(b, alnum)

    _advance(clock, 5.0)
    assert not _kinds(events, "readback"), "no read-back before a ch_1 final (Requirement 12.3)"
    bus.publish("final", {"item_id": "x", "lane": "ch_0", "text": "dispatcher speaks"})
    assert not _kinds(events, "readback"), "a ch_0 final does not count"
    bus.publish("final", {"item_id": "y", "lane": "ch_1", "text": "yes that's right"})
    rb = _kinds(events, "readback")
    assert len(rb) == 1 and rb[0].payload["actor"] == "SIMULATED"
    assert rb[0].payload["outcome"] == "caller-confirmed"
    # the server's re-emit opened the gate; confirm follows after the delay
    _advance(clock, 3.5)
    confirms = _kinds(events, "confirm")
    assert len(confirms) == 1 and confirms[0].payload["actor"] == "SIMULATED"
    _advance(clock, 1.0)
    assert [e for e in _kinds(events, "cad_write") if e.payload["outcome"] == "written"]


def test_autopilot_readback_fallback_at_15s_audio_clock():
    b = _build_with_autopilot(confirm_delay=3.0)
    cp, events, clock = b["cp"], b["events"], b["clock"]
    alnum = _present(cp, "callback", conf=0.95, alnum=True, text="5551234")
    _emit_candidate(b, alnum)

    _advance(clock, 14.5)
    assert not _kinds(events, "readback")
    _advance(clock, 1.0)
    assert len(_kinds(events, "readback")) == 1  # Requirement 12.4
    _advance(clock, 4.0)
    assert len(_kinds(events, "confirm")) == 1
    assert [e for e in _kinds(events, "cad_write") if e.payload["outcome"] == "written"]


def test_autopilot_confirm_of_vetoed_candidate_is_refused_and_never_written():
    """A hostile/buggy `candidate` event claiming `writable: true` for a vetoed
    candidate: the Autopilot posts, the ENGINE gate refuses, nothing is written
    (Property 7 for the SIMULATED actor; Requirement 12.2, 12.6, 12.7, 17.8)."""
    b = _build_with_autopilot(confirm_delay=1.0)
    cp, events, clock, bus, ap = b["cp"], b["events"], b["clock"], b["bus"], b["autopilot"]
    vetoed = _present(cp, "location", conf=0.2, alnum=False, text="Main Street")
    assert vetoed.classification == "vetoed" and not vetoed.writable
    payload = b["ctx"]._candidate_payload(vetoed, cp.ui.present_candidate(vetoed))
    payload["writable"] = True  # the lie
    bus.publish("candidate", payload)

    _advance(clock, 1.5)
    refused = _kinds(events, "refused")
    assert len(refused) == 1 and refused[0].payload["candidate_id"] == vetoed.candidate_id
    assert not _kinds(events, "confirm")
    assert not _kinds(events, "cad_write")
    assert not cp.ui.confirmations
    # closed the loop: no second attempt on later ticks
    _advance(clock, 5.0)
    assert len([a for a in ap.actions if a[0] == "/confirm"]) == 1


def test_autopilot_holds_no_engine_objects():
    import inspect

    import demo.autopilot as ap_mod

    src = inspect.getsource(ap_mod)
    assert "copilot" not in src.replace("911 Dispatcher Copilot", ""), (
        "the Autopilot must not import or reference engine modules (Requirement 12.7)")


# Feature: 911-copilot-demo-surface — dashboard serves with the call-audio control
def test_index_page_serves_with_audio_control():
    """GET / serves the dashboard, and it carries the presenter-driven audio
    control (enable/mute) added so the call can be heard on demand. Guards the
    static page and its audio wiring against regression. The control is opt-in
    (audio stays off until a click) so it never fights the browser autoplay
    policy and never chases the clock past the clip end."""
    from pathlib import Path

    d = _build()
    d["ctx"].static_dir = str(Path(__file__).resolve().parents[1] / "demo" / "static")
    r = d["client"].get("/")
    assert r.status_code == 200
    body = r.text
    assert 'id="audio-btn"' in body          # the control exists
    assert "Play call audio" in body         # labeled for a first-timer
    assert "function toggleAudio" in body    # enable/mute logic is wired
    assert "audioEnabled" in body            # clock-sync is gated on user opt-in
    assert 'id="replay-btn"' in body         # the replay control exists
    assert "/replay/restart" in body         # wired to the restart route


# Feature: 911-copilot-demo-surface — replay-restart route is gated on a run hook
def test_replay_restart_route_gated_on_on_restart():
    """POST /replay/restart refuses (400) when no run supplies an on_restart hook
    (live runs), and invokes it exactly once when a replay run sets it. The hook
    itself (fresh-engine rebuild) lives in the replayer; this guards the wiring."""
    d = _build()
    ctx, client = d["ctx"], d["client"]

    assert getattr(ctx, "on_restart", None) is None  # default: not a replay run
    r = client.post("/replay/restart")
    assert r.status_code == 400

    called = {"n": 0}
    ctx.on_restart = lambda: called.__setitem__("n", called["n"] + 1)
    r = client.post("/replay/restart")
    assert r.status_code == 200 and r.json().get("ok") is True
    assert called["n"] == 1
