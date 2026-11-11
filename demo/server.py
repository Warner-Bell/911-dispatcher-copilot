"""Server: FastAPI localhost surface + the confirm-to-write path (Requirement 8, 13).

`make_app(ctx)` builds the FastAPI app; the runner binds it with
`uvicorn.Config(app, host="127.0.0.1", port=...)` and serves it inside its own
event loop (task 5.1). The browser never computes call state: it rebuilds from
`GET /events` then streams `WS /ws`, and every mutation goes back through a POST
route that calls the ENGINE's `DispatcherUI.confirm` -> `CADWriter.write`. The
demo adds NO write path of its own (Design principle 3).

The un-bypassable read-back gate lives in `ui.confirm` (it raises
`ConfirmationRefused` for a non-writable / read-back-pending / unknown
candidate); this server never second-guesses it and never stores a Confirmation
for reuse (a retry mints a fresh one; the engine raises `CADWriteError` on a
consumed one). The 0.8 s CAD ack and the 5 s write timeout both run on the AUDIO
clock (Mock_CAD ticks on `clock.on_tick`; `check_timeouts` sweeps pending
attempts on the same hook) so replay at any speed keeps their relative order.

Requirements: 8.1-8.20, 13.1-13.5, 16.5, 16.6
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse

from copilot.cad.writer import CADWriteError
from copilot.state.open_fields import open_field_list
from copilot.ui.dispatcher_ui import ConfirmationRefused

# Engine ReadBackOutcome literals are hyphenated (models.py). The dashboard
# buttons and the Autopilot post the outcome; we normalize `_`->`-` so both the
# UI form ("caller_confirmed") and the engine form ("caller-confirmed") land.
_READBACK_OUTCOMES = frozenset({"caller-confirmed", "caller-corrected"})
_ACTORS = frozenset({"HUMAN", "SIMULATED"})  # RECORDED is a replay-only label
CAD_TIMEOUT_S = 5.0


@dataclass
class ServerContext:
    """Everything the routes touch. Constructed by the runner (or a test) after
    the engine is assembled. Holds no state the engine does not already own
    except the pending-write bookkeeping needed to resolve each attempt exactly
    once and the confirm counter surfaced in the `end` event."""

    cp: Any  # assembled Copilot (cp.ui, cp.cad, cp.store)
    bus: Any  # EventBus (.publish, .subscribe)
    recorder: Any  # Recorder (.buffer)
    mock_cad: Any  # MockCAD (.schedule, .arm_failure, .set_on_answer)
    clock: Any  # AudioClock (.now, .audio_pos_s, .on_tick)
    audio_path: str
    required: Any  # RequiredFieldSet
    dispatch_priority: dict
    static_dir: Path
    confirms: int = 0
    # attempt_id -> {"confirmation_id", "field", "value", "done": bool}
    _pending: dict = field(default_factory=dict)
    # set by the replayer; POST /replay/restart triggers a fresh re-drive (the
    # gate re-arms). None for live runs (a consumed AWS stream can't be re-run).
    on_restart: Any = None

    # --- engine seams ------------------------------------------------------

    def _emit_open_fields(self) -> None:
        states = self.cp.store.snapshot()
        open_list = open_field_list(
            self.required, states, self.dispatch_priority, self.cp.cad.has_failed_write
        )
        self.bus.publish("open_fields", list(open_list))

    def _emit_cad_write(self, attempt) -> None:
        self.bus.publish("cad_write", {
            "attempt_id": attempt.attempt_id,
            "confirmation_id": attempt.confirmation_id,
            "field": attempt.field_id,
            "value": attempt.value,
            "outcome": attempt.outcome,
        })

    def on_cad_answer(self, attempt_id: str, ok: bool) -> None:
        """Mock_CAD answered (on the audio clock). Resolve the attempt once."""
        rec = self._pending.get(attempt_id)
        if rec is None or rec["done"]:
            return
        attempt, _report = self.cp.cad.on_response(attempt_id, ok, self.clock.now())
        rec["done"] = True
        self._emit_cad_write(attempt)
        self._emit_open_fields()

    def check_timeouts(self, _audio_pos_s: float) -> None:
        """Clock-tick sweep: any pending attempt past 5 s of audio -> failed
        (the engine's `on_timeout` enforces the 5 s; we only feed it the clock)."""
        if not self._pending:
            return
        now = self.clock.now()
        for attempt_id, rec in list(self._pending.items()):
            if rec["done"]:
                continue
            attempt, _report = self.cp.cad.on_timeout(attempt_id, now)
            if attempt.outcome != "pending":
                rec["done"] = True
                self._emit_cad_write(attempt)
                self._emit_open_fields()

    def wire(self) -> None:
        """Attach the CAD answer handler and the timeout sweep to the clock.
        Idempotent-safe to call once per run (the runner calls it)."""
        self.mock_cad.set_on_answer(self.on_cad_answer)
        self.clock.on_tick.append(self.check_timeouts)

    def has_pending_writes(self) -> bool:
        """True while any write attempt is still `pending` (unanswered, untimed-out)."""
        return any(not rec["done"] for rec in self._pending.values())

    # --- candidate re-emit (after a read-back opens the gate) --------------

    def _candidate_payload(self, cand, presentation) -> dict:
        pres = None
        if presentation is not None:
            pres = {
                "field_id": presentation.field_id,
                "classification": presentation.classification,
                "covering_confidences": list(presentation.covering_confidences),
                "source_text": presentation.source_text,
                "readings": list(presentation.readings),
                "read_back_pending": presentation.read_back_pending,
            }
        return {
            "candidate_id": cand.candidate_id,
            "turn_id": cand.turn_id,
            "field": cand.field_id,
            "classification": cand.classification,
            "value": cand.value,
            "readings": list(cand.readings),
            "conf": list(cand.covering_confidences),
            "cites": list(cand.citing_item_ids),
            "read_back_required": cand.read_back_required,
            "writable": cand.writable,
            "presentation": pres,
        }


def make_app(ctx: ServerContext) -> FastAPI:
    app = FastAPI()

    @app.get("/")
    async def index():
        return FileResponse(Path(ctx.static_dir) / "index.html")

    @app.get("/audio")
    async def audio():
        # a replay whose audio file is gone (temp scenario WAV, moved clip) still
        # serves the board; only the <audio> element gets a 404
        if not ctx.audio_path or not Path(ctx.audio_path).exists():
            return JSONResponse(status_code=404, content={"error": "no audio file for this run"})
        return FileResponse(ctx.audio_path)

    @app.get("/events")
    async def events():
        return JSONResponse([
            {"t": ev.t, "kind": ev.kind, "payload": ev.payload}
            if hasattr(ev, "kind") else ev
            for ev in ctx.recorder.buffer
        ])

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        alive = True

        def forward(ev) -> None:
            if not alive:
                return
            loop.call_soon_threadsafe(
                queue.put_nowait, {"t": ev.t, "kind": ev.kind, "payload": ev.payload}
            )

        ctx.bus.subscribe(forward)
        try:
            while True:
                item = await queue.get()
                await websocket.send_json(item)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            alive = False

    @app.post("/readback")
    async def readback(request: Request):
        body = await request.json()
        candidate_id = body.get("candidate_id")
        outcome = str(body.get("outcome", "")).replace("_", "-")
        actor = body.get("actor", "HUMAN")
        if outcome not in _READBACK_OUTCOMES:
            return JSONResponse(status_code=400, content={
                "error": f"outcome must be one of {sorted(_READBACK_OUTCOMES)}"})
        if actor not in _ACTORS:
            return JSONResponse(status_code=400, content={
                "error": f"actor must be one of {sorted(_ACTORS)}"})
        cand = ctx.cp.ui.presented_candidates.get(candidate_id)
        if cand is None:
            return JSONResponse(status_code=404, content={
                "error": f"no presented candidate {candidate_id!r}"})
        ctx.cp.ui.record_read_back(candidate_id, outcome)
        ctx.bus.publish("readback", {
            "candidate_id": candidate_id, "outcome": outcome, "actor": actor})
        # re-emit the candidate with its recomputed writable so the board and the
        # Autopilot see the gate open (task 5.2)
        updated = ctx.cp.ui.presented_candidates.get(candidate_id)
        pres = ctx.cp.ui.present_candidate(updated)
        ctx.bus.publish("candidate", ctx._candidate_payload(updated, pres))
        return {"ok": True}

    @app.post("/confirm")
    async def confirm(request: Request):
        body = await request.json()
        candidate_id = body.get("candidate_id")
        actor = body.get("actor", "HUMAN")
        name = body.get("name") or "presenter"
        if actor not in _ACTORS:
            return JSONResponse(status_code=400, content={
                "error": f"actor must be one of {sorted(_ACTORS)}"})
        cand = ctx.cp.ui.presented_candidates.get(candidate_id)
        if cand is None:
            ctx.bus.publish("refused", {
                "candidate_id": candidate_id,
                "reason": "no presented candidate (fail-closed)"})
            return JSONResponse(status_code=409, content={"refused": "no presented candidate"})
        dispatcher_id = f"presenter:{name}" if actor == "HUMAN" else "simulated"
        now = ctx.clock.now()
        try:
            conf = ctx.cp.ui.confirm(
                candidate_id, dispatcher_id, cand.value, cand.field_id, now, uuid.uuid4().hex)
        except ConfirmationRefused as exc:
            ctx.bus.publish("refused", {"candidate_id": candidate_id, "reason": str(exc)})
            return JSONResponse(status_code=409, content={"refused": str(exc)})
        try:
            attempt = ctx.cp.cad.write(conf, now)
        except CADWriteError as exc:
            # cannot happen by construction (fresh confirmation), but never swallow
            ctx.bus.publish("refused", {
                "candidate_id": candidate_id, "reason": "consumed-confirmation"})
            return JSONResponse(status_code=409, content={"refused": str(exc)})
        ctx.confirms += 1
        ctx.bus.publish("confirm", {
            "candidate_id": candidate_id,
            "confirmation_id": conf.confirmation_id, "actor": actor})
        ctx._pending[attempt.attempt_id] = {
            "confirmation_id": conf.confirmation_id,
            "field": conf.field_id, "value": conf.value, "done": False}
        ctx._emit_cad_write(attempt)  # outcome: pending
        ctx.mock_cad.schedule(attempt.attempt_id)  # answers on the audio clock
        return {"ok": True, "attempt_id": attempt.attempt_id,
                "confirmation_id": conf.confirmation_id}

    @app.post("/reject")
    async def reject(request: Request):
        body = await request.json()
        candidate_id = body.get("candidate_id")
        actor = body.get("actor", "HUMAN")
        if actor not in _ACTORS:
            return JSONResponse(status_code=400, content={
                "error": f"actor must be one of {sorted(_ACTORS)}"})
        ctx.bus.publish("reject", {"candidate_id": candidate_id, "actor": actor})
        return {"ok": True}

    @app.post("/cad/fail-next")
    async def cad_fail_next():
        ctx.mock_cad.arm_failure()
        return {"ok": True}

    @app.post("/replay/restart")
    async def replay_restart():
        # replay-only: the replayer sets ctx.on_restart to rebuild the engine
        # fresh (the gate re-arms) and re-drive the recording from the top. Live
        # runs leave it None (a consumed Transcribe/Bedrock stream can't re-run).
        if getattr(ctx, "on_restart", None) is None:
            return JSONResponse(status_code=400,
                                content={"error": "restart is only available for a replay run"})
        ctx.on_restart()
        return {"ok": True}

    return app
