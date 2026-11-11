"""Replayer: re-emit a recorded run on the same bus, server, and page with no AWS.

`run_replay(args, serve)` reads a JSONL Recording, re-emits the recorded `start`
with `provenance: "REPLAY"` (Requirement 11.5), and then emits every Event at its
recorded `t / speed` (Requirement 11.1, 11.2). The audio clock is driven from the
recorded `clock` Events (Requirement 11.7) so the Mock_CAD 0.8 s ack and the 5 s
CAD timeout keep their live relative order at any speed (Requirement 13.5).

Engine objects are rebuilt from the Recording, never from AWS: every `final`
becomes a Transcript_Item via `build_item` (Requirement 11.8); every `candidate`
becomes a Field_Candidate via `build_candidate` using the `start` Event's
`veto_threshold` and `alphanumeric_bearing` (Requirement 11.9) and is run through
`ui.present_candidate` before it is shown (Requirement 11.10). The emitted
`candidate` payload is serialized from that rebuilt candidate, so `writable` on
screen is the replay-side gate's truth (the value the confirm controls act on),
not a stale recorded flag.

The confirm chain (`readback`, `confirm`, `refused`, `reject`, `cad_write`) is
suppressed by default (Requirement 11.12) or re-emitted with `actor: "RECORDED"`
(Requirement 11.13). When re-emitted, a recorded `readback` is also applied to
the replay `DispatcherUI` so the board and the gate agree (a recorded read-back
outcome is a recorded fact about the caller). Human controls hit the same
`make_app(ctx)` routes as live with the replay's `ui`, `cad`, and `MockCAD`
(Requirement 11.11); `open_fields` after a replay-time write is recomputed by the
Server from the most recent recorded `state`, the start catalog's priorities, and
the live Mock_CAD's failed-write set (Requirement 11.14).

Imports only `copilot.ingest.item_factory`, `copilot.extract.extractor`,
`copilot.ui.dispatcher_ui`, `copilot.cad.writer`, `copilot.state.open_fields`
(via the Server), and `copilot.models`. Nothing from `copilot.live_clients` or
`copilot.app` (Requirement 11.3, 11.4).

Requirements: 11.1-11.14, 13.5, 16.7
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from copilot.cad.writer import CADWriter
from copilot.extract.extractor import build_candidate
from copilot.ingest.item_factory import build_item
from copilot.models import FieldDescriptor, FieldState, RequiredFieldSet
from copilot.ui.dispatcher_ui import DispatcherUI

from . import server as server_mod
from .clock import AudioClock
from .events import EventBus
from .mock_cad import MockCAD
from .recorder import Recorder

# The whole confirm chain, so a recorded write can never appear on screen without
# its confirm (Design refinement 1; Requirement 11.12, 11.13).
CONFIRM_CHAIN = frozenset({"readback", "confirm", "refused", "reject", "cad_write"})

_AUDIO_SUFFIXES = (".wav", ".mp3", ".m4a", ".flac", ".ogg")


class ReplayError(Exception):
    """The Recording could not be replayed (missing file, no `start` first)."""


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read a Recording. Every line is `{"t", "kind", "payload"}`."""
    p = Path(path)
    if not p.exists():
        raise ReplayError(f"recording not found: {p}")
    events: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ReplayError(f"recording {p} line {n} is not valid JSON: {exc}") from exc
            for key in ("t", "kind", "payload"):
                if key not in ev:
                    raise ReplayError(f"recording {p} line {n} missing key {key!r}")
            events.append(ev)
    if not events or events[0]["kind"] != "start":
        raise ReplayError(f"recording {p} must begin with a `start` event")
    return events


def resolve_audio(clip: str | None, recording_path: str | Path) -> str | None:
    """The recorded run's audio for `GET /audio` (Requirement 11.6): the recorded
    `clip` path if it still exists, else an audio file beside the recording with
    the same stem (how the scenario adapter parks its WAV), else None."""
    if clip and Path(clip).exists():
        return clip
    rp = Path(recording_path)
    for suffix in _AUDIO_SUFFIXES:
        sibling = rp.with_suffix(suffix)
        if sibling.exists():
            return str(sibling)
    return None


class _ReplayStore:
    """Stands in for the engine CallStateStore: a total map over the start
    catalog's fields, populated from the most recent recorded `state` Event
    (Requirement 11.14). `open_field_list` indexes every required field, so
    absent fields read `never-asked`."""

    def __init__(self, required: RequiredFieldSet, session_epoch: datetime) -> None:
        self._required = required
        self._epoch = session_epoch
        self.last_state: dict[str, str] = {}

    def snapshot(self) -> dict[str, FieldState]:
        return {
            d.field_id: FieldState(
                d.field_id, self.last_state.get(d.field_id, "never-asked"), (), self._epoch,
            )
            for d in self._required.descriptors
        }


class _ReplayCopilot:
    """The slice of `Copilot` the Server touches: `ui`, `cad`, `store`."""

    def __init__(self, required: RequiredFieldSet, session_epoch: datetime) -> None:
        self.ui = DispatcherUI()
        self.cad = CADWriter()
        self.store = _ReplayStore(required, session_epoch)


class _Buffer:
    """Recorder stand-in when replay is not itself being recorded: keeps the
    in-memory buffer `GET /events` rebuilds from, writes nothing."""

    def __init__(self) -> None:
        self.buffer: list[dict] = []

    def subscribe_to(self, bus: EventBus) -> None:
        bus.subscribe(lambda ev: self.buffer.append(
            {"t": ev.t, "kind": ev.kind, "payload": ev.payload}))

    def close(self) -> None:  # symmetry with Recorder
        return None


def _descriptors(start_payload: dict) -> tuple[FieldDescriptor, ...]:
    fields = start_payload.get("catalog", {}).get("fields", [])
    return tuple(
        FieldDescriptor(
            field_id=f["field_id"],
            display_name=f["display_name"],
            dispatch_priority=f["dispatch_priority"],
            alphanumeric_bearing=bool(f["alphanumeric_bearing"]),
            normalization_profile=f.get("normalization_profile", "default"),
        )
        for f in fields
    )


def _rebuild_candidate(payload: dict, items: dict, veto_threshold, alnum: frozenset[str]):
    """Field_Candidate from a recorded `candidate` payload (Requirement 11.9)."""
    pres = payload.get("presentation") or {}
    source_text = pres.get("source_text")
    if source_text is None:
        source_text = payload.get("value")
    if source_text is None:
        source_text = "|".join(payload.get("readings") or [])
    covering = tuple(items[i] for i in payload.get("cites", []) if i in items)
    return build_candidate(
        candidate_id=payload["candidate_id"],
        field_id=payload["field"],
        turn_id=payload.get("turn_id", "replay"),
        source_channel="ch_1",
        source_text=source_text or "",
        covering_items=covering,
        veto_threshold=veto_threshold,
        field_alphanumeric_bearing=payload["field"] in alnum,
    )


async def run_replay(args, serve: bool = True) -> dict:
    """Replay `args.replay`. Returns the recorded `end` payload (or a synthesized
    one when the Recording has no `end`).

    When served, the dashboard's Replay button re-drives the recording on a
    freshly-rebuilt engine via `POST /replay/restart` — a fresh clock, bus,
    recorder buffer, Mock_CAD, and `DispatcherUI`/`CADWriter`, so the read-back
    gate re-arms (a confirmed candidate is single-use and cannot be re-driven on
    a reused engine)."""
    recording_path = args.replay
    events = read_jsonl(recording_path)
    speed = float(getattr(args, "speed", 1.0) or 1.0)
    if speed <= 0:
        raise ReplayError("--speed must be > 0")
    suppress = bool(getattr(args, "replay_suppress_confirms", True))

    start_payload = dict(events[0]["payload"])
    session_epoch = datetime.fromisoformat(start_payload["session_epoch"])
    fields = _descriptors(start_payload)
    incident_type = start_payload.get("incident_type") or start_payload.get(
        "catalog", {}).get("incident_type", "unknown")
    required = RequiredFieldSet(incident_type, fields)
    dispatch_priority = {
        d.field_id: d.dispatch_priority for d in fields if d.dispatch_priority is not None
    }
    cfg = start_payload.get("config", {})
    veto_threshold = cfg.get("veto_threshold")
    alnum = frozenset(cfg.get("alphanumeric_bearing", []))
    ack_delay = getattr(args, "cad_ack_delay", 0.8)
    record_path = getattr(args, "record", None)
    audio_path = resolve_audio(start_payload.get("clip"), recording_path)
    want_autopilot = bool(getattr(args, "autopilot", False))
    port = getattr(args, "port", 8765)
    loop = asyncio.get_running_loop()

    def build_engine(*, record: bool):
        """Fresh clock/bus/recorder/mock_cad/engine for one run. On a restart the
        recorder is an in-memory buffer only (the file recording belongs to the
        first run)."""
        clock = AudioClock(session_epoch)
        bus = EventBus()
        recorder = Recorder(record_path) if (record and record_path) else _Buffer()
        recorder.subscribe_to(bus)
        mock_cad = MockCAD(clock, ack_delay_s=ack_delay)
        cp = _ReplayCopilot(required, session_epoch)
        return clock, bus, recorder, mock_cad, cp

    clock, bus, recorder, mock_cad, cp = build_engine(record=True)
    server_ctx = server_mod.ServerContext(
        cp=cp, bus=bus, recorder=recorder, mock_cad=mock_cad, clock=clock,
        audio_path=audio_path or "", required=required,
        dispatch_priority=dispatch_priority,
        static_dir=Path(__file__).parent / "static",
    )
    server_ctx.wire()

    async def drive(ctx, autopilot) -> dict:
        """Re-emit every recorded Event on `ctx.bus`, paced by `t / speed`, through
        `ctx`'s fresh engine. Returns the recorded (or synthesized) `end` payload."""
        items: dict[str, Any] = {}
        end_payload: dict | None = None
        t_origin = events[0]["t"]
        t0 = loop.time()
        for ev in sorted(events, key=lambda e: e["t"]):
            target = t0 + (ev["t"] - t_origin) / speed
            delay = target - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            kind = ev["kind"]
            payload = ev["payload"]
            if isinstance(payload, dict):
                payload = dict(payload)  # `open_fields` is a list; leave it as recorded

            if kind == "start":
                payload["provenance"] = "REPLAY"  # Requirement 11.5
                payload["headless"] = not serve
                # the badge reflects THIS run's simulated dispatcher, not the recorded one
                payload["autopilot"] = autopilot is not None
            elif kind == "clock":
                # drives now(), the Mock_CAD, and the timeout sweep (Requirement 11.7)
                ctx.clock.set_pos(float(payload["audio_pos_s"]))
            elif kind == "final":
                item = build_item(
                    item_id=payload["item_id"], text=payload["text"],
                    raw_channel=payload.get("lane"), raw_confidence=payload.get("min_conf"),
                    start_s=float(payload.get("start_s", 0.0)),
                    end_s=float(payload.get("end_s", 0.0)),
                    session_epoch=session_epoch, stabilized_partial=False,
                    mono=(payload.get("attribution") == "diarization-derived"),
                )
                items[item.item_id] = item
            elif kind == "candidate":
                cand = _rebuild_candidate(payload, items, veto_threshold, alnum)
                prior = ctx.cp.ui.presented_candidates.get(cand.candidate_id)
                if prior is not None and prior.read_back_outcome is not None:
                    # a replay-time (or applied recorded) read-back survives a re-emit
                    cand = replace(cand, read_back_outcome=prior.read_back_outcome)
                pres = ctx.cp.ui.present_candidate(cand)  # Requirement 11.10
                payload = ctx._candidate_payload(cand, pres)
            elif kind == "state":
                ctx.cp.store.last_state = {k: str(v) for k, v in payload.items()}
            elif kind in CONFIRM_CHAIN:
                if suppress:
                    continue  # Requirement 11.12
                payload["actor"] = "RECORDED"  # Requirement 11.13
                if kind == "readback":
                    cid = payload.get("candidate_id")
                    outcome = str(payload.get("outcome", "")).replace("_", "-")
                    if cid in ctx.cp.ui.presented_candidates and outcome in (
                            "caller-confirmed", "caller-corrected"):
                        ctx.cp.ui.record_read_back(cid, outcome)  # type: ignore[arg-type]
            elif kind == "end":
                end_payload = payload

            ctx.bus.publish(kind, payload)

        if end_payload is None:
            end_payload = {"finals": sum(1 for e in events if e["kind"] == "final"),
                           "turns": sum(1 for e in events if e["kind"] == "turn"),
                           "candidates": sum(1 for e in events if e["kind"] == "candidate"),
                           "confirms": ctx.confirms, "error": "recording has no end event"}
            ctx.bus.publish("end", end_payload)
        ctx.recorder.close()
        return end_payload

    def make_autopilot(ctx):
        if not (serve and want_autopilot):
            return None
        from .autopilot import Autopilot, http_poster
        return Autopilot(ctx.bus, http_poster(f"http://127.0.0.1:{port}", loop))

    async def run_cycle(ctx) -> None:
        """One served run: drive the recording, then keep the clock advancing in
        real time (so a post-end confirm still acks / times out on screen and the
        Autopilot sees time move, Requirement 13.5). Cancelled on restart."""
        autopilot = make_autopilot(ctx)
        await drive(ctx, autopilot)
        ctx.clock.on_tick.append(lambda pos: ctx.bus.publish("clock", {"audio_pos_s": round(pos, 3)}))
        while True:
            await asyncio.sleep(0.1)
            ctx.clock.set_pos(ctx.clock.audio_pos_s + 0.1)

    current_task: "asyncio.Task | None" = None

    def do_restart() -> None:
        """Rebuild the engine fresh (the gate re-arms) and re-drive from the top.
        Swaps the ServerContext's fields in place so the same routes act on the
        new engine; the client reloads to reconnect its WebSocket to the new bus."""
        nonlocal current_task
        if current_task is not None:
            current_task.cancel()
        clock2, bus2, recorder2, mock_cad2, cp2 = build_engine(record=False)
        server_ctx.clock = clock2
        server_ctx.bus = bus2
        server_ctx.recorder = recorder2
        server_ctx.mock_cad = mock_cad2
        server_ctx.cp = cp2
        server_ctx.confirms = 0
        server_ctx._pending = {}
        server_ctx.wire()  # re-attach CAD answer + timeout sweep to the fresh clock/mock_cad
        current_task = loop.create_task(run_cycle(server_ctx))

    if not serve:
        return await drive(server_ctx, None)

    import uvicorn

    server_ctx.on_restart = do_restart
    app = server_mod.make_app(server_ctx)
    uv_config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server_task = loop.create_task(uvicorn.Server(uv_config).serve())
    # Do not auto-play on boot. Emit only the recorded `start` so the board
    # renders its idle ready-state (fields never-asked, REPLAY badge); the
    # presenter starts the call with the Replay-call button, which POSTs
    # /replay/restart -> do_restart() and drives the recording from the top.
    _boot_start = dict(events[0]["payload"])
    _boot_start["provenance"] = "REPLAY"
    _boot_start["headless"] = False
    _boot_start["autopilot"] = False
    server_ctx.bus.publish("start", _boot_start)
    current_task = None
    try:
        await server_task
    except (asyncio.CancelledError, KeyboardInterrupt):
        pass
    finally:
        if current_task is not None:
            current_task.cancel()
    return {"finals": sum(1 for e in events if e["kind"] == "final"),
            "turns": sum(1 for e in events if e["kind"] == "turn"),
            "candidates": sum(1 for e in events if e["kind"] == "candidate"),
            "confirms": server_ctx.confirms, "error": None}
