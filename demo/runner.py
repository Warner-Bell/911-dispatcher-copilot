"""Demo_Runner: live mode. Owns the clock, paces audio, feeds the engine, schedules Turns.

`run_live(args, serve)` decodes audio, assembles the engine once, emits `start`,
streams PCM through the seam-1 `_drive` (partials -> `partial`, finals ->
`build_item` + `cp.delta.add` + `final` + Turn), coalesces Turns onto a
single-worker thread executor calling `drive_turn(now=clock.now(),
proposal_builder=build_proposals)` with `known_item_ids` omitted, and emits
`end`. Every `now` handed to the engine comes from `AudioClock.now()`
(Requirement 4.8); `datetime.now()` is used only to capture `session_epoch` (the
wall time of the first frame) and never handed to the engine.

Requirements: 4.5-4.13, 5.1-5.9, 6.1-6.9, 2.8, 2.9, 16.3, 16.4
"""

from __future__ import annotations

import asyncio
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from copilot import live_clients as lc
from copilot.app import build_copilot_live
from copilot.config import load_config
from copilot.ingest.item_factory import build_item
from copilot.state.proposals import build_proposals

from . import audio as demo_audio
from . import bridge as demo_bridge
from . import catalogs as demo_catalogs
from .clock import AudioClock
from .coalesce import TurnCoalescer
from .events import EventBus
from .mock_cad import MockCAD
from .recorder import Recorder, default_recording_path
from . import server as server_mod


def _resolve_catalog(args):
    """Load the Catalog: --catalog PATH if given, else the shipped one for --incident."""
    if getattr(args, "catalog", None):
        path = args.catalog
    else:
        path = demo_catalogs.default_path(args.incident)
    incident_type, fields = demo_catalogs.load(path)
    return incident_type, fields


class _RunState:
    """Mutable per-run state shared between the consumer and the Turn worker."""

    def __init__(self):
        self.items_by_id: dict = {}
        self.asked: set[str] = set()
        self.turn_seq = 0
        self.finals = 0
        self.turns = 0
        self.candidates = 0
        self.confirms = 0
        self.mono_first_speaker: str | None = None
        # Which diarization speaker label ("0"/"1") is the dispatcher. Bound once
        # from a role signal (agency greeting / call-taker question), then held
        # stable for the call. None until a dispatcher signal is seen.
        self.mono_dispatcher_speaker: str | None = None


# High-precision call-taker phrasings. A distressed caller does not open with the
# agency greeting or ask these; matching one is strong evidence the speaker is the
# dispatcher. Kept deliberately narrow to avoid binding the caller as dispatcher.
import re as _re

_DISPATCHER_SIGNALS = _re.compile(
    r"\b9-?1-?1\b"                       # agency greeting: "911", "9-1-1"
    r"|address of the emergency"
    r"|what(?:'s| is) (?:the|your)\b"    # "what's the address", "what is your name"
    r"|how old (?:is|are)\b"
    r"|tell me (?:the|exactly|what|your)\b"
    r"|are you (?:right by|with|at|there)\b",
    _re.IGNORECASE,
)


def _is_dispatcher_utterance(text: str | None) -> bool:
    """True when the text carries a call-taker role signal (Req 1.7: Dispatcher
    speech belongs on ch_0). Precision-biased: used only to BIND which diarized
    speaker is the dispatcher, so a false positive would mislane the whole call."""
    return bool(text) and _DISPATCHER_SIGNALS.search(text) is not None


def _lane_for_final(item: "lc.FinalItem", layout: str, state: _RunState) -> str:
    """Map a FinalItem to a lane.

    Stereo: from the Transcribe channel label (Req 1.5).
    Mono: attribute by diarization (Req 1.8). The dispatcher belongs on ch_0 and
    the caller on ch_1 by ROLE (Req 1.7, 1.10), not by arrival order. We bind the
    dispatcher's diarization speaker label from the first call-taker role signal
    (greeting / question) and hold it stable, because diarization labels are
    arbitrary but internally consistent within a call. Until a role signal is
    seen we fall back to the legacy first-speaker heuristic so behaviour never
    regresses. Limitation: finals emitted before the first role signal keep their
    fallback lane; the interleave case (two speakers in one final) is separate."""
    if layout == "stereo":
        if item.channel_id in ("ch_0", "ch_1"):
            return item.channel_id
        # channel-identification returns "0"/"1" or "ch_0"/"ch_1" depending on SDK;
        # normalize a trailing digit
        return "ch_1" if str(item.channel_id).endswith("1") else "ch_0"
    # mono/diarized
    spk = item.speaker
    # Bind the dispatcher speaker once, from a role signal.
    if state.mono_dispatcher_speaker is None and spk is not None \
            and _is_dispatcher_utterance(item.transcript):
        state.mono_dispatcher_speaker = spk
    if state.mono_dispatcher_speaker is not None:
        return "ch_0" if spk == state.mono_dispatcher_speaker else "ch_1"
    # Fallback (no role signal yet): legacy first-speaker -> ch_0.
    if state.mono_first_speaker is None and spk is not None:
        state.mono_first_speaker = spk
    return "ch_0" if spk == state.mono_first_speaker else "ch_1"


async def run_live(args, serve: bool = True) -> dict:
    """Run live mode. Returns the `end` payload. When `serve` is False (headless)
    no Server is started (Requirement 1.6)."""
    incident_type, fields = _resolve_catalog(args)
    alnum = frozenset(d.field_id for d in fields if d.alphanumeric_bearing)
    region = getattr(args, "region", "us-east-1")

    # decode + layout (Requirement 4.1-4.4)
    layout = getattr(args, "layout", "auto")
    start = getattr(args, "start", None)
    end = getattr(args, "end", None)
    if layout == "auto":
        stereo_pcm = demo_audio.decode(args.audio, start, end, channels=2)
        layout = demo_audio.detect_layout(stereo_pcm)
        pcm = stereo_pcm if layout == "stereo" else demo_audio.decode(args.audio, start, end, channels=1)
    elif layout == "stereo":
        pcm = demo_audio.decode(args.audio, start, end, channels=2)
    else:  # mono
        pcm = demo_audio.decode(args.audio, start, end, channels=1)

    # assemble the engine once (Requirement 4 assemble step)
    session_epoch = datetime.now(timezone.utc)  # wall time of the run; base for now()
    clock = AudioClock(session_epoch)
    cfg_raw = demo_catalogs.to_config_raw(fields, veto_threshold=0.7, incident_type=incident_type)
    if getattr(args, "model", None):
        cfg_raw["model_id"] = args.model  # demo-only model override (--model)
    cfg = load_config(cfg_raw)
    catalog = {incident_type: fields}
    # SETUP HEARTBEAT (Req 4 assemble step): build_copilot_live constructs the live
    # Bedrock boto3 client, whose one-time botocore model-load can take ~20 s on a
    # slow filesystem (e.g. a WSL DrvFs / mounted-NTFS venv: ~2700 metadata stats).
    # The `start` Event is emitted AFTER this step by design (publishing `start`
    # resets the recording's t-origin, so the recorded/replayed timeline must not
    # include setup), which means the run is otherwise SILENT during this window.
    # A run killed inside it shows an empty JSONL and reads as a hang. This
    # stderr-only heartbeat proves liveness during setup; it never touches the bus,
    # the Recording, the event timeline, or replay.
    print("[demo] assembling engine (opening live clients)...", file=sys.stderr, flush=True)
    _t_build = time.monotonic()
    cp = build_copilot_live(
        config=cfg, catalog=catalog, incident_type=incident_type,
        now=session_epoch, all_incident_field_vocab=demo_catalogs.vocab(fields, incident_type),
        region=region,
    )
    print(f"[demo] engine ready in {time.monotonic() - _t_build:.1f}s; streaming...",
          file=sys.stderr, flush=True)

    bus = EventBus()
    autopilot_on = bool(getattr(args, "autopilot", False))

    # recorder (always active in headless; the bus feeds it)
    record_path = getattr(args, "record", None) or default_recording_path(args.audio)
    recorder = Recorder(record_path)
    recorder.subscribe_to(bus)

    # mock CAD on the audio clock; clock events emitted on the same 500 ms hook
    mock_cad = MockCAD(clock, ack_delay_s=getattr(args, "cad_ack_delay", 0.8))
    clock.on_tick.append(lambda pos: bus.publish("clock", {"audio_pos_s": round(pos, 3)}))

    # provenance defaults to REAL for --audio; scenario adapter overrides to SYNTHETIC
    provenance = getattr(args, "provenance", "REAL")

    bus.publish("start", {
        "clip": args.audio,
        "provenance": provenance,
        "layout": layout,
        "incident_type": incident_type,
        "catalog": {
            "incident_type": incident_type,
            "fields": [
                {"field_id": d.field_id, "display_name": d.display_name,
                 "dispatch_priority": d.dispatch_priority,
                 "alphanumeric_bearing": d.alphanumeric_bearing,
                 "normalization_profile": d.normalization_profile}
                for d in fields
            ],
        },
        "config": {"veto_threshold": cfg.veto_threshold, "alphanumeric_bearing": sorted(alnum)},
        "region": region,
        "session_epoch": session_epoch.isoformat(),
        "headless": not serve,
        "autopilot": autopilot_on,
    })

    state = _RunState()
    # end.candidates counts DISTINCT emitted candidate events (what reached the
    # screen), not parsed CAND lines; the 4.9 checkpoint showed those diverge
    _seen_candidate_ids: set[str] = set()
    bus.subscribe(lambda ev: _seen_candidate_ids.add(ev.payload.get("candidate_id"))
                  if ev.kind == "candidate" else None)
    ctx = demo_bridge.BridgeContext(
        cp=cp, required=cp.orchestrator._required, alnum_fields=alnum,
        veto_threshold=cfg.veto_threshold, dispatch_priority=cfg.dispatch_priority,
        items_by_id=state.items_by_id, emit=bus.publish,
    )

    queue: asyncio.Queue = asyncio.Queue()
    executor = ThreadPoolExecutor(max_workers=1)
    loop = asyncio.get_running_loop()
    coalescer = TurnCoalescer()

    # Server surface: the confirm-to-write path and the CAD-answer / timeout
    # sweep both run through this context on the audio clock. `wire()` attaches
    # the Mock_CAD answer handler and the 5 s timeout sweep to `clock.on_tick`.
    # In headless (`serve=False`) no uvicorn is started, so the offline runner
    # tests exercise the same wiring without a live server (Requirement 1.6).
    server_ctx = server_mod.ServerContext(
        cp=cp, bus=bus, recorder=recorder, mock_cad=mock_cad, clock=clock,
        audio_path=args.audio, required=cp.orchestrator._required,
        dispatch_priority=cfg.dispatch_priority,
        static_dir=Path(__file__).parent / "static",
    )
    server_ctx.wire()
    uv_server = None
    server_task = None
    autopilot = None
    if serve:
        import uvicorn

        app = server_mod.make_app(server_ctx)
        port = getattr(args, "port", 8765)
        uv_config = uvicorn.Config(
            app, host="127.0.0.1", port=port,
            log_level="warning",
        )
        uv_server = uvicorn.Server(uv_config)
        server_task = loop.create_task(uv_server.serve())
        if autopilot_on:
            # Requirement 12: acts only over HTTP against this server; the entry
            # point rejects --autopilot with --headless (nothing to post to)
            from .autopilot import Autopilot, http_poster

            autopilot = Autopilot(bus, http_poster(f"http://127.0.0.1:{port}", loop))

    def on_frame(sent: int) -> None:
        clock.advance(1)  # one 100 ms frame; fires clock ticks on 500 ms boundaries

    async def run_turn_once() -> None:
        state.turn_seq += 1
        turn_id = f"t{state.turn_seq}"
        now = clock.now()
        t_start = loop.time()
        try:
            outcome = await loop.run_in_executor(
                executor,
                lambda: cp.orchestrator.drive_turn(
                    now=now,
                    proposal_builder=lambda o: build_proposals(o, state.asked),
                ),
            )
        except Exception as exc:  # noqa: BLE001
            # A raised Turn (e.g. a bounded Bedrock read timeout mid-stream) must
            # still release the coalescer, or the post-stream drain loop
            # (`while coalescer.in_flight or coalescer.pending`) spins forever and
            # the run never emits `end`.
            # Treated as FAULTED: the watermark does not advance, mirroring an
            # in-band FAULTED outcome.
            print(f"[demo] turn {turn_id} raised: {type(exc).__name__}: {exc}",
                  file=sys.stderr, flush=True)
            if coalescer.on_complete(faulted=True):
                await run_turn_once()
            return
        latency_ms = (loop.time() - t_start) * 1000.0
        from copilot.turn import TurnResult
        if outcome.result is TurnResult.NO_TRIGGER:
            # nothing to do; treat as a completed (non-faulted) coalescing step
            if coalescer.on_complete(faulted=False):
                await run_turn_once()
            return
        state.turns += 1
        demo_bridge.present(outcome, ctx, turn_id=turn_id, latency_ms=round(latency_ms, 1))
        faulted = outcome.result is TurnResult.FAULTED
        if coalescer.on_complete(faulted=faulted):
            await run_turn_once()

    def schedule_turn(item) -> None:
        if coalescer.on_final(item):
            loop.create_task(run_turn_once())

    async def consume() -> None:
        while True:
            obj = await queue.get()
            if obj is _SENTINEL:
                queue.task_done()
                break
            if isinstance(obj, lc.DisplayPartial):
                lane = None
                if obj.channel_id in ("ch_0", "ch_1"):
                    lane = obj.channel_id
                bus.publish("partial", {"lane": lane, "speaker": obj.speaker, "text": obj.transcript})
            elif isinstance(obj, lc.FinalItem):
                lane = _lane_for_final(obj, layout, state)
                item_id = uuid.uuid4().hex
                item = build_item(
                    item_id=item_id, text=obj.transcript, raw_channel=lane,
                    raw_confidence=obj.min_confidence, start_s=obj.start_s, end_s=obj.end_s,
                    session_epoch=session_epoch, stabilized_partial=False,
                    mono=(layout == "mono"),
                    diarization_caveat=(cfg.diarization_caveat if layout == "mono" else None),
                )
                state.items_by_id[item_id] = item
                cp.delta.add(item)  # only FinalItems reach the engine (Req 2.9, 5.6)
                state.finals += 1
                bus.publish("final", {
                    "item_id": item_id, "lane": lane, "speaker": obj.speaker,
                    "text": obj.transcript, "min_conf": obj.min_confidence,
                    "item_confidences": list(obj.item_confidences),
                    "attribution": item.attribution, "start_s": obj.start_s, "end_s": obj.end_s,
                })
                schedule_turn(item)  # Req 6.1
            queue.task_done()

    # stream open kwargs by layout
    consumer = loop.create_task(consume())
    error_text: str | None = None
    # Bound the transcribe await. `--end` trims the PCM
    # but does not force the Transcribe output stream to close: if the service
    # never signals end-of-stream, `_drive`'s `handle_events()` awaits forever,
    # no `end` event fires, and a --headless run hangs with an empty recording.
    # Budget = real-time feed (write_chunks paces one 100 ms frame per 100 ms of
    # wall time, so feed ~= clip length) + the settle-tail window + a
    # network/flush cushion. On timeout, cancel the stream, record the reason,
    # and fall through to drain + emit `end` so the run terminates bounded.
    _bytes_per_s = lc.SR * (2 if layout == "stereo" else 1) * 2
    _clip_s = len(pcm) / _bytes_per_s if _bytes_per_s else 0.0
    stream_budget_s = _clip_s + SETTLE_TAIL_MAX_S + 30.0
    try:
        if layout == "stereo":
            _stream = lc.transcribe_stereo_channel_id(
                pcm, region=region, on_result=queue.put_nowait, on_frame=on_frame,
            )
        else:
            _stream = lc.transcribe_mono_diarized(
                pcm, region=region, on_result=queue.put_nowait, on_frame=on_frame,
            )
        await asyncio.wait_for(_stream, timeout=stream_budget_s)
    except asyncio.TimeoutError:
        error_text = (
            f"transcribe stream did not close within {stream_budget_s:.0f}s "
            f"(clip {_clip_s:.0f}s + {SETTLE_TAIL_MAX_S:.0f}s settle + 30s cushion); "
            "forced close"
        )
    except Exception as exc:  # noqa: BLE001 - surfaced in the end event (Req 4.11)
        error_text = f"{type(exc).__name__}: {exc}"

    # drain the queue, then let any in-flight/pending Turn finish
    await queue.put(_SENTINEL)
    await consumer
    while coalescer.in_flight or coalescer.pending:
        await asyncio.sleep(0.01)

    # Post-stream settle tail (served runs). Once the stream ends no frames are
    # sent, so `audio_pos_s` freezes and with it every audio-clock timer: the
    # Mock_CAD ack, the 5 s write timeout, and the Autopilot's read-back /
    # confirm delays. A candidate that lands on the LAST Turn (the payoff beat of
    # a short scenario) would then never resolve. Advance the clock at real-time
    # pace until that pending work settles, bounded, and only then emit `end`, so
    # a hands-free run records its confirms and writes.
    if serve:
        await _settle_tail(clock, server_ctx, mock_cad, autopilot, max_audio_s=SETTLE_TAIL_MAX_S)

    end_payload = {
        "finals": state.finals, "turns": state.turns,
        "candidates": len(_seen_candidate_ids), "confirms": server_ctx.confirms,
        "error": error_text,
    }
    bus.publish("end", end_payload)  # Req 4.10, 4.11, 16.4
    recorder.close()  # Req 4.12
    executor.shutdown(wait=True)
    if serve and server_task is not None:
        # keep the dashboard reachable until Ctrl-C (interactive use); headless
        # returns immediately (Requirement 1.6, 4.10). The clock keeps advancing
        # in real time so a presenter's post-end confirm still acks on screen.
        ticker = loop.create_task(_tick_forever(clock))
        try:
            await server_task
        except (asyncio.CancelledError, KeyboardInterrupt):
            pass
        finally:
            ticker.cancel()
    return end_payload


SETTLE_TAIL_MAX_S = 30.0  # audio-clock seconds; covers 15 s read-back fallback + 3 s + ack


async def _settle_tail(clock, server_ctx, mock_cad, autopilot, *, max_audio_s: float) -> None:
    """Advance the audio clock one frame per 100 ms of wall time while any
    audio-clock-scheduled work is outstanding, up to `max_audio_s`."""
    start_pos = clock.audio_pos_s

    def outstanding() -> bool:
        return (
            server_ctx.has_pending_writes()
            or mock_cad.pending
            or (autopilot is not None and autopilot.pending)
        )

    while outstanding() and (clock.audio_pos_s - start_pos) < max_audio_s:
        await asyncio.sleep(0.1)
        clock.advance(1)


async def _tick_forever(clock) -> None:
    """Real-time clock advance after `end` for the served dashboard."""
    while True:
        await asyncio.sleep(0.1)
        clock.advance(1)


_SENTINEL = object()
