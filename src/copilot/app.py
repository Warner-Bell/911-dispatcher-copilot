"""Application wiring: assemble the full Turn loop (Req 12.1 support).

Assembles Ingest, Delta_Accumulator, Prompt_Builder, CallStateModel,
Response_Reader, Gap_Tracker, Coordinator, Dispatcher_UI, CAD_Writer,
Async_Lane, and the TurnOrchestrator into the runnable loop object returned to
the caller. The field-tracking-only degradation path is
reachable when Transcribe fails to open or the Veto_Threshold is invalid, so the
Dispatcher never loses the field display (Req 1.11, 5.10, 10.5).

The live AWS clients (Transcribe streaming, Bedrock ConverseStream, durable
store) are INJECTED as callables/objects, so this module has no boto3 dependency
and the whole loop is testable against fakes. Section 12 integration/smoke tests
supply the live clients.

Requirements: 1.11, 2.1, 5.10, 10.5, 11.7
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

from .async_lane import AsyncLane
from .cad.writer import CADWriter
from .config import Config, load_config, load_config_from_file
from .coordinator import Coordinator
from .model_io.call_state_model import CallStateModel, StreamClient
from .model_io.delta import DeltaAccumulator
from .model_io.prompt_builder import CachedPrefix, DEFAULT_GRAMMAR_SPEC, build_prefix
from .model_io.response_reader import ResponseReader
from .phraseology.screen import ProhibitedScreen
from .state.gap_tracker import GapTracker
from .state.required_fields import IncidentCatalog, derive_required_set
from .state.store import CallStateStore
from .turn import TurnOrchestrator
from .ui.dispatcher_ui import DispatcherUI


@dataclass
class Copilot:
    config: Config
    store: CallStateStore
    gap_tracker: GapTracker
    delta: DeltaAccumulator
    model: CallStateModel
    prefix: CachedPrefix
    reader: ResponseReader
    ui: DispatcherUI
    cad: CADWriter
    async_lane: AsyncLane
    field_tracking_only: bool
    # The canonical runnable loop, assembled from the components above and the
    # config retention bound. Components remain exposed for tests/alternate
    # drivers; orchestrator is the ready one for an integrator. In
    # field-tracking-only mode the driver should not run turns (no write path).
    orchestrator: TurnOrchestrator


def _resolve_config(config: Config | None, config_path: str | Path | None) -> Config:
    """Resolve the Config to build with, preserving the injection seam.

    Precedence: an explicitly injected ``config`` wins (tests/fakes rely on this
    seam and are unchanged). Otherwise, if a ``config_path`` is given, load it via
    the fail-safe file loader (missing/malformed -> total fallback, veto threshold
    fail-closed). If neither is given, fall back to all-defaults load_config({}),
    which yields a fail-closed veto_threshold (None) -> field-tracking-only.
    """
    if config is not None:
        return config
    if config_path is not None:
        return load_config_from_file(config_path)
    return load_config({})


def build_copilot(
    *,
    config: Config | None = None,
    config_path: str | Path | None = None,
    catalog: IncidentCatalog,
    incident_type: str | None,
    stream_client: StreamClient,
    now: datetime,
    all_incident_field_vocab: dict[str, list[str]],
    grammar_spec: str = DEFAULT_GRAMMAR_SPEC,
    transcribe_open_ok: bool = True,
) -> Copilot:
    """Assemble the loop. Degrades to field-tracking-only when Transcribe cannot
    open OR the Veto_Threshold is invalid (config.veto_threshold is None).

    Config source (the injection seam is preserved): pass ``config`` directly
    (tests/fakes), OR pass ``config_path`` to load a PSAP JSON file via the
    fail-safe loader, OR pass neither for all-defaults (fail-closed).
    """
    config = _resolve_config(config, config_path)
    required = derive_required_set(catalog, incident_type, config.default_incident_type)
    store = CallStateStore(required, now)
    gap_tracker = GapTracker(store)
    delta = DeltaAccumulator()
    model = CallStateModel(stream_client, config.model_id)
    prefix = build_prefix(
        all_incident_field_vocab=all_incident_field_vocab,
        veto_threshold=config.veto_threshold,
        deflection_window_s=config.deflection_window_s,
        grammar_spec=grammar_spec,
    )
    reader = ResponseReader(screen=ProhibitedScreen(config.prohibited_patterns or None))
    ui = DispatcherUI()
    async_lane = AsyncLane()
    cad = CADWriter(async_submit=async_lane.submit)

    # degradation triggers: Transcribe cannot open, or fail-closed veto threshold
    field_tracking_only = (not transcribe_open_ok) or (config.veto_threshold is None)

    # the canonical runnable loop, with the config retention bound wired in so a
    # PSAP's tuned cap (or the default) flows automatically, not by caller discipline
    orchestrator = TurnOrchestrator(
        store, gap_tracker, delta, model, prefix, reader,
        async_submit=async_lane.submit,
        retention_max_items=config.unmapped_context_max_items,
        retention_max_chars=config.unmapped_context_max_chars,
        required=required,
        dispatch_priority=config.dispatch_priority,
    )

    return Copilot(
        config=config, store=store, gap_tracker=gap_tracker, delta=delta,
        model=model, prefix=prefix, reader=reader, ui=ui, cad=cad,
        async_lane=async_lane, field_tracking_only=field_tracking_only,
        orchestrator=orchestrator,
    )


def build_copilot_live(
    *,
    config: Config | None = None,
    config_path: str | Path | None = None,
    catalog: IncidentCatalog,
    incident_type: str | None,
    now: datetime,
    all_incident_field_vocab: dict[str, list[str]],
    region: str = "us-east-1",
    grammar_spec: str = DEFAULT_GRAMMAR_SPEC,
    transcribe_open_ok: bool = True,
) -> Copilot:
    """Assemble the loop with the LIVE Bedrock ConverseStream client wired into
    the ``stream_client`` seam. Identical to ``build_copilot`` except the model
    boundary calls real Bedrock (Amazon Nova Micro by config default) instead of
    a fake. The Transcribe streaming leg is driven separately by the Ingest layer
    (see ``live_clients.transcribe_*``); this factory owns the inference seam.

    Config source mirrors ``build_copilot``: inject ``config`` (seam preserved),
    or pass ``config_path`` for a PSAP JSON file, or neither for all-defaults.

    boto3 is imported lazily inside ``live_clients`` so importing ``app`` stays
    boto3-free and the host-side suite is unaffected.
    """
    from .live_clients import make_bedrock_stream_client

    stream_client = make_bedrock_stream_client(region)
    return build_copilot(
        config=config,
        config_path=config_path,
        catalog=catalog,
        incident_type=incident_type,
        stream_client=stream_client,
        now=now,
        all_incident_field_vocab=all_incident_field_vocab,
        grammar_spec=grammar_spec,
        transcribe_open_ok=transcribe_open_ok,
    )
