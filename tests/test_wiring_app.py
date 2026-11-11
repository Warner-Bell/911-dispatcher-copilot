"""App wiring test (task 12.1) — host-side, against fakes.

Covers the assembly of the full loop and the field-tracking-only degradation
path (Reqs 1.11, 5.10, 10.5). No live AWS.
"""

from datetime import datetime, timezone

from copilot.app import build_copilot
from copilot.config import load_config
from copilot.models import FieldDescriptor

EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)

CATALOG = {
    "medical": (
        FieldDescriptor("location", "Location", 1, False, "default"),
        FieldDescriptor("victim_count", "Victim Count", 2, False, "default"),
    ),
}
VOCAB = {"medical": ["location", "victim_count"]}


def _fake_stream_client(prefix, variable, model_id):
    yield ""


def test_app_assembles_full_loop():
    cfg = load_config({"veto_threshold": 0.7})
    cp = build_copilot(
        config=cfg, catalog=CATALOG, incident_type="medical",
        stream_client=_fake_stream_client, now=EPOCH,
        all_incident_field_vocab=VOCAB, transcribe_open_ok=True,
    )
    # all components wired
    assert cp.store.field_ids() == ("location", "victim_count")
    assert cp.field_tracking_only is False
    # prefix carries the full vocabulary and is hashed
    assert cp.prefix.digest
    assert "location" in cp.prefix.text


def test_degrades_when_transcribe_cannot_open():
    cfg = load_config({"veto_threshold": 0.7})
    cp = build_copilot(
        config=cfg, catalog=CATALOG, incident_type="medical",
        stream_client=_fake_stream_client, now=EPOCH,
        all_incident_field_vocab=VOCAB, transcribe_open_ok=False,
    )
    assert cp.field_tracking_only is True
    # field display still available: store holds every field at never-asked
    for fid in cp.store.field_ids():
        assert cp.store.get(fid).state == "never-asked"


def test_orchestrator_assembled_with_config_bound():
    from copilot.turn import TurnOrchestrator

    cfg = load_config({"veto_threshold": 0.7, "unmapped_context_max_items": 7})
    cp = build_copilot(
        config=cfg, catalog=CATALOG, incident_type="medical",
        stream_client=_fake_stream_client, now=EPOCH,
        all_incident_field_vocab=VOCAB, transcribe_open_ok=True,
    )
    # build_copilot now returns the canonical runnable loop, built from the SAME
    # components it exposes (not a parallel copy)
    assert isinstance(cp.orchestrator, TurnOrchestrator)
    assert cp.orchestrator._store is cp.store
    assert cp.orchestrator._gt is cp.gap_tracker
    # the PSAP config retention bound flowed through automatically (no caller discipline)
    assert cp.orchestrator.retention_bound == (7, None)
    assert cp.orchestrator.retained_unmapped_count == 0


def test_degrades_when_veto_threshold_invalid():
    # absent veto threshold -> fail-closed None -> field-tracking-only
    cfg = load_config({})  # no veto_threshold
    assert cfg.veto_threshold is None
    cp = build_copilot(
        config=cfg, catalog=CATALOG, incident_type="medical",
        stream_client=_fake_stream_client, now=EPOCH,
        all_incident_field_vocab=VOCAB, transcribe_open_ok=True,
    )
    assert cp.field_tracking_only is True
