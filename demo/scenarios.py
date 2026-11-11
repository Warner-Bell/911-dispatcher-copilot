"""Scenario_Adapter: run a Polly seeded-defect scenario through the live surface.

Loads `<engine root>/tests/scenarios_911.py` by explicit absolute path with
`importlib` (Requirement 15.1), erroring with the expected path when it is absent
(Requirement 15.2) and never modifying it (Requirement 15.6). Synthesizes the
dispatcher and caller lanes with `live_clients.synth_pcm` and combines them with
`live_clients.build_stereo` (Requirement 15.3), writes the stereo PCM to a WAV,
and starts the Demo_Runner on it as if `--audio` had named it (Requirement 15.4)
with `provenance: "SYNTHETIC"` and `layout: "stereo"` (Requirement 15.5). The
scenario's own `FieldDescriptor`s are the catalog: they are written to a temp
catalog JSON so they flow through the validated Catalog_Loader like any other.

WAV placement: a `tempfile` by default (the spec's temp WAV). When `--record PATH`
is supplied the WAV is parked beside the recording as `PATH.wav`, so the
recording stays replayable from the pair alone (Requirement 19.5; the Replayer
looks for a same-stem audio sibling when the recorded `clip` is gone).

Requirements: 1.2, 15.1-15.6, 8.3
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import wave
from pathlib import Path
from types import ModuleType

_ENGINE_ROOT = Path(__file__).resolve().parents[1]
SCENARIOS_PATH = _ENGINE_ROOT / "tests" / "scenarios_911.py"
SR = 16000


class ScenarioError(Exception):
    """The scenario library is absent or the id is unknown."""


def load_scenarios(path: str | Path = SCENARIOS_PATH) -> ModuleType:
    """Import `tests/scenarios_911.py` by absolute path (Requirement 15.1). Names
    the expected path when it is missing (Requirement 15.2)."""
    p = Path(path)
    if not p.exists():
        raise ScenarioError(f"scenario library not found at {p}")
    spec = importlib.util.spec_from_file_location("demo_scenarios_911", p)
    if spec is None or spec.loader is None:
        raise ScenarioError(f"could not build an import spec for {p}")
    module = importlib.util.module_from_spec(spec)
    # dataclasses with `from __future__ import annotations` resolve the module
    # through sys.modules during class creation; register before executing
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(spec.name, None)
        raise
    return module


def by_id(scenario_id: str, path: str | Path = SCENARIOS_PATH):
    """The `Scenario` for `scenario_id`; the error lists the known ids."""
    module = load_scenarios(path)
    try:
        return module.by_id(scenario_id)
    except KeyError as exc:
        known = ", ".join(s.scenario_id for s in module.SCENARIOS)
        raise ScenarioError(f"unknown scenario {scenario_id!r}; known: {known}") from exc


def synthesize_stereo(scenario, *, region: str) -> bytes:
    """Dispatcher lane (ch_0, L) and caller lane (ch_1, R) via Polly.

    When the scenario carries ordered `turns`, synthesize each turn separately and
    lay them sequentially with `build_stereo_turns` so the two lanes never overlap
    and the call runs long enough to narrate live. Otherwise fall back to the
    two-block `build_stereo` (delay 1.2 s, no bleed) the engine's live scenario
    test uses (Requirement 15.3)."""
    from copilot import live_clients as lc  # lazy: pulls boto3 only on this path

    seq = scenario.turn_sequence
    if seq:
        voices = (scenario.disp_voice, scenario.caller_voice)
        turns_pcm = [
            (ch, lc.synth_pcm(text, voices[ch], region=region)) for ch, text in seq
        ]
        return lc.build_stereo_turns(turns_pcm, gap_s=0.4)

    disp = lc.synth_pcm(scenario.dispatcher_text, scenario.disp_voice, region=region)
    caller = lc.synth_pcm(scenario.caller_text, scenario.caller_voice, region=region)
    return lc.build_stereo(disp, caller, delay_s=1.2, bleed=0.0)


def write_wav(pcm: bytes, path: str | Path, *, channels: int = 2, rate: int = SR) -> None:
    """Signed-16 LE PCM -> WAV (stdlib only)."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)


def write_catalog(scenario, path: str | Path) -> None:
    """The scenario's FieldDescriptors as a Catalog JSON (Requirement 14 shape)."""
    doc = {
        "incident_type": scenario.incident_type,
        "fields": [
            {
                "field_id": d.field_id,
                "display_name": d.display_name,
                "dispatch_priority": d.dispatch_priority,
                "alphanumeric_bearing": d.alphanumeric_bearing,
                "normalization_profile": d.normalization_profile,
            }
            for d in scenario.fields
        ],
    }
    Path(path).write_text(json.dumps(doc, indent=2), encoding="utf-8")


def _wav_destination(args) -> Path:
    record = getattr(args, "record", None)
    if record:
        dest = Path(record).with_suffix(".wav")
        dest.parent.mkdir(parents=True, exist_ok=True)
        return dest
    fh = tempfile.NamedTemporaryFile(prefix="demo-scenario-", suffix=".wav", delete=False)
    fh.close()
    return Path(fh.name)


async def run_scenario(args, serve: bool = True) -> dict:
    """Synthesize `args.scenario` and hand off to `run_live` (Requirement 15.4)."""
    scenario = by_id(args.scenario)
    region = getattr(args, "region", "us-east-1")

    wav_path = _wav_destination(args)
    write_wav(synthesize_stereo(scenario, region=region), wav_path, channels=2)

    cat_fh = tempfile.NamedTemporaryFile(
        prefix="demo-scenario-catalog-", suffix=".json", delete=False, mode="w")
    cat_fh.close()
    write_catalog(scenario, cat_fh.name)

    # present the synthesized WAV to the runner as if --audio had named it
    args.audio = str(wav_path)
    args.catalog = cat_fh.name
    args.incident = scenario.incident_type
    args.layout = "stereo"  # Requirement 15.5
    args.provenance = "SYNTHETIC"  # Requirement 15.5
    args.start = None
    args.end = None

    from . import runner  # lazy: keeps this module importable without AWS deps

    return await runner.run_live(args, serve=serve)
