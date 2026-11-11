"""Scenario_Adapter: offline checks (Requirement 15.1, 15.2, 15.6, 14 shape).

No Polly, no Transcribe: only the library loader, the id lookup, the catalog
projection, and the WAV writer. The live hand-off is exercised by the guarded
`tests/test_demo_live.py`.
"""

from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path

import pytest

from demo import catalogs as demo_catalogs
from demo import scenarios as sc

ENGINE_TESTS = Path(__file__).parent


def test_loads_library_by_explicit_path_and_leaves_it_unmodified():
    before = hashlib.sha256(sc.SCENARIOS_PATH.read_bytes()).hexdigest()
    module = sc.load_scenarios()
    assert sc.SCENARIOS_PATH == ENGINE_TESTS / "scenarios_911.py"
    assert module.SCENARIOS and all(s.scenario_id for s in module.SCENARIOS)
    after = hashlib.sha256(sc.SCENARIOS_PATH.read_bytes()).hexdigest()
    assert before == after  # Requirement 15.6


def test_missing_library_names_the_expected_path(tmp_path):
    missing = tmp_path / "nowhere" / "scenarios_911.py"
    with pytest.raises(sc.ScenarioError) as exc:
        sc.load_scenarios(missing)
    assert str(missing) in str(exc.value)  # Requirement 15.2


def test_unknown_id_lists_known_ids():
    with pytest.raises(sc.ScenarioError) as exc:
        sc.by_id("not_a_scenario")
    assert "burglary_apartment_6B" in str(exc.value)


def test_scenario_catalog_round_trips_through_the_catalog_loader(tmp_path):
    scenario = sc.by_id("burglary_apartment_6B")
    path = tmp_path / "cat.json"
    sc.write_catalog(scenario, path)
    incident_type, fields = demo_catalogs.load(path)
    assert incident_type == scenario.incident_type
    assert tuple(f.field_id for f in fields) == tuple(f.field_id for f in scenario.fields)
    assert any(f.alphanumeric_bearing for f in fields)  # the field under test
    assert json.loads(path.read_text())["fields"][0]["normalization_profile"] == "default"


def test_write_wav_is_16k_stereo_s16(tmp_path):
    pcm = bytes(4 * 1600)  # 0.1 s of stereo silence
    out = tmp_path / "x.wav"
    sc.write_wav(pcm, out, channels=2)
    with wave.open(str(out), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (2, 2, 16000)
        assert w.getnframes() == 1600
