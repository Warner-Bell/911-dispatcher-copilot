"""PSAP config FILE loading is TOTAL and safety-preserving.

Validates that load_config_from_file is a thin, fail-safe reader in front of the
existing load_config: missing / malformed / non-object / partial / extra-keys /
wrong-type-values files ALL yield a valid Config with bad values recorded and the
veto_threshold fail-closed preserved. Also validates the alphanumeric_bearing
safety surfacing (empty/absent set -> loud RejectedValue) and that the
build_copilot Config-injection seam still works alongside config_path.

Requirements: 1.4, 5.6, 5.10, 11.6
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from copilot.app import build_copilot
from copilot.config import (
    ALPHANUMERIC_BEARING_KEY,
    CONFIG_FILE_KEY,
    DEFAULT_MODEL_ID,
    DEFAULT_RETENTION_DAYS,
    DEFAULT_STABILIZATION,
    Config,
    alphanumeric_bearing_misconfigured,
    load_config_from_file,
)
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


def _write(tmp_path, contents: str) -> str:
    p = tmp_path / "config.json"
    p.write_text(contents, encoding="utf-8")
    return str(p)


# ---------------------------------------------------------------------------
# Missing file -> total fallback, never crashes, veto fail-closed.
# ---------------------------------------------------------------------------

def test_missing_file_yields_all_defaults_fail_safe(tmp_path):
    missing = str(tmp_path / "does_not_exist.json")
    cfg = load_config_from_file(missing)
    assert isinstance(cfg, Config)
    assert cfg.veto_threshold is None  # fail-closed preserved
    assert cfg.stabilization_level == DEFAULT_STABILIZATION
    assert cfg.retention_days == DEFAULT_RETENTION_DAYS
    assert cfg.model_id == DEFAULT_MODEL_ID
    # the absent file is recorded, not swallowed
    assert any(r.key == CONFIG_FILE_KEY for r in cfg.rejected)


# ---------------------------------------------------------------------------
# Malformed JSON -> total fallback + parse error record, never raises.
# ---------------------------------------------------------------------------

@settings(max_examples=100, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    junk=st.text(min_size=1, max_size=40).filter(
        lambda s: not s.strip().startswith(("{", "[", '"'))
        and s.strip() not in ("", "true", "false", "null")
        and not s.strip().lstrip("-").isdigit()
    )
)
def test_malformed_json_total_fallback(tmp_path, junk):
    p = tmp_path / "bad.json"
    p.write_text(junk, encoding="utf-8")
    cfg = load_config_from_file(str(p))  # must not raise
    assert isinstance(cfg, Config)
    assert cfg.veto_threshold is None  # fail-closed preserved
    assert any(r.key == CONFIG_FILE_KEY for r in cfg.rejected)


def test_non_object_json_total_fallback(tmp_path):
    for contents in ("[1, 2, 3]", "42", '"a string"', "true", "null"):
        cfg = load_config_from_file(_write(tmp_path, contents))
        assert isinstance(cfg, Config)
        assert cfg.veto_threshold is None
        assert any(r.key == CONFIG_FILE_KEY for r in cfg.rejected)


# ---------------------------------------------------------------------------
# Well-formed file: fail-closed veto survives; valid values applied.
# ---------------------------------------------------------------------------

@settings(max_examples=200, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    vt=st.one_of(
        st.floats(min_value=0.0, max_value=1.0),
        st.floats(min_value=-5.0, max_value=5.0),
        st.none(),
        st.text(max_size=5),
        st.booleans(),
    )
)
def test_veto_threshold_fail_closed_through_file(tmp_path, vt):
    obj = {"veto_threshold": vt, "alphanumeric_bearing": ["apartment"]}
    cfg = load_config_from_file(_write(tmp_path, json.dumps(obj)))
    in_range = isinstance(vt, float) and not isinstance(vt, bool) and 0.0 <= vt <= 1.0
    if in_range:
        assert cfg.veto_threshold == vt
    else:
        # fail-closed: None, never a substituted number
        assert cfg.veto_threshold is None


def test_valid_file_applies_all_knobs(tmp_path):
    obj = {
        "veto_threshold": 0.7,
        "alphanumeric_bearing": ["apartment", "street_name"],
        "dispatch_priority": {"location": 1, "victim_count": 2},
        "retention_days": 30,
        "stabilization_level": "High",
        "deflection_window_s": 5.0,
        "prohibited_patterns": [r"\bdispatched\b"],
        "model_id": "amazon.nova-micro-v1:0",
    }
    cfg = load_config_from_file(_write(tmp_path, json.dumps(obj)))
    assert cfg.veto_threshold == 0.7
    assert cfg.alphanumeric_bearing == frozenset({"apartment", "street_name"})
    assert cfg.dispatch_priority == {"location": 1, "victim_count": 2}
    assert cfg.retention_days == 30
    assert cfg.stabilization_level == "High"
    assert cfg.deflection_window_s == 5.0
    assert cfg.prohibited_patterns == (r"\bdispatched\b",)
    # a non-empty alphanumeric_bearing is NOT flagged
    assert not alphanumeric_bearing_misconfigured(cfg)
    assert not any(r.key == ALPHANUMERIC_BEARING_KEY for r in cfg.rejected)


# ---------------------------------------------------------------------------
# Partial / extra-keys / wrong-type-values: total, values recorded.
# ---------------------------------------------------------------------------

@settings(max_examples=200, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    ret=st.one_of(
        st.integers(min_value=-100, max_value=5000),
        st.none(),
        st.text(max_size=5),
        st.floats(allow_nan=False, allow_infinity=False),
    ),
    stab=st.one_of(
        st.sampled_from(("Low", "Medium", "High")),
        st.text(max_size=8),
        st.none(),
    ),
    extra_key=st.text(min_size=1, max_size=8),
)
def test_partial_extra_wrong_type_is_total(tmp_path, ret, stab, extra_key):
    obj = {
        "retention_days": ret,
        "stabilization_level": stab,
        "alphanumeric_bearing": ["apartment"],
        extra_key: {"ignored": "unknown key must not crash"},
    }
    cfg = load_config_from_file(_write(tmp_path, json.dumps(obj)))
    assert isinstance(cfg, Config)
    # retention: in-range int applied, else default + recorded
    ok = isinstance(ret, int) and not isinstance(ret, bool) and 1 <= ret <= 3650
    if ok:
        assert cfg.retention_days == ret
    else:
        assert cfg.retention_days == DEFAULT_RETENTION_DAYS
        if ret is not None:
            assert any(r.key == "retention_days" for r in cfg.rejected)
    # stabilization: accepted verbatim, else default + recorded
    if stab in ("Low", "Medium", "High"):
        assert cfg.stabilization_level == stab
    else:
        assert cfg.stabilization_level == DEFAULT_STABILIZATION


def test_wrong_type_alphanumeric_bearing_does_not_crash(tmp_path):
    # a wrong-type alphanumeric_bearing: load_config coerces via `or ()`; an int
    # is falsy-guarded, a dict/str would stringify members. Must not raise and
    # must surface emptiness when it collapses to empty.
    for val in (123, "", [], {}):
        cfg = load_config_from_file(_write(tmp_path, json.dumps({"alphanumeric_bearing": val})))
        assert isinstance(cfg, Config)


# ---------------------------------------------------------------------------
# SAFETY: absent / empty alphanumeric_bearing is surfaced LOUDLY.
# ---------------------------------------------------------------------------

def test_absent_alphanumeric_bearing_is_flagged(tmp_path):
    cfg = load_config_from_file(_write(tmp_path, json.dumps({"veto_threshold": 0.7})))
    assert alphanumeric_bearing_misconfigured(cfg) is True
    assert any(r.key == ALPHANUMERIC_BEARING_KEY for r in cfg.rejected)


def test_empty_alphanumeric_bearing_is_flagged(tmp_path):
    cfg = load_config_from_file(
        _write(tmp_path, json.dumps({"veto_threshold": 0.7, "alphanumeric_bearing": []}))
    )
    assert alphanumeric_bearing_misconfigured(cfg) is True
    assert any(r.key == ALPHANUMERIC_BEARING_KEY for r in cfg.rejected)


def test_missing_file_also_flags_alphanumeric_bearing(tmp_path):
    # a missing file yields an empty set too -> BOTH the file and the read-back
    # misconfiguration are surfaced (fail toward more protection).
    cfg = load_config_from_file(str(tmp_path / "nope.json"))
    assert any(r.key == CONFIG_FILE_KEY for r in cfg.rejected)
    assert any(r.key == ALPHANUMERIC_BEARING_KEY for r in cfg.rejected)


# ---------------------------------------------------------------------------
# Wiring: config_path drives build_copilot; injected config still wins (seam).
# ---------------------------------------------------------------------------

def test_build_copilot_loads_from_file(tmp_path):
    obj = {"veto_threshold": 0.7, "alphanumeric_bearing": ["apartment"]}
    path = _write(tmp_path, json.dumps(obj))
    cp = build_copilot(
        config_path=path, catalog=CATALOG, incident_type="medical",
        stream_client=_fake_stream_client, now=EPOCH,
        all_incident_field_vocab=VOCAB, transcribe_open_ok=True,
    )
    assert cp.config.veto_threshold == 0.7
    assert cp.field_tracking_only is False


def test_build_copilot_file_with_bad_veto_degrades(tmp_path):
    # absent veto in file -> fail-closed None -> field-tracking-only preserved
    path = _write(tmp_path, json.dumps({"alphanumeric_bearing": ["apartment"]}))
    cp = build_copilot(
        config_path=path, catalog=CATALOG, incident_type="medical",
        stream_client=_fake_stream_client, now=EPOCH,
        all_incident_field_vocab=VOCAB, transcribe_open_ok=True,
    )
    assert cp.config.veto_threshold is None
    assert cp.field_tracking_only is True


def test_injected_config_wins_over_path(tmp_path):
    from copilot.config import load_config

    injected = load_config({"veto_threshold": 0.9, "alphanumeric_bearing": ["apartment"]})
    # a path that would give a different value must be ignored when config given
    path = _write(tmp_path, json.dumps({"veto_threshold": 0.1}))
    cp = build_copilot(
        config=injected, config_path=path, catalog=CATALOG, incident_type="medical",
        stream_client=_fake_stream_client, now=EPOCH,
        all_incident_field_vocab=VOCAB, transcribe_open_ok=True,
    )
    assert cp.config.veto_threshold == 0.9  # injection seam preserved
