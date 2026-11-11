"""Unit tests for the demo Catalog_Loader (Requirement 14).

Covers: the three shipped catalogs load; each missing or mistyped key is named
in the CatalogError; alphanumeric_bearing ids flow through to_config_raw into
load_config(...).alphanumeric_bearing.

Requirements: 14.1, 14.2, 14.3, 14.6, 14.7, 14.8, 14.9
"""

from __future__ import annotations

import json

import pytest

from copilot.config import load_config
from copilot.models import FieldDescriptor
from demo import catalogs


def test_three_shipped_catalogs_load():
    it_sf, sf = catalogs.load(catalogs.default_path("structure_fire"))
    it_ca, ca = catalogs.load(catalogs.default_path("cardiac_arrest"))
    it_bg, bg = catalogs.load(catalogs.default_path("burglary"))

    assert it_sf == "structure_fire"
    assert it_ca == "cardiac_arrest"
    assert it_bg == "burglary"
    assert [d.field_id for d in sf] == [
        "street_number", "street_name", "city", "callback_phone",
        "caller_name", "occupants_inside", "building_type",
    ]
    assert [d.field_id for d in ca] == [
        "street_number", "street_name", "callback_phone", "caller_name",
        "patient_age", "breathing", "aed_available",
    ]
    assert [d.field_id for d in bg] == ["street_name", "apartment"]
    # every descriptor is a real engine FieldDescriptor
    assert all(isinstance(d, FieldDescriptor) for d in (*sf, *ca, *bg))


def test_dispatch_priority_ascends_in_listed_order():
    _, sf = catalogs.load(catalogs.default_path("structure_fire"))
    priorities = [d.dispatch_priority for d in sf]
    assert priorities == sorted(priorities)
    assert priorities == [1, 2, 3, 4, 5, 6, 7]


def test_alphanumeric_bearing_flags_match_spec():
    _, sf = catalogs.load(catalogs.default_path("structure_fire"))
    alnum = {d.field_id for d in sf if d.alphanumeric_bearing}
    assert alnum == {"street_number", "callback_phone"}

    _, ca = catalogs.load(catalogs.default_path("cardiac_arrest"))
    assert {d.field_id for d in ca if d.alphanumeric_bearing} == {"street_number", "callback_phone"}

    _, bg = catalogs.load(catalogs.default_path("burglary"))
    assert {d.field_id for d in bg if d.alphanumeric_bearing} == {"apartment"}


def test_alphanumeric_bearing_flows_into_load_config(tmp_path):
    _, sf = catalogs.load(catalogs.default_path("structure_fire"))
    raw = catalogs.to_config_raw(sf, veto_threshold=0.7, incident_type="structure_fire")
    cfg = load_config(raw)
    assert cfg.alphanumeric_bearing == frozenset({"street_number", "callback_phone"})
    assert cfg.veto_threshold == 0.7
    assert cfg.default_incident_type == "structure_fire"


def test_vocab_shape():
    _, bg = catalogs.load(catalogs.default_path("burglary"))
    assert catalogs.vocab(bg, "burglary") == {"burglary": ["street_name", "apartment"]}


def _write(tmp_path, obj):
    p = tmp_path / "cat.json"
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


def test_missing_top_level_key_named(tmp_path):
    p = _write(tmp_path, {"fields": []})
    with pytest.raises(catalogs.CatalogError, match="incident_type"):
        catalogs.load(p)


def test_missing_fields_key_named(tmp_path):
    p = _write(tmp_path, {"incident_type": "x"})
    with pytest.raises(catalogs.CatalogError, match="fields"):
        catalogs.load(p)


def test_missing_per_field_key_named(tmp_path):
    p = _write(tmp_path, {
        "incident_type": "x",
        "fields": [{"field_id": "a", "display_name": "A", "dispatch_priority": 1,
                    "alphanumeric_bearing": True}],  # missing normalization_profile
    })
    with pytest.raises(catalogs.CatalogError, match="normalization_profile"):
        catalogs.load(p)


def test_mistyped_alphanumeric_bearing_named(tmp_path):
    p = _write(tmp_path, {
        "incident_type": "x",
        "fields": [{"field_id": "a", "display_name": "A", "dispatch_priority": 1,
                    "alphanumeric_bearing": "yes", "normalization_profile": "default"}],
    })
    with pytest.raises(catalogs.CatalogError, match="alphanumeric_bearing"):
        catalogs.load(p)


def test_wrong_normalization_profile_named(tmp_path):
    p = _write(tmp_path, {
        "incident_type": "x",
        "fields": [{"field_id": "a", "display_name": "A", "dispatch_priority": 1,
                    "alphanumeric_bearing": False, "normalization_profile": "custom"}],
    })
    with pytest.raises(catalogs.CatalogError, match="normalization_profile"):
        catalogs.load(p)


def test_mistyped_dispatch_priority_named(tmp_path):
    p = _write(tmp_path, {
        "incident_type": "x",
        "fields": [{"field_id": "a", "display_name": "A", "dispatch_priority": "1",
                    "alphanumeric_bearing": False, "normalization_profile": "default"}],
    })
    with pytest.raises(catalogs.CatalogError, match="dispatch_priority"):
        catalogs.load(p)


def test_null_dispatch_priority_allowed(tmp_path):
    p = _write(tmp_path, {
        "incident_type": "x",
        "fields": [{"field_id": "a", "display_name": "A", "dispatch_priority": None,
                    "alphanumeric_bearing": False, "normalization_profile": "default"}],
    })
    it, fields = catalogs.load(p)
    assert fields[0].dispatch_priority is None
