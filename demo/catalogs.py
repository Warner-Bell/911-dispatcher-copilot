"""Catalog_Loader: read a Catalog JSON, validate it, convert to engine config.

A Catalog is a JSON file describing one incident type's fields (Requirement 14).
`load(path)` validates the top-level and per-field keys with an error naming the
offending key before any AWS client is created (Requirement 14.1, 14.2, 14.3),
and returns `(incident_type, tuple[FieldDescriptor, ...])`. The remaining helpers
convert a loaded field tuple into the pieces `build_copilot_live` needs:
`to_config_raw` (the raw dict for `load_config`, Requirement 14.6), `vocab`
(`all_incident_field_vocab`, Requirement 14.5), and `default_path` (the shipped
catalog for an incident type, Requirement 14.10).

Requirements: 14.1, 14.2, 14.3, 14.4, 14.5, 14.6, 14.10
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from copilot.models import FieldDescriptor

_CATALOG_DIR = Path(__file__).parent / "catalogs"

# Required top-level keys (Requirement 14.1) and per-field keys (Requirement 14.2).
_TOP_KEYS = ("incident_type", "fields")
_FIELD_KEYS = (
    "field_id",
    "display_name",
    "dispatch_priority",
    "alphanumeric_bearing",
    "normalization_profile",
)


class CatalogError(Exception):
    """A Catalog failed validation. The message names the offending key so the
    loader can exit before any AWS client is created (Requirement 14.3)."""


def load(path: str | Path) -> tuple[str, tuple[FieldDescriptor, ...]]:
    """Validate a Catalog JSON file and return `(incident_type, descriptors)`.

    Raises `CatalogError` naming the offending key on any structural violation.
    """
    p = Path(path)
    try:
        raw: Any = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CatalogError(f"catalog file not found: {p}") from exc
    except (json.JSONDecodeError, ValueError) as exc:
        raise CatalogError(f"catalog {p} is not valid JSON: {exc}") from exc

    if not isinstance(raw, dict):
        raise CatalogError(f"catalog {p} top-level must be an object, got {type(raw).__name__}")

    for key in _TOP_KEYS:
        if key not in raw:
            raise CatalogError(f"catalog {p} missing top-level key: {key!r}")
    incident_type = raw["incident_type"]
    if not isinstance(incident_type, str) or not incident_type:
        raise CatalogError(f"catalog {p} key 'incident_type' must be a non-empty string")
    fields_raw = raw["fields"]
    if not isinstance(fields_raw, list) or not fields_raw:
        raise CatalogError(f"catalog {p} key 'fields' must be a non-empty array")

    descriptors: list[FieldDescriptor] = []
    for i, f in enumerate(fields_raw):
        if not isinstance(f, dict):
            raise CatalogError(f"catalog {p} fields[{i}] must be an object")
        for key in _FIELD_KEYS:
            if key not in f:
                raise CatalogError(f"catalog {p} fields[{i}] missing key: {key!r}")
        fid = f["field_id"]
        if not isinstance(fid, str) or not fid:
            raise CatalogError(f"catalog {p} fields[{i}] key 'field_id' must be a non-empty string")
        display_name = f["display_name"]
        if not isinstance(display_name, str) or not display_name:
            raise CatalogError(f"catalog {p} field {fid!r} key 'display_name' must be a non-empty string")
        priority = f["dispatch_priority"]
        if priority is not None and (not isinstance(priority, int) or isinstance(priority, bool)):
            raise CatalogError(
                f"catalog {p} field {fid!r} key 'dispatch_priority' must be an integer or null"
            )
        alnum = f["alphanumeric_bearing"]
        if not isinstance(alnum, bool):
            raise CatalogError(f"catalog {p} field {fid!r} key 'alphanumeric_bearing' must be a boolean")
        norm = f["normalization_profile"]
        if norm != "default":
            raise CatalogError(
                f"catalog {p} field {fid!r} key 'normalization_profile' must equal 'default', got {norm!r}"
            )
        descriptors.append(
            FieldDescriptor(
                field_id=fid,
                display_name=display_name,
                dispatch_priority=priority,
                alphanumeric_bearing=alnum,
                normalization_profile=norm,
            )
        )
    return incident_type, tuple(descriptors)


def default_path(incident_type: str) -> Path:
    """The shipped Catalog path for `incident_type` (Requirement 14.10)."""
    p = _CATALOG_DIR / f"{incident_type}.json"
    if not p.exists():
        raise CatalogError(f"no shipped catalog for incident type {incident_type!r} at {p}")
    return p


def to_config_raw(
    fields: tuple[FieldDescriptor, ...],
    veto_threshold: float | None,
    *,
    incident_type: str | None = None,
) -> dict[str, Any]:
    """The raw dict for `load_config` (Requirement 14.6): the veto threshold, the
    alphanumeric-bearing field ids, and the default incident type. Field-keyed
    read-back is driven by `alphanumeric_bearing`, so it must flow through."""
    raw: dict[str, Any] = {
        "veto_threshold": veto_threshold,
        "alphanumeric_bearing": [d.field_id for d in fields if d.alphanumeric_bearing],
    }
    if incident_type is not None:
        raw["default_incident_type"] = incident_type
    return raw


def vocab(fields: tuple[FieldDescriptor, ...], incident_type: str) -> dict[str, list[str]]:
    """`all_incident_field_vocab` as `{incident_type: [field_id, ...]}`
    (Requirement 14.5)."""
    return {incident_type: [d.field_id for d in fields]}
