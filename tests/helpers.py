"""Shared test helpers."""

from __future__ import annotations

from datetime import datetime, timezone

from copilot.models import FieldDescriptor, RequiredFieldSet

EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


def make_field_set(
    incident_type: str = "medical",
    fields: list[tuple[str, int | None, bool]] | None = None,
) -> RequiredFieldSet:
    """fields: list of (field_id, dispatch_priority, alphanumeric_bearing)."""
    if fields is None:
        fields = [
            ("location", 1, False),
            ("street_name", 2, False),
            ("apartment", 3, True),
            ("victim_count", 4, False),
            ("callback", None, True),
        ]
    descriptors = tuple(
        FieldDescriptor(
            field_id=fid,
            display_name=fid.replace("_", " ").title(),
            dispatch_priority=pri,
            alphanumeric_bearing=alpha,
            normalization_profile="default",
        )
        for fid, pri, alpha in fields
    )
    return RequiredFieldSet(incident_type=incident_type, descriptors=descriptors)
