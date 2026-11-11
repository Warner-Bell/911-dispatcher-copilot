"""Required_Field_Set derivation.

Derived from the incident type in effect, or the configured default incident
type where none has been determined, independent of transcript content and
independent of whether any Transcript_Item has arrived (Req 3.1). Re-derivation
on incident-type change is delegated to CallStateStore.rederive (Req 3.12).

Requirements: 3.1, 3.12
"""

from __future__ import annotations

from ..models import FieldDescriptor, RequiredFieldSet

# A configured catalog mapping incident type -> ordered field descriptors.
# In production this is loaded from configuration; here it is a plain dict so the
# derivation is a pure function of (catalog, incident_type).
IncidentCatalog = dict[str, tuple[FieldDescriptor, ...]]


def derive_required_set(
    catalog: IncidentCatalog,
    incident_type: str | None,
    default_incident_type: str,
) -> RequiredFieldSet:
    """Pure derivation. Falls back to the default incident type when none is set
    or the given type is absent from the catalog."""
    effective = incident_type if incident_type in catalog else default_incident_type
    descriptors = catalog.get(effective, ())
    return RequiredFieldSet(incident_type=effective, descriptors=descriptors)
