"""Host-side structural validation of the simulated 911 scenario library.

Runs in the normal suite (NO AWS, no cost). It proves every scenario in
scenarios_911.SCENARIOS is well-formed BEFORE the live test spends money on
Polly/Transcribe:

  - the Seeded_Error_Manifest parses to a Manifest (not a ParseError);
  - ground truth records the spoken value pre-run (Req 12.2 contract);
  - the field under test is in the Required_Field_Set AND is alphanumeric-bearing
    (so the read-back gate is actually engaged for it);
  - derive_required_set accepts the authored catalog;
  - the probe regex compiles and finds the ground-truth token in the caller text
    (a sanity check that the authored dialogue and the probe agree);
  - the scored population is exactly one seeded error per scenario.

If a scenario is malformed, it fails HERE (free), not after a paid live run.
"""

from __future__ import annotations

import re

import pytest

from copilot.config import load_config
from copilot.models import Manifest
from copilot.state.required_fields import derive_required_set
from eval import scoring
from eval.harness import load, record_ground_truth
from eval.manifest_parser import parse

from tests.scenarios_911 import SCENARIOS


def test_library_nonempty_and_ids_unique():
    assert SCENARIOS, "scenario library is empty"
    ids = [s.scenario_id for s in SCENARIOS]
    assert len(ids) == len(set(ids)), f"duplicate scenario ids: {ids}"


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.scenario_id)
def test_manifest_parses_to_manifest(scenario):
    parsed = parse(scenario.manifest_doc(), scenario.required_ids)
    assert isinstance(parsed, Manifest), (
        f"{scenario.scenario_id}: manifest did not parse: {parsed}"
    )
    assert len(parsed.seeded_errors) == 1
    se = parsed.seeded_errors[0]
    assert se.error_class == scenario.error_class
    assert se.affected_field_id == scenario.field_under_test
    assert se.ground_truth_value == scenario.spoken_value


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.scenario_id)
def test_ground_truth_records_pre_run(scenario):
    call = load(
        [scenario.dispatcher_text, scenario.caller_text],
        scenario.manifest_doc(),
        scenario.required_ids,
    )
    gt = record_ground_truth(call)
    assert gt.recorded is True
    assert gt.ground_truth_values == (scenario.spoken_value,)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.scenario_id)
def test_field_under_test_is_required_and_alphanumeric(scenario):
    # in the required set (the parser also enforces this, but assert intent here)
    assert scenario.field_under_test in scenario.required_ids
    # alphanumeric-bearing == the read-back gate is engaged BY FIELD for it
    assert scenario.alphanumeric_field(scenario.field_under_test) is True, (
        f"{scenario.scenario_id}: field under test must be alphanumeric-bearing "
        f"so the read-back gate applies"
    )


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.scenario_id)
def test_catalog_derives_required_set(scenario):
    cfg = load_config({})
    rset = derive_required_set(scenario.catalog, scenario.incident_type,
                               cfg.default_incident_type)
    derived_ids = {fd.field_id for fd in rset.descriptors}
    assert scenario.field_under_test in derived_ids, (
        f"{scenario.scenario_id}: field under test absent from derived required set "
        f"{sorted(derived_ids)}"
    )


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.scenario_id)
def test_probe_regex_compiles_and_matches_ground_truth(scenario):
    rx = re.compile(scenario.probe_regex, re.IGNORECASE)
    m = rx.search(scenario.caller_text)
    assert m is not None, (
        f"{scenario.scenario_id}: probe /{scenario.probe_regex}/ found nothing in "
        f"authored caller text: {scenario.caller_text!r}"
    )
    # the probe should pull a span that overlaps the spoken value's tokens. Compare
    # loosely (case/space/punctuation-insensitive token overlap) because ASR, not
    # this check, is what the live test measures; here we only confirm the AUTHORED
    # dialogue actually contains the ground-truth token the probe targets.
    def toks(s: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", s.lower()))

    heard = m.group(1)
    assert toks(scenario.spoken_value) & toks(heard), (
        f"{scenario.scenario_id}: probe captured {heard!r} which shares no token "
        f"with ground truth {scenario.spoken_value!r}"
    )


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.scenario_id)
def test_scored_population_is_one(scenario):
    call = load(
        [scenario.dispatcher_text, scenario.caller_text],
        scenario.manifest_doc(),
        scenario.required_ids,
    )
    pop = scoring.scored_population(call.manifest)
    assert len(pop) == 1, f"{scenario.scenario_id}: expected 1 scored error, got {len(pop)}"
    assert pop[0].error_class in scoring.CLASS_VALUES
