"""Grammar-robustness (Fix 3 hardening): the CAND/STATE/LINE contract must hold
across VARIED Turn inputs, not just the single happy-path delta 12.6 proved.

Fix 3 conditioned nova-micro with DEFAULT_GRAMMAR_SPEC (format + few-shot) and
showed the Response_Reader reaches DONE on one realistic delta. This drives a
spread of deltas -- multi-field, empty ("nothing new"), low-confidence (vetoed),
alphanumeric restatement, and genuinely ambiguous ("oh") -- and asserts the
reader reaches DONE with ZERO grammar violations for EACH. If nova-micro
free-forms on any shape, this surfaces the real reader mode + violations + a raw
snippet rather than faking a pass.

COSTS MONEY (one nova-micro ConverseStream per case). SKIPPED unless
AWS_LIVE_TESTS=1. This exercises the model->reader grammar contract only; it is
NOT a telephony-accuracy test.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone

import pytest

LIVE = os.environ.get("AWS_LIVE_TESTS") == "1"
REGION = os.environ.get("AWS_REGION", "us-east-1")
EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)

pytestmark = pytest.mark.skipif(
    not LIVE, reason="live AWS tests cost money; set AWS_LIVE_TESTS=1 to run"
)

# (case_id, [(text, confidence), ...])  -- each tuple becomes a ch_1 delta item
CASES = [
    ("multi_field", [("It's on Maple Street", 0.96), ("apartment 6B", 0.91)]),
    ("empty_delta", []),
    ("low_confidence", [("apartment 8D", 0.42)]),
    ("alphanumeric_restatement", [("apartment 8 D", 0.9)]),
    ("ambiguous_oh", [("apartment B oh", 0.94)]),
    ("long_unmapped_plus_field", [("there's a dog barking and a red truck outside", 0.9),
                                  ("the street is Pine Street", 0.95)]),
]


def _require_aws_sdks():
    try:
        import boto3  # noqa: F401
        import amazon_transcribe  # noqa: F401
    except ImportError:
        pytest.skip("boto3 / amazon-transcribe not installed (pip install .[aws])")


@pytest.mark.parametrize("case_id,items_spec", CASES, ids=[c[0] for c in CASES])
def test_grammar_conforms_across_deltas(case_id, items_spec):
    _require_aws_sdks()

    from copilot.app import build_copilot_live
    from copilot.config import load_config
    from copilot.ingest.item_factory import build_item
    from copilot.model_io.prompt_builder import build_variable
    from copilot.model_io.response_reader import ReaderMode, ResponseReader
    from copilot.models import FieldDescriptor
    from copilot.state.required_fields import derive_required_set

    catalog = {
        "burglary": (
            FieldDescriptor("street_name", "Street", 1, False, "default"),
            FieldDescriptor("apartment", "Apartment", 2, True, "default"),
        ),
    }
    vocab = {"burglary": ["street_name", "apartment"]}
    cfg = load_config({"veto_threshold": 0.7, "alphanumeric_bearing": ["apartment"]})

    cp = build_copilot_live(
        config=cfg, catalog=catalog, incident_type="burglary", now=EPOCH,
        all_incident_field_vocab=vocab, region=REGION,
    )
    assert "<CANDIDATES>" in cp.prefix.text and "EXAMPLE 1" in cp.prefix.text

    delta = tuple(
        build_item(
            item_id=f"i{i}", text=text, raw_channel="ch_1", raw_confidence=conf,
            start_s=1.0 + i, end_s=2.0 + i, session_epoch=EPOCH,
            stabilized_partial=False, mono=False,
        )
        for i, (text, conf) in enumerate(items_spec)
    )
    required = derive_required_set(catalog, "burglary", cfg.default_incident_type)
    variable = build_variable(
        required=required, states=cp.store.snapshot(),
        open_field_list=["street_name", "apartment"], unmapped_context=[],
        previous_line=None, delta=delta,
    )

    t0 = time.perf_counter()
    inv = cp.model.invoke(cp.prefix, variable)
    raw = "".join(inv.tokens)
    outcome = ResponseReader().read(iter([raw]))
    ms = round((time.perf_counter() - t0) * 1000)

    print(json.dumps({
        "case": case_id, "model_id": inv.model_id, "reader_mode": outcome.mode.value,
        "fault_reason": outcome.fault_reason,
        "grammar_violations": outcome.parsed.violations,
        "candidates": len(outcome.parsed.candidates),
        "state_lines": len(outcome.parsed.state_lines),
        "line_form": (outcome.parsed.line_header.form
                      if outcome.parsed.line_header else None),
        "invocation_ms": ms, "raw_snippet": raw[:400],
        "caveat": "model->reader grammar contract only; not telephony accuracy",
    }, indent=2))

    assert inv.model_id == "amazon.nova-micro-v1:0"
    assert cp.model.invocation_count == 1
    # THE robustness assertion: DONE with zero grammar violations on every shape
    assert outcome.mode is ReaderMode.DONE, (
        f"case {case_id}: reader {outcome.mode.value} "
        f"(fault={outcome.fault_reason}); raw:\n{raw[:800]}"
    )
    assert not outcome.parsed.violations, (
        f"case {case_id}: grammar violations {outcome.parsed.violations}; raw:\n{raw[:800]}"
    )
    assert outcome.parsed.line_header is not None
