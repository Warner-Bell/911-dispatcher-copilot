"""Eval_Harness (Req 12.1, 12.2, 12.14).

Ground truth by construction: an authored dialogue plus a Seeded_Error_Manifest,
so the correct answer exists before the Copilot runs. The harness records every
ground-truth value and expected response from the Manifest BEFORE submitting the
first dialogue utterance (Req 12.2), which makes the run non-circular.

Two execution modes:
  - AUDIO mode synthesizes dual-channel audio and drives the real Ingest_Service
    so Transcribe produces genuine confidence values. The mis-transcription seed
    class requires this mode. (Live path; wired in section 12.)
  - INJECTION mode feeds pre-authored Transcript_Items with authored confidence
    values directly to the Delta_Accumulator, giving deterministic scoring of
    everything downstream of ASR.

Reported scores name their mode.

Requirements: 12.1, 12.2, 12.14
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

from copilot.models import Manifest, SeededError
from copilot.timing import median_and_max
from .manifest_parser import parse


class ExecMode(Enum):
    AUDIO = "audio"
    INJECTION = "injection"


@dataclass(frozen=True)
class ScriptedCall:
    dialogue: tuple[str, ...]  # authored utterances
    manifest: Manifest


@dataclass
class GroundTruthRecord:
    """Recorded BEFORE the first utterance is submitted (Req 12.2)."""

    ground_truth_values: tuple[str, ...]
    expected_responses: tuple[str, ...]
    recorded: bool = True


@dataclass
class RunTrace:
    call: ScriptedCall
    mode: ExecMode
    ground_truth: GroundTruthRecord
    utterances_submitted: int = 0
    first_token_ms: list[float] = field(default_factory=list)
    completion_ms: list[float] = field(default_factory=list)


def load(dialogue: Sequence[str], manifest_doc: str,
         required_field_ids: frozenset[str] | None = None) -> ScriptedCall:
    parsed = parse(manifest_doc, required_field_ids)
    if not isinstance(parsed, Manifest):
        raise ValueError(f"manifest failed to parse: {parsed}")
    return ScriptedCall(dialogue=tuple(dialogue), manifest=parsed)


def record_ground_truth(call: ScriptedCall) -> GroundTruthRecord:
    """Record all ground truth from the Manifest. MUST be called before the first
    utterance is submitted (Req 12.2)."""
    gts = tuple(se.ground_truth_value for se in call.manifest.seeded_errors)
    exps = tuple(se.expected_response for se in call.manifest.seeded_errors)
    return GroundTruthRecord(ground_truth_values=gts, expected_responses=exps)


@dataclass(frozen=True)
class TurnTimingReport:
    median_first_ms: float | None
    max_first_ms: float | None
    median_completion_ms: float | None
    max_completion_ms: float | None
    scored_turns: int


def turn_timing_report(first_ms: Sequence[float], completion_ms: Sequence[float],
                       scored_turns: int) -> TurnTimingReport:
    mf, xf = median_and_max(list(first_ms))
    mc, xc = median_and_max(list(completion_ms))
    return TurnTimingReport(mf, xf, mc, xc, scored_turns)
