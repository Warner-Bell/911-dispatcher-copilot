"""Phraseology form selection and bounds (Req 7.1, 7.3, 7.4, 7.5, 7.7, 7.8).

Exactly one of two permitted forms: a question requesting one Open_Field_List
field's value, or a restatement of a Caller-stated ch_1 fact. Bounded at 25
words. Precedence:

  1. ambiguous location present -> question presenting every emitted reading,
     asking the Caller to confirm one reading or spell the location.
  2. else, a restatable ch_1 item in the Turn -> restatement.
  3. else, non-empty open list -> question addressing the first open field.
  4. else (no ambiguity, no restatement, empty open list) -> NO line; Field_State
     stays displayed as call-state display, Turn records ZERO delivered lines.

Restated content is restricted to the Normalization closure of the cited ch_1
items' text, with a non-empty citation naming every supporting ch_1 item.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..verify.normalization import normalizations

MAX_WORDS = 25


@dataclass(frozen=True)
class PhraseologyResult:
    form: str  # question | restatement | none
    text: str
    addressed_field_id: str | None
    citing_item_ids: tuple[str, ...]


def _bound_words(text: str) -> str:
    words = text.split()
    if len(words) > MAX_WORDS:
        return " ".join(words[:MAX_WORDS])
    return text


def compose(
    *,
    ambiguous_location_readings: Sequence[str] | None,
    restatable_ch1_text: str | None,
    restatable_ch1_item_ids: Sequence[str],
    open_field_list: Sequence[str],
    field_display_names: dict[str, str] | None = None,
) -> PhraseologyResult:
    """Select the single permitted form per the precedence rules."""
    names = field_display_names or {}

    # 1. ambiguous location -> question presenting readings
    if ambiguous_location_readings:
        readings = " or ".join(ambiguous_location_readings)
        text = _bound_words(
            f"Is the location {readings}? Please confirm one or spell it."
        )
        return PhraseologyResult("question", text, None, ())

    # 2. restatement of a ch_1 fact
    if restatable_ch1_text is not None:
        # restrict to a normalization of the cited text
        norm = normalizations(restatable_ch1_text)[0]
        text = _bound_words(f"You said {norm}, is that right?")
        return PhraseologyResult(
            "restatement", text, None, tuple(restatable_ch1_item_ids)
        )

    # 3. non-empty open list -> question addressing the first open field
    if open_field_list:
        first = open_field_list[0]
        display = names.get(first, first.replace("_", " "))
        text = _bound_words(f"What is the {display}?")
        return PhraseologyResult("question", text, first, ())

    # 4. nothing to say -> no line
    return PhraseologyResult("none", "", None, ())
