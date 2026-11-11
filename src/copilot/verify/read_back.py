"""Alphanumeric read-back gate (Req 5.6, 5.11).

The gate keys on FieldDescriptor.alphanumeric_bearing, NOT on the value's shape,
and fires for every candidate on such a field regardless of the value's shape,
regardless of confidence including 1.0, and including a candidate classified
writable. A secondary shape test over the value/source text catches alphanumeric
values arriving on fields not declared alphanumeric-bearing. The two conditions
are ORed.

This is the gate that stands in for the 2026-08-26 measurement where the spoken
"six B" transcribed as "60" at confidence 0.995: a gate keyed on value shape
passes "60" as purely numeric and skips the read-back precisely in the case that
needs it. Keying on the field fires regardless.

Host-side and deterministic, never model-discretionary: the model that produced
"60" has no basis to flag it.
"""

from __future__ import annotations

import re

_ALNUM_MIX = re.compile(r"(?=.*[A-Za-z])(?=.*\d)")  # has a letter AND a digit


def _value_is_alphanumeric(text: str) -> bool:
    """Secondary shape test: a value mixing letters and digits, or a
    letter-digit spoken sequence."""
    if _ALNUM_MIX.search(text):
        return True
    # spoken letter-digit sequence, e.g. "six B" -> tokens mixing word-digits+letter
    tokens = text.split()
    has_digitish = any(
        t.isdigit()
        or t.lower()
        in {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"}
        for t in tokens
    )
    has_letter = any(len(t) == 1 and t.isalpha() for t in tokens)
    return has_digitish and has_letter


def read_back_required(
    *,
    field_alphanumeric_bearing: bool,
    value: str | None,
    source_text: str,
) -> bool:
    """True iff a Read_Back_Prompt must be presented. Field-keyed OR value-shape."""
    if field_alphanumeric_bearing:
        return True  # fires regardless of value shape, confidence, classification
    # secondary shape catch for undeclared fields
    candidate_text = value if value is not None else source_text
    return _value_is_alphanumeric(candidate_text) or _value_is_alphanumeric(source_text)
