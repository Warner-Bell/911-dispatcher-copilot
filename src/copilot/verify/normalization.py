"""Normalization transform table and closure enumeration.

N(S) is the set of distinct *values* the cited text can canonically represent,
enumerated from the declared transform table ONLY. A Normalization reformats
text while preserving spoken content ("six B" -> "6 B"). Pure formatting
differences (spacing, case, join style) collapse to ONE canonical value, so a
non-ambiguous value yields |N(S)| == 1 and classifies writable. Multiple members
appear only when a token admits genuinely competing interpretations that are
*different values*, e.g. the spoken "oh" is either the digit "0" or the letter
"O". That is what makes |N(S)| > 1 mean "ambiguous" rather than "multi-word".

Selecting among interpretations of the audio ("six B" -> "60") is NOT a
Normalization and is unreachable from the text through this table: "60" is not
in the closure of "six B". That unreachability is the structural guarantee
behind Req 5.3 and why 6B/60 self-resolution is impossible.

Stated interpretation: the design illustrates the "six B" -> "6B" normalization;
this implementation canonicalizes to the space-joined "6 B", which preserves
spoken content equally. Downstream correctness (Property 21) requires only that
a candidate value be a member of the closure, and the read-back gate (Property
24) keys on the field rather than the value's spacing, so the join style is not
load-bearing.

Requirements: 5.3
"""

from __future__ import annotations

import re

# digit-word -> single canonical value (spoken content preserved)
_DIGIT_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}
# letter-name -> single canonical letter
_LETTER_NAMES = {
    "ay": "A",
    "bee": "B",
    "cee": "C",
    "dee": "D",
    "eff": "F",
}
# GENUINELY-AMBIGUOUS tokens: each maps to >1 distinct value. This is the only
# source of |N(S)| > 1. "oh" spoken is either zero or the letter O.
_AMBIGUOUS_TOKENS = {
    "oh": ("0", "O"),
}


def _token_forms(token: str) -> tuple[str, ...]:
    """Distinct canonical values for a single token. Length > 1 only for a
    genuinely-ambiguous token."""
    low = token.lower()
    if low in _AMBIGUOUS_TOKENS:
        return _AMBIGUOUS_TOKENS[low]
    if low in _DIGIT_WORDS:
        return (_DIGIT_WORDS[low],)
    if low in _LETTER_NAMES:
        return (_LETTER_NAMES[low],)
    if len(token) == 1 and token.isalpha():
        return (token.upper(),)
    # digit-group (thousands) comma is pure formatting: Transcribe renders a
    # spoken "fifteen thousand four hundred" street number as "15,400" on real
    # telephony audio (observed 2026-09-10, real WestCom clip). "15,400" and
    # "15400" are the same spoken value, so they must collapse to ONE member.
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", token):
        return (token.replace(",", ""),)
    # a bare digit or an ordinary word canonicalizes to itself
    return (token,)


def _tokenize(text: str) -> list[str]:
    return [t for t in re.split(r"\s+", text.strip()) if t]


def normalizations(text: str) -> tuple[str, ...]:
    """Enumerate N(S): distinct canonical values, space-joined, deduplicated.

    Formatting collapses (one canonical join), so |N(S)| == 1 unless a token is
    genuinely ambiguous. Deterministically sorted.
    """
    tokens = _tokenize(text)
    if not tokens:
        return (text,)
    per_token = [_token_forms(t) for t in tokens]
    results: set[str] = set()

    # cartesian product without importing itertools for one call site
    def _expand(idx: int, acc: list[str]) -> None:
        if idx == len(per_token):
            results.add(" ".join(acc))
            return
        for form in per_token[idx]:
            _expand(idx + 1, acc + [form])

    _expand(0, [])
    return tuple(sorted(results))
