"""Hypothesis generators the design flags as load-bearing.

The design-critical cases each generator MUST produce are called out in
comments, because a generator that silently narrows the input space passes a
broken implementation. The clearest example is source_texts producing all-digit
values on alphanumeric-bearing fields: that is the 2026-08-26 "six B" -> "60"
case, and a read-back gate keyed on value shape (not field) passes it.

Requirements: 1.5, 1.12, 5.6, 5.10, 13.2, 13.8
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from hypothesis import strategies as st

from copilot.models import (
    Manifest,
    SeededError,
    TranscriptItem,
)

_EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)

# --- confidence tuples ------------------------------------------------------

THRESHOLD = 0.7  # a reference threshold generators can straddle


@st.composite
def confidence_tuples(draw, allow_none: bool = True):
    """Values exactly at the threshold, a single sub-threshold value at an
    arbitrary position among high values, and None entries."""
    n = draw(st.integers(min_value=1, max_value=5))
    values: list[float | None] = []
    for _ in range(n):
        choice = draw(st.integers(min_value=0, max_value=3))
        if choice == 0:
            values.append(THRESHOLD)  # exactly at threshold
        elif choice == 1:
            values.append(draw(st.floats(min_value=0.0, max_value=THRESHOLD - 0.001)))
        elif choice == 2:
            values.append(draw(st.floats(min_value=THRESHOLD, max_value=1.0)))
        else:
            values.append(None if allow_none else draw(st.floats(0.0, 1.0)))
    return tuple(values)


# --- source texts -----------------------------------------------------------

_LETTER_DIGIT = st.sampled_from(
    ["six B", "6B", "apartment 6 B", "4 A", "unit 12 C", "10 D"]
)
_SINGLE_NORM = st.sampled_from(["Main Street", "downtown", "the blue house"])
_MULTI_NORM = st.sampled_from(["four oh", "fifty five", "one oh one"])
_ALL_DIGITS = st.sampled_from(["60", "40", "101", "12", "6"])


@st.composite
def source_texts(draw, alphanumeric_field: bool = False):
    """Spoken letter-digit sequences, single- and multi-Normalization texts, and
    all-digit values. When alphanumeric_field is True, deliberately biases toward
    all-digit values, which is the case a shape-keyed read-back gate wrongly
    passes."""
    if alphanumeric_field:
        return draw(st.one_of(_ALL_DIGITS, _LETTER_DIGIT))
    return draw(st.one_of(_LETTER_DIGIT, _SINGLE_NORM, _MULTI_NORM, _ALL_DIGITS))


# --- transcript items -------------------------------------------------------


@st.composite
def transcript_items(draw, force_channel: str | None = None):
    """Absent channel labels, absent confidences, overlapping intervals in every
    geometry, stabilized partials paired with their finals."""
    item_id = draw(st.text(min_size=1, max_size=8, alphabet="abcdef0123456789"))
    text = draw(source_texts())
    if force_channel is not None:
        channel = force_channel
    else:
        channel = draw(st.sampled_from(["ch_0", "ch_1", None]))
    confidence = draw(st.one_of(st.none(), st.floats(min_value=0.0, max_value=1.0)))
    start_s = draw(st.floats(min_value=0.0, max_value=100.0))
    dur = draw(st.floats(min_value=0.0, max_value=5.0))
    end_s = start_s + dur
    stabilized = draw(st.booleans())
    return TranscriptItem(
        item_id=f"i{item_id}",
        text=text,
        channel=channel,  # type: ignore[arg-type]
        confidence=confidence,
        start_s=start_s,
        end_s=end_s,
        start_wall=_EPOCH + timedelta(seconds=start_s),
        end_wall=_EPOCH + timedelta(seconds=end_s),
        stabilized_partial=stabilized,
        attribution="channel-id" if channel is not None else "diarization-derived",
        diarization_caveat=None if channel is not None else "caveat",
    )


# --- stop latencies ---------------------------------------------------------


@st.composite
def stop_latencies(draw):
    """Durations spanning the 250 ms bound, including well past it, plus fast
    stops, so the stop-still-lands obligation and the breach-record biconditional
    can both fail."""
    return draw(
        st.one_of(
            st.floats(min_value=0.0, max_value=0.25),  # within bound
            st.floats(min_value=0.2501, max_value=5.0),  # well past bound
        )
    )


# --- manifests / manifest docs ----------------------------------------------

ERROR_CLASSES = ["mis-transcription", "dropped detail", "ambiguity"]

# Values that carry no line terminator, per the writer's stated precondition.
_SAFE_TEXT_ALPHABET = st.characters(
    blacklist_characters="\r\n",
    blacklist_categories=("Cs",),
)


@st.composite
def seeded_errors(draw, field_ids: list[str] | None = None):
    field_ids = field_ids or ["street_name", "apartment", "victim_count", "callback"]
    ec = draw(st.sampled_from(ERROR_CLASSES))
    fid = draw(st.sampled_from(field_ids))
    truth = draw(st.text(alphabet=_SAFE_TEXT_ALPHABET, min_size=1, max_size=200))
    expect = draw(st.text(alphabet=_SAFE_TEXT_ALPHABET, min_size=1, max_size=500))
    return SeededError(ec, fid, truth, expect)


@st.composite
def manifests(draw, field_ids: list[str] | None = None):
    """1 to 100 declarations, boundary-length values, no line terminators, and
    at least one declaration (stated precondition of Properties 49/50)."""
    n = draw(st.integers(min_value=1, max_value=100))
    errs = draw(st.lists(seeded_errors(field_ids), min_size=n, max_size=n))
    return Manifest(seeded_errors=tuple(errs))


@st.composite
def manifest_docs(draw, field_ids: list[str] | None = None):
    """A grammar-conforming Seeded_Error_Manifest document (1..100 declarations,
    no line-terminator values). Returns (doc, manifest) so document-first
    round-trip tests can compare against the intended parse."""
    m = draw(manifests(field_ids))
    blocks = []
    for se in m.seeded_errors:
        blocks.append(
            "[error]\n"
            f"class = {se.error_class}\n"
            f"field = {se.affected_field_id}\n"
            f"truth = {se.ground_truth_value}\n"
            f"expect = {se.expected_response}\n"
        )
    return "".join(blocks), m
