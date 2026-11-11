"""Extraction and verification property tests.

Property 18: One candidate per supplied field, carrying the latest value (Req 4.1)
Property 19: Provenance is attached per item, never aggregated (Req 4.2)
Property 20: Unmapped values retained as context and never proposed (Req 4.3,4.4)
Property 21: Every candidate value is a Normalization of its cited text (Req 4.5,5.3)
Property 22: The classifier is a total function (Reqs 5.1,5.2,5.7,5.9,5.10)
Property 23: An ambiguous candidate cannot carry a resolution (Reqs 5.4,5.5,5.8)
Property 24: The read-back gate fires on the field and blocks writability (Req 5.6,5.11)
"""

from datetime import datetime, timedelta, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from copilot.extract.extractor import FieldMapping, build_candidate, extract
from copilot.models import TranscriptItem
from copilot.verify.normalization import normalizations
from copilot.verify.presentation import presentation_for
from copilot.verify.verifier import classify

EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)
THRESHOLD = 0.7


def _item(item_id, text, conf, start, end, channel="ch_1"):
    return TranscriptItem(
        item_id=item_id, text=text, channel=channel, confidence=conf,
        start_s=start, end_s=end,
        start_wall=EPOCH + timedelta(seconds=start),
        end_wall=EPOCH + timedelta(seconds=end),
        stabilized_partial=False, attribution="channel-id", diarization_caveat=None,
    )


# Feature: 911-dispatcher-copilot, Property 18: One candidate per supplied field, carrying the latest value
@settings(max_examples=100)
@given(
    n=st.integers(min_value=1, max_value=5),
)
def test_one_candidate_per_field_latest_value(n):
    # multiple items for the same field with increasing end timestamps
    mappings = []
    for i in range(n):
        val = f"value{i}"
        mappings.append(
            FieldMapping(
                field_id="street_name",
                source_channel="ch_1",
                source_text=val,
                covering_items=(_item(f"i{i}", val, 0.9, float(i), float(i) + 0.5),),
            )
        )
    res = extract("t1", mappings, THRESHOLD, frozenset())
    cands = [c for c in res.candidates if c.field_id == "street_name"]
    assert len(cands) == 1
    # latest value is from the item with the greatest end timestamp
    assert cands[0].source_text == f"value{n - 1}"


# Feature: 911-dispatcher-copilot, Property 19: Provenance is attached per item, never aggregated
@settings(max_examples=100)
@given(
    confs=st.lists(st.floats(min_value=0.0, max_value=1.0), min_size=1, max_size=4),
)
def test_provenance_per_item_never_aggregated(confs):
    items = tuple(
        _item(f"i{j}", "word", c, float(j), float(j) + 0.5) for j, c in enumerate(confs)
    )
    cand = build_candidate(
        candidate_id="c1", field_id="street_name", turn_id="t1",
        source_channel="ch_1", source_text="word word word"[: len(confs) * 5],
        covering_items=items, veto_threshold=THRESHOLD, field_alphanumeric_bearing=False,
    )
    # confidence tuple equals the per-item values in order, not an aggregate
    assert cand.covering_confidences == tuple(confs)
    assert cand.citing_item_ids == tuple(f"i{j}" for j in range(len(confs)))


# Feature: 911-dispatcher-copilot, Property 20: Unmapped values are retained as context and never proposed
@settings(max_examples=100)
@given(
    unmapped=st.lists(st.text(min_size=1, max_size=10), min_size=1, max_size=4),
)
def test_unmapped_retained_never_proposed(unmapped):
    mappings = [
        FieldMapping(None, "ch_1", txt, (_item(f"u{i}", txt, 0.9, float(i), float(i) + 0.3),))
        for i, txt in enumerate(unmapped)
    ]
    # plus one mapped field
    mappings.append(
        FieldMapping("street_name", "ch_1", "Main", (_item("m1", "Main", 0.9, 9.0, 9.5),))
    )
    res = extract("t1", mappings, THRESHOLD, frozenset())
    # unmapped appear in context, never as candidates
    assert res.unmapped_context == unmapped
    cand_fields = {c.field_id for c in res.candidates}
    assert cand_fields == {"street_name"}


# Feature: 911-dispatcher-copilot, Property 21: Every candidate value is a Normalization of its cited source text and of nothing else
@settings(max_examples=100)
@given(
    text=st.sampled_from(["six B", "Main Street", "downtown", "42", "unit 12 C"]),
)
def test_value_is_normalization_of_cited_text(text):
    cand = build_candidate(
        candidate_id="c1", field_id="street_name", turn_id="t1",
        source_channel="ch_1", source_text=text,
        covering_items=(_item("i1", text, 0.95, 0.0, 1.0),),
        veto_threshold=THRESHOLD, field_alphanumeric_bearing=False,
    )
    if cand.classification == "writable":
        assert cand.value in normalizations(text)
    elif cand.classification == "ambiguous":
        assert set(cand.readings) == set(normalizations(text))
        assert cand.value is None
    # citation always references an existing item
    assert cand.citing_item_ids == ("i1",)


# Property 21 corollary (real-telephony finding, 2026-09-10): a thousands-comma
# digit group is pure formatting. Transcribe rendered a spoken 5-digit street
# number as "15,400" on a real WestCom clip; that must be the SAME single value
# as "15400" (|N(S)| == 1, not ambiguous, not a different value). Non-grouped
# commas and dashes are left alone (a phone number's dashes are its join style).
@pytest.mark.parametrize(
    "text, expected",
    [
        ("15,400", ("15400",)),
        ("15,400 Emerald Isle Drive", ("15400 Emerald Isle Drive",)),
        ("1,234,567", ("1234567",)),
        ("15400", ("15400",)),
        ("515-780-5613", ("515-780-5613",)),
        ("1,23", ("1,23",)),  # not a digit group: untouched
    ],
)
def test_thousands_comma_collapses_to_one_value(text, expected):
    assert normalizations(text) == expected


# Feature: 911-dispatcher-copilot, Property 22: The classifier is a total function over its declared inputs
@settings(max_examples=200)
@given(
    text=st.sampled_from(["six B", "Main", "downtown", "four oh", "42", "oh"]),
    confs=st.lists(
        st.one_of(st.none(), st.floats(min_value=0.0, max_value=1.0)),
        min_size=1, max_size=4,
    ),
    threshold=st.one_of(st.none(), st.floats(min_value=-1.0, max_value=2.0)),
)
def test_classifier_total(text, confs, threshold):
    result = classify(text, tuple(confs), threshold)
    assert result.classification in ("writable", "vetoed", "ambiguous")

    norms = normalizations(text)
    threshold_invalid = threshold is None or not (0.0 <= threshold <= 1.0)
    any_uncovered = any(c is None for c in confs)

    if len(norms) > 1:
        # ambiguity in precedence over vetoed
        assert result.classification == "ambiguous"
        assert result.value is None
        assert set(result.readings) == set(norms)
    elif any_uncovered or threshold_invalid:
        assert result.classification == "vetoed"
    else:
        below = any(c < threshold for c in confs)
        assert result.classification == ("vetoed" if below else "writable")


# Feature: 911-dispatcher-copilot, Property 23: An ambiguous candidate cannot carry a resolution
@settings(max_examples=100)
@given(
    # "oh" and "four oh" are genuinely ambiguous (0 vs O)
    text=st.sampled_from(["oh", "four oh", "oh oh"]),
    conf=st.floats(min_value=0.0, max_value=1.0),
)
def test_ambiguous_cannot_carry_resolution(text, conf):
    cand = build_candidate(
        candidate_id="c1", field_id="location", turn_id="t1",
        source_channel="ch_1", source_text=text,
        covering_items=(_item("i1", text, conf, 0.0, 1.0),),
        veto_threshold=THRESHOLD, field_alphanumeric_bearing=False,
    )
    assert cand.classification == "ambiguous"
    assert cand.value is None
    assert set(cand.readings) == set(normalizations(text))
    # host-sorted, no preference marker; sorted order is deterministic
    assert list(cand.readings) == sorted(cand.readings)
    # presented as unwritable with classification, confidences, text, readings
    pres = presentation_for(cand)
    assert pres is not None
    assert pres.classification == "ambiguous"
    assert pres.readings == cand.readings
    assert pres.source_text == text
    assert not cand.writable


# Feature: 911-dispatcher-copilot, Property 24: The read-back gate fires on the field and blocks writability
@settings(max_examples=200)
@given(
    # the load-bearing case: all-digit value on an alphanumeric-bearing field
    value_text=st.sampled_from(["60", "40", "101", "6B", "12 C"]),
    conf=st.floats(min_value=0.0, max_value=1.0),
)
def test_read_back_gate_fires_on_field(value_text, conf):
    # alphanumeric-bearing field: read-back fires regardless of value shape,
    # confidence (incl 1.0), or classification.
    cand = build_candidate(
        candidate_id="c1", field_id="apartment", turn_id="t1",
        source_channel="ch_1", source_text=value_text,
        covering_items=(_item("i1", value_text, conf, 0.0, 1.0),),
        veto_threshold=THRESHOLD, field_alphanumeric_bearing=True,
    )
    assert cand.read_back_required is True
    # even at confidence 1.0 and classified writable, read-back blocks writability
    cand_full = build_candidate(
        candidate_id="c2", field_id="apartment", turn_id="t1",
        source_channel="ch_1", source_text="60",
        covering_items=(_item("i2", "60", 1.0, 0.0, 1.0),),
        veto_threshold=THRESHOLD, field_alphanumeric_bearing=True,
    )
    # "60" is all-digit; a shape-keyed gate would pass it. field-keyed fires.
    assert cand_full.read_back_required is True
    assert cand_full.writable is False  # blocked until read-back outcome recorded
