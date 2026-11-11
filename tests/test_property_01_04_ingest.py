"""Ingest property tests.

Property 1: Transcript_Item integrity          (Reqs 1.2, 1.5, 1.7, 1.10)
Property 2: Absent attributes are never substituted   (Req 1.12)
Property 3: Stabilized partials precede their finalized items  (Req 1.6)
Property 4: Diarized attribution is always labelled and caveated  (Req 1.9)
"""

from datetime import datetime, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from copilot.ingest.diarization import build_diarized_item
from copilot.ingest.item_factory import build_item
from copilot.ingest.partials import order_partial_before_final

EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


# Feature: 911-dispatcher-copilot, Property 1: Transcript_Item integrity
@settings(max_examples=100)
@given(
    channel=st.sampled_from(["ch_0", "ch_1"]),
    confidence=st.floats(min_value=0.0, max_value=1.0),
    start_s=st.floats(min_value=0.0, max_value=100.0),
    dur=st.floats(min_value=0.0, max_value=10.0),
    text=st.text(min_size=1, max_size=20),
)
def test_transcript_item_integrity(channel, confidence, start_s, dur, text):
    item = build_item(
        item_id="i1",
        text=text,
        raw_channel=channel,
        raw_confidence=confidence,
        start_s=start_s,
        end_s=start_s + dur,
        session_epoch=EPOCH,
        stabilized_partial=False,
    )
    assert item.channel in ("ch_0", "ch_1")
    assert 0.0 <= item.confidence <= 1.0
    assert item.end_s >= item.start_s
    # wall-clock projection == epoch + offset (float tolerance for microseconds)
    assert (item.start_wall - EPOCH).total_seconds() == pytest.approx(start_s, abs=1e-6)
    assert (item.end_wall - EPOCH).total_seconds() == pytest.approx(start_s + dur, abs=1e-6)
    # attribution equals the supplied channel label, not acoustic derivation
    assert item.attribution == "channel-id"
    assert item.channel == channel


# Feature: 911-dispatcher-copilot, Property 2: Absent attributes are never substituted
@settings(max_examples=100)
@given(
    drop_channel=st.booleans(),
    drop_conf=st.booleans(),
    channel=st.sampled_from(["ch_0", "ch_1"]),
    confidence=st.floats(min_value=0.0, max_value=1.0),
)
def test_absent_attributes_never_substituted(drop_channel, drop_conf, channel, confidence):
    item = build_item(
        item_id="i1",
        text="hello",
        raw_channel=None if drop_channel else channel,
        raw_confidence=None if drop_conf else confidence,
        start_s=0.0,
        end_s=1.0,
        session_epoch=EPOCH,
        stabilized_partial=False,
    )
    if drop_channel:
        assert item.channel is None  # unavailable, not substituted
    else:
        assert item.channel == channel
    if drop_conf:
        assert item.confidence is None  # no zero, no default
    else:
        assert item.confidence == confidence


# Feature: 911-dispatcher-copilot, Property 3: Stabilized partials precede their finalized items
@settings(max_examples=100)
@given(
    spans=st.lists(
        st.tuples(
            st.floats(min_value=0.0, max_value=50.0),
            st.floats(min_value=0.1, max_value=5.0),
        ),
        min_size=1,
        max_size=8,
    )
)
def test_stabilized_partial_precedes_final(spans):
    # Build, for each span, a final then a partial (deliberately out of order),
    # and assert reordering puts the partial first per span.
    items = []
    for i, (start, dur) in enumerate(spans):
        end = start + dur
        for is_partial in (False, True):  # final first, partial second
            items.append(
                build_item(
                    item_id=f"i{i}-{is_partial}",
                    text="x",
                    raw_channel="ch_1",
                    raw_confidence=0.9,
                    start_s=start,
                    end_s=end,
                    session_epoch=EPOCH,
                    stabilized_partial=is_partial,
                )
            )
    ordered = order_partial_before_final(items)
    # for every span, index of partial < index of final
    from collections import defaultdict

    idx_by_span = defaultdict(dict)
    for pos, it in enumerate(ordered):
        idx_by_span[(it.start_s, it.end_s)][it.stabilized_partial] = pos
    for span, d in idx_by_span.items():
        if True in d and False in d:
            assert d[True] < d[False], f"partial did not precede final for {span}"


# Feature: 911-dispatcher-copilot, Property 4: Diarized attribution is always labelled and caveated
@settings(max_examples=100)
@given(
    speaker=st.sampled_from(["ch_0", "ch_1"]),
    confidence=st.one_of(st.none(), st.floats(min_value=0.0, max_value=1.0)),
    n=st.integers(min_value=1, max_value=6),
)
def test_diarized_attribution_labelled(speaker, confidence, n):
    caveat = "diarization accuracy unmeasured"
    for i in range(n):
        item = build_diarized_item(
            item_id=f"i{i}",
            text="x",
            speaker_channel=speaker,
            raw_confidence=confidence,
            start_s=float(i),
            end_s=float(i) + 0.5,
            session_epoch=EPOCH,
            stabilized_partial=False,
            diarization_caveat=caveat,
        )
        assert item.attribution == "diarization-derived"
        assert item.diarization_caveat == caveat
