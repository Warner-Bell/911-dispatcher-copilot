"""Measure the unbounded-unmapped-context risk and prove the bound caps it.

MEASUREMENT (the design's directive): render the REAL build_variable with a
growing retained unmapped-context set and show the Turn payload grows without
bound (linear in retained-context count). This quantifies the hot-path cost.

BOUND (the remediation): RetentionBuffer.snapshot / bound_unmapped_context keep
the most-recent items under a hard count cap and an optional char cap, so the
rendered payload stays bounded no matter how long the call runs.

NOTE: cross-turn retention is now wired into the Turn loop (TurnOrchestrator
accumulates each COMPLETE/ABORTED Turn's CTX lines and applies the config bound;
see test_turn_retention.py). This test stays focused on the RAW build_variable
payload growth and on the bound helper in isolation, which is what quantifies the
risk the wiring addresses.
"""

from __future__ import annotations

from copilot.context_retention import RetentionBuffer, bound_unmapped_context
from copilot.model_io.prompt_builder import build_variable
from copilot.state.store import CallStateStore

from tests.helpers import EPOCH, make_field_set


def _variable_size(unmapped: list[str]) -> int:
    required = make_field_set()
    store = CallStateStore(required, EPOCH)
    states = store.snapshot()
    open_list = [d.field_id for d in required.descriptors]
    block = build_variable(
        required=required, states=states, open_field_list=open_list,
        unmapped_context=unmapped, previous_line=None, delta=(),
    )
    return len(block)


def _ctx(n: int) -> list[str]:
    return [f"caller stated unrelated fact {i} about the scene and surroundings"
            for i in range(n)]


# --- MEASUREMENT: unbounded growth ----------------------------------------


def test_variable_block_grows_unbounded_with_retained_context():
    sizes = {n: _variable_size(_ctx(n)) for n in (1, 10, 50, 200)}
    # strictly increasing: nothing caps the UNMAPPED_CONTEXT line in build_variable
    assert sizes[1] < sizes[10] < sizes[50] < sizes[200]
    # roughly linear: per-item cost is stable across the range
    per_item = (sizes[200] - sizes[1]) / 199
    assert per_item > 0
    # 200 retained items cost ~199x one item's worth over the baseline block
    assert (sizes[200] - sizes[1]) > 100 * per_item * 0.5
    print(f"unmapped-context payload growth (chars): {sizes}; ~{per_item:.1f}/item")


# --- BOUND: the remediation caps it ---------------------------------------


def test_snapshot_caps_count_and_keeps_most_recent():
    buf = RetentionBuffer()
    buf.append(_ctx(500))
    snap = buf.snapshot(max_items=20)
    assert len(snap) == 20
    # keeps the MOST-RECENT 20 (oldest evicted)
    assert snap == _ctx(500)[-20:]


def test_snapshot_caps_total_chars_keeps_newest():
    buf = RetentionBuffer(_ctx(500))
    snap = buf.snapshot(max_chars=200)
    assert sum(len(s) for s in snap) <= 200
    # the newest item is always retained, and order stays chronological
    assert snap[-1] == _ctx(500)[-1]


def test_bounded_payload_is_constant_regardless_of_input_size():
    small = bound_unmapped_context(_ctx(100), max_items=20)
    huge = bound_unmapped_context(_ctx(10000), max_items=20)
    # both bounded to the most-recent 20 items
    assert len(small) == len(huge) == 20
    s_small, s_huge = _variable_size(small), _variable_size(huge)
    # rendered sizes differ only by the index digit-width (80-99 vs 9980-9999),
    # NOT by input size -> a 3-hour call costs ~the same per-Turn as a 3-minute one
    assert abs(s_small - s_huge) < 200
    # and both are a tiny fraction of the UNBOUNDED payload at 10000 retained items
    assert s_huge < _variable_size(_ctx(10000)) / 10


def test_no_caps_is_current_unbounded_behavior():
    buf = RetentionBuffer(_ctx(37))
    assert buf.snapshot() == _ctx(37)
    assert buf.all() == _ctx(37)
    assert len(buf) == 37


def test_edge_caps():
    buf = RetentionBuffer(_ctx(5))
    assert buf.snapshot(max_items=0) == []
    assert buf.snapshot(max_chars=0) == [_ctx(5)[-1]]  # never drop the newest
    assert RetentionBuffer().snapshot(max_items=10) == []
