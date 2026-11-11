"""Property 5: Configuration fallback is total.
Validates: Requirements 1.4, 11.6
"""

from hypothesis import given, settings
from hypothesis import strategies as st

from copilot.config import (
    DEFAULT_RETENTION_DAYS,
    DEFAULT_STABILIZATION,
    STABILIZATION_LEVELS,
    load_config,
)


# Feature: 911-dispatcher-copilot, Property 5: Configuration fallback is total
@settings(max_examples=200)
@given(
    stab=st.one_of(
        st.sampled_from(STABILIZATION_LEVELS),
        st.text(max_size=10),
        st.none(),
        st.integers(),
    ),
    ret=st.one_of(
        st.integers(min_value=-100, max_value=5000),
        st.none(),
        st.text(max_size=5),
        st.floats(allow_nan=False, allow_infinity=False),
    ),
)
def test_config_fallback_is_total(stab, ret):
    raw = {"stabilization_level": stab, "retention_days": ret}
    cfg = load_config(raw)

    # Stabilization: accepted value applied verbatim, else Medium.
    if stab in STABILIZATION_LEVELS:
        assert cfg.stabilization_level == stab
        assert not any(r.key == "stabilization_level" for r in cfg.rejected)
    else:
        assert cfg.stabilization_level == DEFAULT_STABILIZATION
        rej = [r for r in cfg.rejected if r.key == "stabilization_level"]
        assert len(rej) == 1
        assert rej[0].supplied == stab  # recorded verbatim

    # Retention: in-range int applied, else 90.
    ok = isinstance(ret, int) and not isinstance(ret, bool) and 1 <= ret <= 3650
    if ok:
        assert cfg.retention_days == ret
        assert not any(r.key == "retention_days" for r in cfg.rejected)
    else:
        assert cfg.retention_days == DEFAULT_RETENTION_DAYS
        if ret is not None:
            rej = [r for r in cfg.rejected if r.key == "retention_days"]
            assert len(rej) == 1
            assert rej[0].supplied == ret


# Feature: 911-dispatcher-copilot, Property 5: Configuration fallback is total
@settings(max_examples=200)
@given(
    vt=st.one_of(
        st.floats(min_value=0.0, max_value=1.0),
        st.floats(min_value=-5.0, max_value=5.0),
        st.none(),
        st.text(max_size=5),
    )
)
def test_veto_threshold_is_fail_closed_not_defaulted(vt):
    cfg = load_config({"veto_threshold": vt})
    in_range = isinstance(vt, float) and 0.0 <= vt <= 1.0
    if in_range:
        assert cfg.veto_threshold == vt
    else:
        # fail-closed: None, never a substituted number
        assert cfg.veto_threshold is None
        if vt is not None:
            assert any(r.key == "veto_threshold" for r in cfg.rejected)
