"""Configuration loading with total fallback.

Every configured value has a declared accepted set and a declared default. A
value outside the accepted set yields the default AND is recorded verbatim as
rejected rather than discarded. The Veto_Threshold is the one exception to
"substitute a default": an absent or out-of-range threshold is surfaced as a
fail-closed condition (veto_threshold is None) for the Verifier to consume, not
replaced with a number that would open the write path with an unvalidated gate.

Requirements: 1.3, 1.4, 2.5, 3.4, 3.8, 5.6, 5.10, 11.5, 11.6
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

STABILIZATION_LEVELS = ("Low", "Medium", "High")
DEFAULT_STABILIZATION = "Medium"
DEFAULT_RETENTION_DAYS = 90
RETENTION_MIN_DAYS = 1
RETENTION_MAX_DAYS = 3650
DEFAULT_DEFLECTION_WINDOW_S = 10.0
DEFAULT_MODEL_ID = "amazon.nova-micro-v1:0"
# Unmapped-context retention bound (Req 4.3/4.4). Primary cap is item count; the
# char cap is an optional secondary control (None = no char cap). Bounds the
# hot-path payload so retained unmapped context cannot grow without limit over a
# long call (measured ~67.5 chars/item into every Turn's variable block).
DEFAULT_UNMAPPED_CONTEXT_MAX_ITEMS = 50
UNMAPPED_CONTEXT_MIN_ITEMS = 1
UNMAPPED_CONTEXT_MAX_ITEMS_CAP = 10000


@dataclass(frozen=True)
class RejectedValue:
    """A configured value that fell outside its accepted set, recorded verbatim."""

    key: str
    supplied: Any
    applied: Any  # the default applied in its place, or None for fail-closed


@dataclass(frozen=True)
class Config:
    stabilization_level: str
    retention_days: int
    # None means fail-closed: absent or out of 0.0..1.0 (Req 5.10). Not defaulted.
    veto_threshold: float | None
    deflection_window_s: float
    dispatch_priority: dict[str, int]  # field_id -> priority
    alphanumeric_bearing: frozenset[str]  # field_ids declared alphanumeric-bearing
    prohibited_patterns: tuple[str, ...]
    model_id: str
    diarization_caveat: str
    default_incident_type: str
    rejected: tuple[RejectedValue, ...] = ()
    # Retention bound for cross-turn unmapped context (Req 4.3/4.4). Placed after
    # `rejected` (both defaulted) so any positional Config construction is
    # unaffected. Primary cap = item count; char cap optional (None = none).
    unmapped_context_max_items: int = DEFAULT_UNMAPPED_CONTEXT_MAX_ITEMS
    unmapped_context_max_chars: int | None = None


def load_config(raw: dict[str, Any] | None = None) -> Config:
    """Build a Config from a raw dict, applying total fallback.

    Never raises on a bad value: a bad value becomes a default (or fail-closed
    for the veto threshold) plus a RejectedValue record.
    """
    raw = raw or {}
    rejected: list[RejectedValue] = []

    # --- stabilization level (Req 1.3, 1.4) ---
    stab = raw.get("stabilization_level")
    if stab in STABILIZATION_LEVELS:
        stabilization_level = stab
    else:
        stabilization_level = DEFAULT_STABILIZATION
        if "stabilization_level" in raw or stab is not None:
            rejected.append(
                RejectedValue("stabilization_level", stab, DEFAULT_STABILIZATION)
            )

    # --- retention period (Req 11.5, 11.6) ---
    ret = raw.get("retention_days")
    if isinstance(ret, int) and not isinstance(ret, bool) and RETENTION_MIN_DAYS <= ret <= RETENTION_MAX_DAYS:
        retention_days = ret
    else:
        retention_days = DEFAULT_RETENTION_DAYS
        if ret is not None:
            rejected.append(RejectedValue("retention_days", ret, DEFAULT_RETENTION_DAYS))

    # --- veto threshold (Req 5.10) — fail-closed, NOT defaulted ---
    vt = raw.get("veto_threshold")
    if isinstance(vt, (int, float)) and not isinstance(vt, bool) and 0.0 <= float(vt) <= 1.0:
        veto_threshold: float | None = float(vt)
    else:
        veto_threshold = None  # fail-closed sentinel
        if vt is not None:
            rejected.append(RejectedValue("veto_threshold", vt, None))

    # --- deflection window (Req 3.4) ---
    dw = raw.get("deflection_window_s")
    if isinstance(dw, (int, float)) and not isinstance(dw, bool) and dw > 0:
        deflection_window_s = float(dw)
    else:
        deflection_window_s = DEFAULT_DEFLECTION_WINDOW_S
        if dw is not None:
            rejected.append(
                RejectedValue("deflection_window_s", dw, DEFAULT_DEFLECTION_WINDOW_S)
            )

    # --- dispatch priority (Req 3.8) ---
    dp_raw = raw.get("dispatch_priority")
    dispatch_priority: dict[str, int] = {}
    if isinstance(dp_raw, dict):
        for fid, pri in dp_raw.items():
            if isinstance(pri, int) and not isinstance(pri, bool):
                dispatch_priority[str(fid)] = pri
            else:
                rejected.append(RejectedValue(f"dispatch_priority.{fid}", pri, None))
    elif dp_raw is not None:
        # wrong-type dispatch_priority (not an object): total fallback, recorded
        rejected.append(RejectedValue("dispatch_priority", dp_raw, {}))

    # --- alphanumeric-bearing fields (Req 5.6) — SAFETY-CRITICAL ---
    # This set drives the field-keyed read-back gate (Fix 1). Coercion is total
    # AND type-safe: only a list/tuple/set of field ids is honored. A bare string
    # is REJECTED rather than iterated into single characters (which would feed
    # bogus one-char field ids to the safety gate — a silent-corruption footgun),
    # and any other wrong type is rejected rather than crashing. An empty result
    # is surfaced downstream (see alphanumeric_bearing_misconfigured / the file
    # loader), never treated as a benign "no fields need read-back".
    ab = raw.get("alphanumeric_bearing")
    if isinstance(ab, (list, tuple, set, frozenset)):
        alphanumeric_bearing = frozenset(str(x) for x in ab)
    else:
        alphanumeric_bearing = frozenset()
        if ab is not None:
            rejected.append(RejectedValue("alphanumeric_bearing", ab, None))

    # --- prohibited-assertion patterns (Req 7.2) ---
    pp = raw.get("prohibited_patterns")
    if isinstance(pp, (list, tuple, set, frozenset)):
        prohibited_patterns = tuple(str(x) for x in pp)
    else:
        prohibited_patterns = ()
        if pp is not None:
            rejected.append(RejectedValue("prohibited_patterns", pp, ()))

    # --- unmapped-context retention bound (Req 4.3/4.4) ---
    # Total fallback like every other field. The item cap is primary; an
    # out-of-range or wrong-type value falls back to the default and is recorded.
    uci = raw.get("unmapped_context_max_items")
    if (isinstance(uci, int) and not isinstance(uci, bool)
            and UNMAPPED_CONTEXT_MIN_ITEMS <= uci <= UNMAPPED_CONTEXT_MAX_ITEMS_CAP):
        unmapped_context_max_items = uci
    else:
        unmapped_context_max_items = DEFAULT_UNMAPPED_CONTEXT_MAX_ITEMS
        if uci is not None:
            rejected.append(RejectedValue(
                "unmapped_context_max_items", uci, DEFAULT_UNMAPPED_CONTEXT_MAX_ITEMS))
    # optional secondary char cap; default None (item cap is the primary bound)
    ucc = raw.get("unmapped_context_max_chars")
    if isinstance(ucc, int) and not isinstance(ucc, bool) and ucc > 0:
        unmapped_context_max_chars: int | None = ucc
    else:
        unmapped_context_max_chars = None
        if ucc is not None:
            rejected.append(RejectedValue("unmapped_context_max_chars", ucc, None))

    # --- model id (Req 2.5, 2.6) ---
    model_id = raw.get("model_id") or DEFAULT_MODEL_ID

    diarization_caveat = raw.get(
        "diarization_caveat",
        "Attribution derived from speaker diarization; accuracy on real PSAP "
        "audio is unmeasured and weaker than channel-identification.",
    )
    default_incident_type = raw.get("default_incident_type", "unknown")

    return Config(
        stabilization_level=stabilization_level,
        retention_days=retention_days,
        veto_threshold=veto_threshold,
        deflection_window_s=deflection_window_s,
        dispatch_priority=dispatch_priority,
        alphanumeric_bearing=alphanumeric_bearing,
        prohibited_patterns=prohibited_patterns,
        model_id=model_id,
        diarization_caveat=diarization_caveat,
        default_incident_type=default_incident_type,
        unmapped_context_max_items=unmapped_context_max_items,
        unmapped_context_max_chars=unmapped_context_max_chars,
        rejected=tuple(rejected),
    )


# ---------------------------------------------------------------------------
# PSAP file-loading layer (Task: PSAP-tunable configuration FILE loading)
#
# This layer is a THIN reader in front of the existing load_config. It parses a
# JSON file to a dict and hands that dict to load_config unchanged, so EVERY
# total-fallback and fail-closed semantic already proven for load_config is
# preserved verbatim:
#   - veto_threshold stays fail-closed (None) on absent/out-of-range — the file
#     layer adds NO numeric default and cannot open the write path;
#   - every other bad/missing/wrong-type value falls back to its default plus a
#     RejectedValue record;
#   - the function NEVER raises. A missing file or malformed JSON yields a valid,
#     all-defaults (or partially-applied) Config plus a RejectedValue record
#     describing what went wrong. Fail-safe: the copilot always gets a Config.
#
# SAFETY DECISION — absent/empty alphanumeric_bearing (documented, deliberate):
#   config.alphanumeric_bearing is the SOLE source of truth that drives the
#   field-keyed read-back gate (Fix 1). It flows into
#   extractor.build_candidate(field_alphanumeric_bearing=(fid in
#   alphanumeric_fields)); a field absent from this set is treated as NOT
#   alphanumeric-bearing, so its field-keyed read-back gate is OFF and only the
#   weaker value-shape catch remains — which is exactly what misses the
#   confident-wrong all-digit case ("six B" -> "60" @ 0.9972).
#
#   Therefore an ABSENT or EMPTY alphanumeric_bearing set is NOT read as a benign
#   "no fields need read-back". It is a MISCONFIGURATION we surface LOUDLY:
#     (a) the set is loaded faithfully (load_config already does this), AND
#     (b) load_config_from_file emits a distinct RejectedValue with
#         key="alphanumeric_bearing" and applied=None whenever the resulting set
#         is empty (whether the key was absent, an empty list, or held only
#         values that stringified away).
#   We fail toward MORE protection: alphanumeric_bearing_misconfigured(cfg)
#   lets deployment wiring detect this and refuse to open the write path
#   (force field-tracking-only), rather than run with every read-back gate
#   silently disabled. We deliberately do NOT invent a default field set here:
#   fabricating field ids would be its own safety footgun (a gate keyed on the
#   wrong ids protects nothing and hides the misconfiguration).
#
# Requirements: 1.3, 1.4, 2.5, 3.4, 3.8, 5.6, 5.10, 11.5, 11.6
# ---------------------------------------------------------------------------

# The distinct RejectedValue key used to flag a missing/unreadable config file.
CONFIG_FILE_KEY = "config_file"
# The RejectedValue key used to flag an empty/absent alphanumeric_bearing set.
ALPHANUMERIC_BEARING_KEY = "alphanumeric_bearing"


def alphanumeric_bearing_misconfigured(cfg: Config) -> bool:
    """True when the loaded Config has NO alphanumeric-bearing fields declared.

    This is a safety signal, not a style check: with an empty set, the
    field-keyed read-back gate fires for no field, so every alphanumeric value
    depends on the weaker value-shape catch alone. Deployment wiring SHOULD treat
    True as fail-closed (refuse the write path / force field-tracking-only).
    """
    return len(cfg.alphanumeric_bearing) == 0


def load_config_from_file(path: str | Path) -> Config:
    """Read a JSON config file and build a Config through the existing
    load_config, preserving ALL total-fallback and fail-closed semantics.

    Total and fail-safe by construction:
      - missing / unreadable file  -> all defaults + RejectedValue(config_file, ...)
      - malformed JSON             -> all defaults + RejectedValue(config_file, ...)
      - JSON that is not an object -> all defaults + RejectedValue(config_file, ...)
      - well-formed object         -> load_config(obj); bad values recorded, the
                                       veto threshold stays fail-closed.
    In every branch a valid Config is returned and no exception escapes.

    On top of load_config, this function ALWAYS appends a RejectedValue with
    key="alphanumeric_bearing" (applied=None) when the resulting
    alphanumeric_bearing set is empty, so an absent/empty read-back field set is
    surfaced loudly rather than silently accepted. See the module-level SAFETY
    DECISION note.
    """
    p = Path(path)
    file_reject: RejectedValue | None = None
    raw: dict[str, Any]

    try:
        text = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        raw = {}
        file_reject = RejectedValue(CONFIG_FILE_KEY, str(p), None)  # absent -> defaults
    except OSError as exc:
        raw = {}
        file_reject = RejectedValue(CONFIG_FILE_KEY, f"{p}: {exc}", None)
    else:
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, ValueError) as exc:
            raw = {}
            file_reject = RejectedValue(CONFIG_FILE_KEY, f"{p}: parse error: {exc}", None)
        else:
            if isinstance(parsed, dict):
                raw = parsed
            else:
                # valid JSON but not an object (e.g. a list or scalar): total fallback
                raw = {}
                file_reject = RejectedValue(
                    CONFIG_FILE_KEY, f"{p}: top-level JSON is {type(parsed).__name__}, not object", None
                )

    cfg = load_config(raw)

    extra: list[RejectedValue] = []
    if file_reject is not None:
        extra.append(file_reject)
    # SAFETY: surface an empty read-back field set loudly (fail toward protection).
    if alphanumeric_bearing_misconfigured(cfg):
        supplied = raw.get(ALPHANUMERIC_BEARING_KEY, None)
        extra.append(RejectedValue(ALPHANUMERIC_BEARING_KEY, supplied, None))

    if extra:
        cfg = replace(cfg, rejected=cfg.rejected + tuple(extra))
    return cfg
