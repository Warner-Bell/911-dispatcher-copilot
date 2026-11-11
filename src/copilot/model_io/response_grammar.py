"""Response grammar parser (Req 2.2, 5.4, 7.2).

Line-oriented, tagged, not JSON. Sections ordered CANDIDATES -> STATE -> LINE.
Three load-bearing rules:

  1. An `ambiguous` candidate has NO `value=` slot. A response supplying one is a
     grammar violation: the reader coerces that candidate to `vetoed` and records
     the violation. This makes Req 5.4's "mark no listed Normalization as
     selected" structural.
  2. Model-supplied `readings` ordering is DESTROYED on ingest (sorted
     lexicographically), so "first listed" cannot become a de facto default.
  3. `attempts` is read from the LINE header, never inferred.

A grammar violation in a CAND line does NOT fault the whole Turn (coerce to
vetoed, record, continue). A violation in the section framing DOES fault.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ParsedCandidate:
    field_id: str
    classification: str  # writable | vetoed | ambiguous (post-coercion)
    value: str | None
    readings: tuple[str, ...]
    cites: tuple[str, ...]
    conf: tuple[float | None, ...]
    veto_reason: str | None
    grammar_violation: str | None = None  # set if coerced


@dataclass
class ParsedLineHeader:
    form: str  # question | restatement | none
    field_id: str | None
    cites: tuple[str, ...]
    attempts: int


@dataclass
class ParsedResponse:
    candidates: list[ParsedCandidate] = field(default_factory=list)
    unmapped_context: list[str] = field(default_factory=list)
    state_lines: list[tuple[str, str, tuple[str, ...]]] = field(default_factory=list)
    line_header: ParsedLineHeader | None = None
    violations: list[str] = field(default_factory=list)


# Known keys across the CAND and LINE-header grammars. A token that is not a
# known key= pair is treated as a continuation of the preceding key's value, so
# a space-bearing value (e.g. `value=1420 Maple Street`) is preserved intact
# instead of truncating at the first space. Single-token values are unchanged.
_KNOWN_KEYS = frozenset(
    {"field", "class", "value", "cites", "conf", "reason", "readings", "form", "attempts"}
)


def _parse_kv(tokens: list[str]) -> dict[str, str]:
    kv: dict[str, str] = {}
    cur: str | None = None
    for t in tokens:
        k = t.split("=", 1)[0] if "=" in t else None
        if k in _KNOWN_KEYS:
            _, v = t.split("=", 1)
            kv[k] = v
            cur = k
        elif cur is not None:
            kv[cur] = f"{kv[cur]} {t}"
    return kv


def _parse_conf(raw: str) -> tuple[float | None, ...]:
    out: list[float | None] = []
    for part in raw.split(","):
        part = part.strip()
        if part == "" or part.lower() == "none":
            out.append(None)
        else:
            try:
                out.append(float(part))
            except ValueError:
                out.append(None)
    return tuple(out)


def parse_cand_line(body: str) -> ParsedCandidate:
    """Parse one CAND line. Coerces an ambiguous+value violation to vetoed."""
    kv = _parse_kv(body.split())
    field_id = kv.get("field", "")
    cls = kv.get("class", "")
    cites = tuple(c for c in kv.get("cites", "").split(",") if c)
    conf = _parse_conf(kv.get("conf", ""))
    veto_reason = kv.get("reason")

    if cls == "ambiguous":
        if "value" in kv:
            # grammar violation: no value slot on ambiguous -> coerce to vetoed
            return ParsedCandidate(
                field_id=field_id, classification="vetoed", value=None,
                readings=(), cites=cites, conf=conf, veto_reason="threshold_invalid",
                grammar_violation="value= on ambiguous candidate",
            )
        # readings ordering destroyed on ingest (sorted)
        raw_readings = kv.get("readings", "")
        readings = tuple(sorted(r for r in raw_readings.split("|") if r))
        return ParsedCandidate(
            field_id=field_id, classification="ambiguous", value=None,
            readings=readings, cites=cites, conf=conf, veto_reason=None,
        )
    if cls == "writable":
        return ParsedCandidate(
            field_id=field_id, classification="writable", value=kv.get("value"),
            readings=(), cites=cites, conf=conf, veto_reason=None,
        )
    # vetoed (or unknown class coerced to vetoed)
    violation = None if cls == "vetoed" else f"unknown class {cls!r}"
    return ParsedCandidate(
        field_id=field_id, classification="vetoed", value=kv.get("value"),
        readings=(), cites=cites, conf=conf, veto_reason=veto_reason or "low_conf",
        grammar_violation=violation,
    )


def parse_line_header(header_body: str) -> ParsedLineHeader:
    kv = _parse_kv(header_body.split())
    form = kv.get("form", "none")
    fid = kv.get("field")
    if fid in ("-", "", None):
        fid = None
    cites = tuple(c for c in kv.get("cites", "").split(",") if c)
    try:
        attempts = int(kv.get("attempts", "1"))
    except ValueError:
        attempts = 1
    attempts = max(1, min(3, attempts))  # bounded 1..3 (Req 7.2)
    return ParsedLineHeader(form=form, field_id=fid, cites=cites, attempts=attempts)
