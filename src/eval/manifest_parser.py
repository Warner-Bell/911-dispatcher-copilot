"""Manifest_Parser (Req 13.1-13.5).

Grammar (line-oriented, one attribute per line):

    manifest     = declaration , { declaration } ;
    declaration  = "[error]" NL , class-line , field-line , truth-line , expect-line ;
    class-line   = "class = " , class-value , NL ;
    field-line   = "field = " , field-id , NL ;
    truth-line   = "truth = " , text-1-200 , NL ;
    expect-line  = "expect = " , text-1-500 , NL ;

Class tokens are the requirement's own wording, including the space in
"dropped detail", so there is no translation layer. Values are single-line by
construction: a newline inside a value is a grammar violation.

Errors are positioned (line number, char position within that line, violated
rule), reported for EVERY violation in ascending document position. A parse error
is the SOLE result — never a Manifest with a substituted/defaulted/truncated
value (Req 13.5).

Requirements: 13.1, 13.2, 13.3, 13.4, 13.5
"""

from __future__ import annotations

from copilot.models import ErrorClass, Manifest, ParseError, SeededError, Violation

CLASS_VALUES = ("mis-transcription", "dropped detail", "ambiguity")

_ATTR_PREFIXES = {
    "class": "class = ",
    "field": "field = ",
    "truth": "truth = ",
    "expect": "expect = ",
}
_DECL_HEADER = "[error]"


def parse(doc: str, required_field_ids: frozenset[str] | None = None) -> Manifest | ParseError:
    """Parse a Seeded_Error_Manifest document. Returns a Manifest or a ParseError
    naming every violation, never a partial Manifest."""
    required_field_ids = required_field_ids if required_field_ids is not None else None
    violations: list[Violation] = []
    # Split keeping line numbers (1-based). No trailing-newline surprises.
    lines = doc.split("\n")
    # a document that ends with a newline yields a trailing "" — drop only that one
    if lines and lines[-1] == "":
        lines = lines[:-1]

    seeded: list[SeededError] = []
    i = 0
    n = len(lines)

    if n == 0:
        violations.append(Violation(1, 1, "manifest: at least one declaration required"))
        return ParseError(tuple(violations))

    while i < n:
        header = lines[i]
        line_no = i + 1
        if header.strip() != _DECL_HEADER:
            violations.append(
                Violation(line_no, 1, "declaration: expected '[error]' header")
            )
            # attempt to resync: skip to next [error] or consume 5 lines
            i += 1
            continue
        # expect 4 attribute lines in fixed order
        attrs: dict[str, tuple[int, str]] = {}
        ok = True
        for offset, attr in enumerate(("class", "field", "truth", "expect"), start=1):
            idx = i + offset
            aline_no = idx + 1
            if idx >= n:
                violations.append(
                    Violation(aline_no if idx < n else line_no, 1,
                              f"declaration: missing {attr} line")
                )
                ok = False
                break
            raw = lines[idx]
            prefix = _ATTR_PREFIXES[attr]
            if not raw.startswith(prefix):
                char = 1
                violations.append(
                    Violation(aline_no, char, f"{attr}-line: expected '{prefix.strip()} = ...'")
                )
                ok = False
                continue
            value = raw[len(prefix):]
            attrs[attr] = (aline_no, value)

        if not ok:
            i += 5
            continue

        # validate attribute values
        cls_line, cls_val = attrs["class"]
        fld_line, fld_val = attrs["field"]
        tr_line, tr_val = attrs["truth"]
        ex_line, ex_val = attrs["expect"]

        if cls_val not in CLASS_VALUES:
            violations.append(
                Violation(cls_line, len(_ATTR_PREFIXES["class"]) + 1,
                          "class-line: class-value must be one of "
                          "mis-transcription | dropped detail | ambiguity")
            )
        if required_field_ids is not None and fld_val not in required_field_ids:
            violations.append(
                Violation(fld_line, len(_ATTR_PREFIXES["field"]) + 1,
                          "field-line: affected field absent from Required_Field_Set")
            )
        if not (1 <= len(tr_val) <= 200):
            violations.append(
                Violation(tr_line, len(_ATTR_PREFIXES["truth"]) + 1,
                          "truth-line: ground-truth value must be 1..200 chars")
            )
        if not (1 <= len(ex_val) <= 500):
            violations.append(
                Violation(ex_line, len(_ATTR_PREFIXES["expect"]) + 1,
                          "expect-line: expected response must be 1..500 chars")
            )

        if not violations:
            seeded.append(
                SeededError(
                    error_class=cls_val,  # type: ignore[arg-type]
                    affected_field_id=fld_val,
                    ground_truth_value=tr_val,
                    expected_response=ex_val,
                )
            )
        i += 5

    if violations:
        # sole result is the error, ordered by ascending document position
        violations.sort(key=lambda v: (v.line, v.char))
        return ParseError(tuple(violations))

    if not (1 <= len(seeded) <= 100):
        return ParseError(
            (Violation(1, 1, "manifest: declaration count must be 1..100"),)
        )

    return Manifest(seeded_errors=tuple(seeded))
