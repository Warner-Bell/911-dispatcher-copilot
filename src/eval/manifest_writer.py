"""Manifest_Writer (Req 13.6, 13.7).

One declaration per seeded error in the order held, fixed attribute order,
conforming to the grammar for a Manifest holding >=1 seeded error. Byte-
deterministic: two invocations on the same Manifest produce identical documents.

Two distinct edge paths, kept separate:
  - A value containing a line terminator is OUTSIDE the writer's stated
    precondition and RAISES UnrepresentableManifest, rather than emitting an
    unparseable document.
  - A Manifest holding ZERO seeded errors is NOT an error: the writer RETURNS a
    document the Manifest_Parser rejects as a grammar violation (the empty
    declaration sequence — the document with no [error] block). Req 13.6 excludes
    this case from the round-trip properties; it is covered by a directed test.

Requirements: 13.6, 13.7
"""

from __future__ import annotations

from copilot.models import Manifest, SeededError


class UnrepresentableManifest(Exception):
    pass


def _check_no_line_terminator(se: SeededError) -> None:
    for attr in (se.error_class, se.affected_field_id, se.ground_truth_value, se.expected_response):
        if "\n" in attr or "\r" in attr:
            raise UnrepresentableManifest(
                "seeded-error value contains a line terminator; unrepresentable"
            )


def format(m: Manifest) -> str:
    """Format a Manifest into a document string.

    Zero seeded errors -> return the empty declaration sequence (a non-conforming
    document the parser rejects), NOT an exception.
    """
    if len(m.seeded_errors) == 0:
        return ""  # intentionally non-conforming; parser rejects at line 1

    blocks = []
    for se in m.seeded_errors:
        _check_no_line_terminator(se)
        blocks.append(
            "[error]\n"
            f"class = {se.error_class}\n"
            f"field = {se.affected_field_id}\n"
            f"truth = {se.ground_truth_value}\n"
            f"expect = {se.expected_response}\n"
        )
    return "".join(blocks)
