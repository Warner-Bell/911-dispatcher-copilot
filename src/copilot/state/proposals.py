"""Reference proposal_builder (engine seam 2).

`build_proposals` maps a `ReaderOutcome`'s parsed STATE and CAND lines into the
`StateProposal`s the Gap_Tracker reconciles. It is the A2 mapping the demo's
live Turn needs so the call-state board moves without the demo inventing
state-transition logic.

This is a REFERENCE implementation, not domain-complete: it applies the minimal
STATE-then-CAND rule the demo relies on (a STATE line whose value starts with
"asked" marks its field asked before any CAND line of the same outcome is
evaluated; each CAND line becomes one `StateProposal` on `ch_1`). A production
PSAP proposal builder would encode richer ask/answer detection. It performs no
network call and no model inference (Requirement 3.6).

The parsed shapes are read from `model_io/response_grammar.py` /
`response_reader.py` (verified 2026-09-10): `outcome.parsed.state_lines` is a
list of `(field_id, state, cites)` tuples; `outcome.parsed.candidates` is a list
of `ParsedCandidate` with `.field_id`, `.classification`, `.cites`.

Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7
"""

from __future__ import annotations

from ..model_io.response_reader import ReaderOutcome
from .gap_tracker import StateProposal


def build_proposals(outcome: ReaderOutcome, asked: set[str]) -> list[StateProposal]:
    """Map a ReaderOutcome to StateProposals (one per CAND line).

    `asked` is a mutable, caller-owned set that persists across Turns. Every STATE
    line whose state starts with "asked" adds its field to `asked` BEFORE any CAND
    line of this outcome is evaluated (Requirement 3.3), so `asked_on_ch0`
    reflects an ask seen in the same or an earlier Turn. Returns an empty list
    when there is no CAND line (Requirement 3.5).
    """
    parsed = outcome.parsed
    # STATE lines first: a state value starting with "asked" marks the field asked
    # (Requirement 3.3). state_lines entries are (field_id, state, cites) tuples.
    for field_id, state, _cites in parsed.state_lines:
        if state.startswith("asked"):
            asked.add(field_id)

    # One StateProposal per CAND line (Requirement 3.4).
    return [
        StateProposal(
            field_id=c.field_id,
            classification=c.classification,
            source_channel="ch_1",
            asked_on_ch0=c.field_id in asked,
            citing_item_ids=tuple(c.cites),
        )
        for c in parsed.candidates
    ]
