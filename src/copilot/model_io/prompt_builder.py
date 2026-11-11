"""Prompt_Builder: a hashed cached prefix + a per-Turn variable block.

The cached prefix is byte-identical for the whole call (Req 2.3). It carries the
FULL field vocabulary across ALL configured incident types, precisely so a
mid-call incident-type change (Req 3.12) does not change the prefix. The prefix
is assembled once at call start and hashed; assert_prefix() re-checks the hash on
every Turn and fails Turn construction on mismatch rather than silently
re-priming the cache with a different prefix.

The variable block is rebuilt each Turn and carries the active field set, the
Field_State digest, the Open_Field_List, retained unmapped context, the previous
Suggested_Line (labelled non-authoritative), and the Transcript_Item delta.

Requirements: 2.3, 3.12
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Mapping, Sequence

from ..models import FieldState, RequiredFieldSet, TranscriptItem


@dataclass(frozen=True)
class CachedPrefix:
    text: str
    digest: str


# Fix 3 (CAPABILITY): concrete grammar conditioning for the CAND/STATE/LINE
# response grammar the Response_Reader parses. The reader is line-oriented and
# text-tagged (NOT JSON), so grammar conditioning is done in-prompt with an exact
# format spec plus concrete few-shot examples, rather than Bedrock tool-use
# (which emits JSON and would require rewriting the reader and its property
# suite). A bare prose spec ("CAND/STATE/LINE grammar") gave nova-micro nothing
# to imitate and it free-formed, faulting the reader. This spec is deterministic
# text, so it stays inside the byte-identical cached prefix (Req 2.3).
DEFAULT_GRAMMAR_SPEC = """\
Output EXACTLY three sections in this order and NOTHING else. No prose, no
markdown, no preamble. Every tag on its own line.

<CANDIDATES>
CAND field=<field_id> class=writable value=<text> cites=<item_id[,item_id...]> conf=<float[,float...]>
CAND field=<field_id> class=vetoed value=<text> cites=<item_id> conf=<float> reason=low_conf
CAND field=<field_id> class=ambiguous readings=<A|B[|C]> cites=<item_id> conf=<float>
CTX text=<unmapped caller fact>
</CANDIDATES>
<STATE>
FIELD field=<field_id> state=<asked-and-answered|asked-and-deflected|never-asked> cites=<item_id[,item_id...]>
</STATE>
<LINE form=<question|restatement|none> field=<field_id_or_-> cites=<item_id_or_empty> attempts=<1-3>>
<one echo-only line: a question for ONE open field OR a restatement of a ch_1 fact; <=25 words>
</LINE>

RULES:
- class=writable carries value= ; class=vetoed carries value= and reason= ;
  class=ambiguous carries readings= (pipe-separated) and NO value= slot.
- Emit one CAND per field present in the DELTA. If no candidate, emit zero CAND
  lines but STILL emit the empty <CANDIDATES></CANDIDATES> section.
- Always emit all three sections, even when empty. LINE with form=none carries an
  empty body but the <LINE ...> and </LINE> tags must both appear.
- Never assert dispatch status, unit assignment, or arrival time in the LINE.

EXAMPLE 1 (a writable street plus a question for the open apartment field):
<CANDIDATES>
CAND field=street_name class=writable value=Maple Street cites=i2 conf=0.95
</CANDIDATES>
<STATE>
FIELD field=street_name state=asked-and-answered cites=i2
FIELD field=apartment state=never-asked cites=
</STATE>
<LINE form=question field=apartment cites= attempts=1>
What is the apartment number?
</LINE>

EXAMPLE 2 (an alphanumeric apartment heard with confidence, restated for read-back):
<CANDIDATES>
CAND field=apartment class=writable value=6B cites=i5 conf=0.91
</CANDIDATES>
<STATE>
FIELD field=apartment state=asked-and-answered cites=i5
</STATE>
<LINE form=restatement field=apartment cites=i5 attempts=1>
I have apartment 6 B, is that correct?
</LINE>

EXAMPLE 3 (nothing new this turn: empty candidates, no line):
<CANDIDATES>
</CANDIDATES>
<STATE>
FIELD field=street_name state=never-asked cites=
</STATE>
<LINE form=none field=- cites= attempts=1>
</LINE>

EXAMPLE 4 (a turn where the caller answers several NON-location fields at once:
emit a CAND for EVERY active field the caller gives a value for -- nature,
descriptions, vehicles, and names, not only the location/ID fields -- and carry
the COMPLETE value phrase, never a single token. field_ids here are
illustrative; always use the ACTIVE incident's fields):
<CANDIDATES>
CAND field=street_name class=writable value=1420 Maple Street cites=i7 conf=0.97
CAND field=nature class=writable value=burglary in progress cites=i7 conf=0.94
CAND field=suspect_description class=writable value=tall man in a dark hoodie cites=i8 conf=0.92
CAND field=vehicle class=writable value=black pickup truck cites=i9 conf=0.90
CAND field=caller_name class=writable value=Sarah Coleman cites=i10 conf=0.96
</CANDIDATES>
<STATE>
FIELD field=nature state=asked-and-answered cites=i7
FIELD field=suspect_description state=asked-and-answered cites=i8
FIELD field=vehicle state=asked-and-answered cites=i9
FIELD field=caller_name state=asked-and-answered cites=i10
</STATE>
<LINE form=question field=weapon cites= attempts=1>
Was a weapon involved?
</LINE>"""


def build_prefix(
    *,
    all_incident_field_vocab: Mapping[str, Sequence[str]],
    veto_threshold: float | None,
    deflection_window_s: float,
    grammar_spec: str = DEFAULT_GRAMMAR_SPEC,
) -> CachedPrefix:
    """Assemble the byte-identical prefix once at call start and hash it.

    all_incident_field_vocab is sorted deterministically so the prefix is stable
    regardless of dict insertion order.
    """
    lines = [
        "ROLE: 911 call-state model. Four responsibilities in one response: "
        "Extractor, Verifier, Gap_Tracker, Phraseology.",
        "PHRASEOLOGY: echo-only. A line is EITHER a question for one open field "
        "OR a restatement of a ch_1 fact. Max 25 words. Never assert dispatch "
        "status, unit assignment, or arrival time.",
        "VERIFIER: classify each candidate writable | vetoed | ambiguous from "
        "cited text + per-item confidence only. Never consult audio.",
        "NORMALIZATION: reformat spoken content only; never reinterpret the audio.",
        f"VETO_THRESHOLD={veto_threshold}",
        f"DEFLECTION_WINDOW_S={deflection_window_s}",
        "GRAMMAR:",
        grammar_spec,
        "FIELD_VOCABULARY (all incident types):",
    ]
    for incident in sorted(all_incident_field_vocab):
        fields = ",".join(all_incident_field_vocab[incident])
        lines.append(f"  {incident}: {fields}")
    text = "\n".join(lines)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return CachedPrefix(text=text, digest=digest)


def assert_prefix(prefix: CachedPrefix) -> None:
    """Re-hash and compare. Raises on drift (Req 2.3)."""
    recomputed = hashlib.sha256(prefix.text.encode("utf-8")).hexdigest()
    if recomputed != prefix.digest:
        raise ValueError("cached prefix hash mismatch; Turn construction failed")


def build_variable(
    *,
    required: RequiredFieldSet,
    states: Mapping[str, FieldState],
    open_field_list: Sequence[str],
    unmapped_context: Sequence[str],
    previous_line: str | None,
    delta: Sequence[TranscriptItem],
) -> str:
    """Rebuild the per-Turn variable block."""
    lines = [f"ACTIVE_INCIDENT={required.incident_type}"]
    lines.append("FIELDS(priority order):")
    for d in required.descriptors:
        lines.append(f"  {d.field_id} priority={d.dispatch_priority}")
    lines.append("STATE:")
    for fid, fs in states.items():
        cites = ",".join(fs.citing_item_ids)
        lines.append(f"  {fid}={fs.state} cites={cites}")
    lines.append("OPEN_FIELDS=" + ",".join(open_field_list))
    lines.append("UNMAPPED_CONTEXT=" + " | ".join(unmapped_context))
    lines.append(f"PREVIOUS_LINE(non-authoritative)={previous_line or ''}")
    lines.append("DELTA:")
    for it in delta:
        mark = "partial" if it.stabilized_partial else "final"
        lines.append(
            f"  [{it.item_id}] ch={it.channel} conf={it.confidence} "
            f"start={it.start_s} end={it.end_s} {mark} text={it.text!r}"
        )
    return "\n".join(lines)
