"""Response_Reader state machine (Req 2.2, 2.8, 8.2, 10.2).

Modes: BUFFER, RELAY, DONE, ABORTED, FAULTED.

In BUFFER nothing reaches the screen; CAND/CTX/FIELD lines accumulate. On parsing
the LINE header the reader switches to RELAY; from that point every byte until
</LINE> is line text, so line tokens are distinguished from field data by
POSITION relative to the header, with no content inspection and no parse.

The relay unit is a COMPLETED WORD, not a raw token. The reader holds at most one
incomplete word: a word is released when the whitespace terminating it arrives,
when </LINE> arrives, or when the stream ends. Each released word passes the
prohibited-assertion screen (against the running line text) before display; a
match triggers abort_line(prohibited_assertion).

A second <LINE opener triggers abort_line(second_LINE_block): buffer the full
candidate set, rank per Req 8.2 (done by the Coordinator), display the winner.
Never relay the first block and replace it later.

Classification: COMPLETE | FAULTED | ABORTED. FAULTED covers inference error,
2-second overrun, a response missing any of the four outputs, and section-framing
grammar violation.

This reader is fed the raw token stream and a word sink (the Coordinator's relay
callback). It does NOT own the supersede watch or the timers; the Coordinator
drives abort_line for ch_0 supersede.

Requirements: 2.2, 2.8, 8.2, 10.2
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterator

from .response_grammar import (
    ParsedCandidate,
    ParsedLineHeader,
    ParsedResponse,
    parse_cand_line,
    parse_line_header,
)
from ..phraseology.screen import ProhibitedScreen


class ReaderMode(Enum):
    BUFFER = "BUFFER"
    RELAY = "RELAY"
    DONE = "DONE"
    ABORTED = "ABORTED"
    FAULTED = "FAULTED"


class AbortReason(Enum):
    CH0_SUPERSEDE = "ch_0_supersede"
    PROHIBITED_ASSERTION = "prohibited_assertion"
    SECOND_LINE_BLOCK = "second_LINE_block"


@dataclass
class ReaderOutcome:
    mode: ReaderMode
    parsed: ParsedResponse
    relayed_words: list[str] = field(default_factory=list)
    abort_reason: AbortReason | None = None
    fault_reason: str | None = None
    line_text: str = ""


WordSink = Callable[[str], None]


class ResponseReader:
    """Consumes a token stream and drives word-level relay.

    Sections are delimited by <CANDIDATES>...</CANDIDATES>, <STATE>...</STATE>,
    and <LINE ...>...</LINE>. Within CANDIDATES, CAND/CTX lines; within STATE,
    FIELD lines. The reader is line-buffered for the structured sections and
    switches to byte/word relay inside LINE.
    """

    def __init__(
        self,
        word_sink: WordSink | None = None,
        screen: ProhibitedScreen | None = None,
    ) -> None:
        self._sink = word_sink or (lambda w: None)
        self._screen = screen or ProhibitedScreen()

    def read(self, tokens: Iterator[str]) -> ReaderOutcome:
        parsed = ParsedResponse()
        mode = ReaderMode.BUFFER
        buf = ""  # structured-section line buffer
        relay_word = ""  # incomplete word during RELAY
        relayed: list[str] = []
        line_text = ""  # running relayed line text (for the screen)
        saw_candidates_close = False
        saw_state_close = False
        line_open = False
        abort_reason: AbortReason | None = None

        def flush_word(final: bool = False) -> bool:
            """Release the current word if complete. Returns False if aborted."""
            nonlocal relay_word, line_text
            if not relay_word:
                return True
            candidate_line = (line_text + " " + relay_word).strip()
            if self._screen.is_prohibited(candidate_line):
                return False  # signal prohibited abort
            self._sink(relay_word)
            relayed.append(relay_word)
            line_text = candidate_line
            relay_word = ""
            return True

        stream = _CharStream(tokens)
        for ch in stream:
            if mode is ReaderMode.RELAY:
                # look for closing </LINE>
                if ch == "<" and stream.startswith("/LINE>"):
                    stream.consume("/LINE>")
                    if relay_word and not flush_word(final=True):
                        abort_reason = AbortReason.PROHIBITED_ASSERTION
                        mode = ReaderMode.ABORTED
                        break
                    mode = ReaderMode.DONE
                    continue
                if ch == "<" and stream.startswith("LINE"):
                    # second LINE block
                    abort_reason = AbortReason.SECOND_LINE_BLOCK
                    mode = ReaderMode.ABORTED
                    break
                if ch.isspace():
                    if not flush_word():
                        abort_reason = AbortReason.PROHIBITED_ASSERTION
                        mode = ReaderMode.ABORTED
                        break
                else:
                    relay_word += ch
                continue

            # BUFFER mode: accumulate into buf, split on newlines
            buf += ch
            while "\n" in buf:
                raw_line, buf = buf.split("\n", 1)
                line = raw_line.strip()
                if not line:
                    continue
                if line.startswith("<LINE"):
                    header_body = line[len("<LINE") :].rstrip(">").strip()
                    parsed.line_header = parse_line_header(header_body)
                    line_open = True
                    mode = ReaderMode.RELAY
                    # anything already after this line in buf belongs to relay;
                    # handled by the outer loop switching modes
                    break
                if line in ("<CANDIDATES>", "<STATE>"):
                    continue
                if line == "</CANDIDATES>":
                    saw_candidates_close = True
                    continue
                if line == "</STATE>":
                    saw_state_close = True
                    continue
                if line.startswith("CAND "):
                    pc = parse_cand_line(line[len("CAND ") :])
                    parsed.candidates.append(pc)
                    if pc.grammar_violation:
                        parsed.violations.append(pc.grammar_violation)
                elif line.startswith("CTX "):
                    parsed.unmapped_context.append(line[len("CTX text=") :] if line.startswith("CTX text=") else line[len("CTX ") :])
                elif line.startswith("FIELD "):
                    kv = {}
                    for tok in line[len("FIELD ") :].split():
                        if "=" in tok:
                            k, v = tok.split("=", 1)
                            kv[k] = v
                    parsed.state_lines.append(
                        (kv.get("field", ""), kv.get("state", ""),
                         tuple(c for c in kv.get("cites", "").split(",") if c))
                    )
            if mode is ReaderMode.RELAY:
                # switch mid-buffer: remaining buf is start of line text
                remaining = buf
                buf = ""
                for rch in remaining:
                    if rch.isspace():
                        if not flush_word():
                            abort_reason = AbortReason.PROHIBITED_ASSERTION
                            mode = ReaderMode.ABORTED
                            break
                    else:
                        relay_word += rch
                if mode is ReaderMode.ABORTED:
                    break

        # stream ended
        if mode is ReaderMode.RELAY:
            # stream ended before </LINE> -> FAULTED (Req 2.8)
            mode = ReaderMode.FAULTED
            return ReaderOutcome(
                mode=mode, parsed=parsed, relayed_words=relayed,
                fault_reason="stream ended before </LINE>", line_text=line_text,
            )

        if mode is ReaderMode.ABORTED:
            return ReaderOutcome(
                mode=mode, parsed=parsed, relayed_words=relayed,
                abort_reason=abort_reason, line_text=line_text,
            )

        # DONE or BUFFER: verify all four outputs present for COMPLETE
        missing = []
        if not saw_candidates_close and not parsed.candidates and not parsed.unmapped_context:
            missing.append("CANDIDATES")
        if not saw_state_close and not parsed.state_lines:
            missing.append("STATE")
        if parsed.line_header is None:
            missing.append("LINE")
        if missing:
            return ReaderOutcome(
                mode=ReaderMode.FAULTED, parsed=parsed, relayed_words=relayed,
                fault_reason=f"missing outputs: {','.join(missing)}", line_text=line_text,
            )

        return ReaderOutcome(
            mode=ReaderMode.DONE, parsed=parsed, relayed_words=relayed,
            line_text=line_text,
        )


class _CharStream:
    """Character stream over a token iterator with limited lookahead."""

    def __init__(self, tokens: Iterator[str]) -> None:
        self._buf = ""
        self._it = iter(tokens)
        self._exhausted = False

    def _fill(self, n: int) -> None:
        while len(self._buf) < n and not self._exhausted:
            try:
                self._buf += next(self._it)
            except StopIteration:
                self._exhausted = True

    def __iter__(self):
        return self

    def __next__(self) -> str:
        self._fill(1)
        if not self._buf:
            raise StopIteration
        ch = self._buf[0]
        self._buf = self._buf[1:]
        return ch

    def startswith(self, s: str) -> bool:
        self._fill(len(s))
        return self._buf.startswith(s)

    def consume(self, s: str) -> None:
        self._fill(len(s))
        if self._buf.startswith(s):
            self._buf = self._buf[len(s) :]
