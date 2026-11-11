"""Prohibited-assertion screen (Req 7.2, 7.9).

A deterministic host-side pattern set over dispatch-status, unit-assignment, and
arrival-time phrasing, applied to each completed word before display, so no
prohibited word is ever painted rather than merely no complete prohibited line
being finalized. A match triggers abort_line(prohibited_assertion), the same code
path as the ch_0 supersede stop.

The screen is applied to the accumulated line text (words released so far plus
the newly completed word), because a prohibited phrase spans multiple words
("officers are en route"). Matching the running prefix means the abort fires on
the word that first completes a prohibited phrase, before it is displayed.
"""

from __future__ import annotations

import re

# Default pattern set. Configurable via config.prohibited_patterns; these are the
# baseline dispatch-status / unit-assignment / arrival-time phrasings.
DEFAULT_PROHIBITED_PATTERNS = (
    r"\bofficers?\s+are\s+en\s+route\b",
    r"\bunits?\s+(are\s+)?(en\s+route|dispatched|responding|on\s+the\s+way)\b",
    r"\ben\s+route\b",
    r"\bdispatch(ed|ing)?\b",
    r"\bon\s+the\s+way\b",
    r"\bresponding\b",
    r"\barriv(e|ing|al)\b",
    r"\bhelp\s+is\s+(coming|on\s+the\s+way)\b",
    r"\bminutes?\s+(away|out)\b",
    r"\bwill\s+arrive\b",
)


class ProhibitedScreen:
    def __init__(self, patterns: tuple[str, ...] | None = None) -> None:
        pats = patterns if patterns else DEFAULT_PROHIBITED_PATTERNS
        self._regexes = [re.compile(p, re.IGNORECASE) for p in pats]

    def is_prohibited(self, running_text: str) -> bool:
        """True if the accumulated line text contains any prohibited phrase."""
        for rx in self._regexes:
            if rx.search(running_text):
                return True
        return False
