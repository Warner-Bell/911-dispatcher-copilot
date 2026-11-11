"""Mock_CAD: the demo's CAD sink, scheduled on the Audio_Clock (Requirement 13).

`schedule(attempt_id)` registers an answer due at `audio_pos_s + ack_delay_s`
(Requirement 13.2). A tick on the clock's 500 ms hook fires every due answer via
`on_answer(attempt_id, ok)` (Requirement 13.1). `arm_failure()` makes the next
answer `ok=False` then disarms (Requirement 13.3). The 5 s write timeout is
scheduled by the Server (task 5.2) but on the same clock hook.

Requirements: 13.1, 13.2, 13.3, 13.4
"""

from __future__ import annotations

from typing import Callable

from .clock import AudioClock


class MockCAD:
    """CAD stand-in answering on the audio clock."""

    def __init__(
        self,
        clock: AudioClock,
        ack_delay_s: float = 0.8,
        on_answer: Callable[[str, bool], None] | None = None,
    ) -> None:
        self._clock = clock
        self.ack_delay_s = ack_delay_s
        self._on_answer = on_answer or (lambda attempt_id, ok: None)
        # attempt_id -> due audio_pos_s
        self._due: dict[str, float] = {}
        self._armed_failure = False
        clock.on_tick.append(self._tick)

    def set_on_answer(self, on_answer: Callable[[str, bool], None]) -> None:
        self._on_answer = on_answer

    def schedule(self, attempt_id: str) -> None:
        """Register an answer due `ack_delay_s` of audio-clock time from now."""
        self._due[attempt_id] = self._clock.audio_pos_s + self.ack_delay_s

    def arm_failure(self) -> None:
        """Make the next answer carry ok=False, then disarm (Requirement 13.3)."""
        self._armed_failure = True

    @property
    def pending(self) -> bool:
        """True while an answer is scheduled but not yet fired."""
        return bool(self._due)

    def _tick(self, audio_pos_s: float) -> None:
        """Fire every answer whose due time has arrived (Requirement 13.1)."""
        due_now = [aid for aid, due in self._due.items() if audio_pos_s >= due]
        # deterministic order by due time then id
        due_now.sort(key=lambda aid: (self._due[aid], aid))
        for aid in due_now:
            del self._due[aid]
            ok = True
            if self._armed_failure:
                ok = False
                self._armed_failure = False
            self._on_answer(aid, ok)
