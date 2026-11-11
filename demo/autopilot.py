"""Autopilot: an optional, clearly labeled simulated dispatcher (Requirement 12).

Subscribes to the Event_Bus and acts ONLY by posting to `POST /readback` and
`POST /confirm` through an injected HTTP poster (Requirement 12.2); it holds no
`DispatcherUI`, `CADWriter`, or any other engine object and imports no engine
module (Requirement 12.7). Every request it posts carries `actor: "SIMULATED"`
(Requirement 12.6), so the board shows the gate being driven, never hidden.

Timing runs on the AUDIO clock, read from `clock` Events (never wall time):

- a `candidate` with `read_back_required` and not yet writable is answered with
  `POST /readback {outcome: "caller_confirmed"}` only after the next `final` on
  `ch_1` following that candidate (Requirement 12.3), or at the 15 s audio-clock
  mark if no such final arrives (Requirement 12.4);
- a `candidate` that is writable (initially, or on the Server's re-emit after a
  read-back opens the gate) is confirmed with `POST /confirm` after
  `confirm_delay_s` (default 3 s) of audio clock (Requirement 12.5).

Disabled unless `--autopilot` (Requirement 12.1): the runner constructs it only
when the flag is set and stamps `start.autopilot` so the `SIMULATED DISPATCHER`
badge is derivable from the start Event alone (Requirement 9.2).

The poster is `post(path, body)`; it may return an awaitable (the runner's poster
does HTTP in a thread and is scheduled on the loop) or complete synchronously
(a test's `TestClient.post`). A `refused` or a posted confirm closes the loop on
that candidate so the Autopilot never hammers the gate.

Requirements: 12.1-12.7, 9.2
"""

from __future__ import annotations

import asyncio
import inspect
import sys
from typing import Any, Callable

Poster = Callable[[str, dict], Any]

READBACK_TIMEOUT_S = 15.0
CONFIRM_DELAY_S = 3.0


class Autopilot:
    """Bus subscriber that drives the human controls over HTTP on the audio clock."""

    def __init__(
        self,
        bus,
        post: Poster,
        *,
        confirm_delay_s: float = CONFIRM_DELAY_S,
        readback_timeout_s: float = READBACK_TIMEOUT_S,
    ) -> None:
        self._post = post
        self.confirm_delay_s = confirm_delay_s
        self.readback_timeout_s = readback_timeout_s
        self._pos = 0.0  # audio_pos_s, from `clock` Events only
        # candidate_id -> audio_pos_s deadline for the 15 s read-back fallback
        self._awaiting_readback: dict[str, float] = {}
        # candidate_id -> audio_pos_s at which to post the confirm
        self._confirm_due: dict[str, float] = {}
        self._readback_posted: set[str] = set()
        self._closed: set[str] = set()  # confirmed or refused: never act again
        self._inflight = 0  # posts whose awaitable has not completed
        self.actions: list[tuple[str, dict]] = []  # everything posted, in order
        bus.subscribe(self.on_event)

    # --- bus ----------------------------------------------------------------

    @property
    def pending(self) -> bool:
        """True while a read-back fallback or a confirm is scheduled on the clock,
        or a post is still in flight (its server-side effects, e.g. the candidate
        re-emit that schedules the confirm, have not landed yet)."""
        return bool(self._awaiting_readback or self._confirm_due or self._inflight)

    def on_event(self, ev) -> None:
        kind, payload = ev.kind, ev.payload
        if kind == "clock":
            self._pos = float(payload.get("audio_pos_s", self._pos))
            self._tick()
        elif kind == "candidate":
            self._on_candidate(payload)
        elif kind == "final":
            if payload.get("lane") == "ch_1" and self._awaiting_readback:
                for cid in list(self._awaiting_readback):
                    self._fire_readback(cid)  # Requirement 12.3
        elif kind == "confirm":
            self._closed.add(payload.get("candidate_id"))
            self._confirm_due.pop(payload.get("candidate_id"), None)
        elif kind == "refused":
            cid = payload.get("candidate_id")
            self._closed.add(cid)
            self._confirm_due.pop(cid, None)
            self._awaiting_readback.pop(cid, None)

    def _on_candidate(self, payload: dict) -> None:
        cid = payload.get("candidate_id")
        if cid is None or cid in self._closed:
            return
        if payload.get("writable"):
            self._awaiting_readback.pop(cid, None)
            # schedule once; a re-emit does not restart the delay (Requirement 12.5)
            self._confirm_due.setdefault(cid, self._pos + self.confirm_delay_s)
        elif payload.get("read_back_required") and cid not in self._readback_posted:
            self._awaiting_readback.setdefault(cid, self._pos + self.readback_timeout_s)

    # --- clock --------------------------------------------------------------

    def _tick(self) -> None:
        for cid, deadline in list(self._awaiting_readback.items()):
            if self._pos >= deadline:
                self._fire_readback(cid)  # Requirement 12.4
        for cid, due in list(self._confirm_due.items()):
            if self._pos >= due and cid not in self._closed:
                del self._confirm_due[cid]
                self._send("/confirm", {"candidate_id": cid, "actor": "SIMULATED"})

    # --- actions ------------------------------------------------------------

    def _fire_readback(self, cid: str) -> None:
        self._awaiting_readback.pop(cid, None)
        if cid in self._readback_posted or cid in self._closed:
            return
        self._readback_posted.add(cid)
        self._send("/readback", {"candidate_id": cid, "outcome": "caller_confirmed",
                                 "actor": "SIMULATED"})

    def _send(self, path: str, body: dict) -> None:
        assert body["actor"] == "SIMULATED"  # Requirement 12.6, structurally
        self.actions.append((path, dict(body)))
        result = self._post(path, body)
        if inspect.isawaitable(result):
            self._inflight += 1

            async def _run():
                try:
                    await result
                finally:
                    self._inflight -= 1

            asyncio.ensure_future(_run())


def http_poster(base_url: str, loop: asyncio.AbstractEventLoop) -> Poster:
    """A poster that PUTs each request on the loop's default executor (urllib in a
    thread) so a bus callback never blocks the runner's event loop. Returns an
    awaitable per call; the Autopilot schedules it."""
    import json
    import urllib.error
    import urllib.request

    def _blocking_post(path: str, body: dict) -> int:
        req = urllib.request.Request(
            base_url.rstrip("/") + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status
        except urllib.error.HTTPError as exc:  # 409 refused is a normal answer
            return exc.code
        except (urllib.error.URLError, OSError) as exc:
            # never silent: a dead server means the Autopilot cannot act
            print(f"[autopilot] POST {path} failed: {exc}", file=sys.stderr, flush=True)
            return -1

    async def post(path: str, body: dict):
        return await loop.run_in_executor(None, _blocking_post, path, body)

    return post
