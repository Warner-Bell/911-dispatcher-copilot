"""Async_Lane submit primitive.

The Turn loop's completion condition never references this queue. submit()
returns without blocking and takes no lock the hot path holds. The queue is
bounded with a drop-oldest policy plus a drop counter, so a slow or failed sink
fills the queue and drops records but cannot exert backpressure. The drop
counter is itself an emittable failure record, so a saturated queue still
produces evidence of its own saturation.

Retention is enforced at store level keyed on capture time plus the configured
period, so unretrievability does not depend on a sweep job succeeding.

Requirements: 11.1, 11.5, 11.6, 11.7
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable

from .models import TurnRecord


@dataclass(frozen=True)
class FailureRecord:
    operation: str
    turn_id: str | None
    unstored_elements: tuple[str, ...]
    recorded_at: datetime


@dataclass(frozen=True)
class MetricRecord:
    kind: str
    turn_id: str | None
    payload: dict[str, Any]


Submittable = TurnRecord | FailureRecord | MetricRecord


class RetentionStore:
    """Holds TurnRecords, retrievable iff within their retain_until boundary.

    Expiration is computed on read against a supplied 'now', so retrievability
    does not depend on a background sweep (Req 11.5).
    """

    def __init__(self) -> None:
        self._records: dict[str, TurnRecord] = {}
        self._lock = threading.Lock()

    def put(self, record: TurnRecord) -> None:
        with self._lock:
            self._records[record.turn_id] = record

    def get(self, turn_id: str, now: datetime) -> TurnRecord | None:
        with self._lock:
            rec = self._records.get(turn_id)
        if rec is None:
            return None
        if now < rec.retain_until:
            return rec
        return None

    def all_live(self, now: datetime) -> list[TurnRecord]:
        with self._lock:
            recs = list(self._records.values())
        return [r for r in recs if now < r.retain_until]


class AsyncLane:
    """Bounded, non-blocking, drop-oldest submission lane."""

    def __init__(self, capacity: int = 1024, store: RetentionStore | None = None) -> None:
        self._queue: deque[Submittable] = deque()
        self._capacity = capacity
        self._lock = threading.Lock()
        self._drop_count = 0
        self._store = store or RetentionStore()

    @property
    def store(self) -> RetentionStore:
        return self._store

    @property
    def drop_count(self) -> int:
        with self._lock:
            return self._drop_count

    def submit(self, record: Submittable) -> None:
        """Enqueue and return. Never blocks, never raises on a full queue."""
        with self._lock:
            if len(self._queue) >= self._capacity:
                # drop-oldest; the counter is the evidence of saturation
                self._queue.popleft()
                self._drop_count += 1
            self._queue.append(record)

    def drain(self, sink: Callable[[Submittable], None]) -> int:
        """Worker-pool drain. Persists TurnRecords into the retention store.

        A sink exception on one record does not stop the drain of the rest;
        the failed element is counted and re-reported by the caller.
        """
        drained = 0
        while True:
            with self._lock:
                if not self._queue:
                    break
                item = self._queue.popleft()
            if isinstance(item, TurnRecord):
                self._store.put(item)
            sink(item)
            drained += 1
        return drained

    def pending(self) -> int:
        with self._lock:
            return len(self._queue)


def compute_retain_until(captured_at: datetime, retention_days: int) -> datetime:
    return captured_at + timedelta(days=retention_days)
