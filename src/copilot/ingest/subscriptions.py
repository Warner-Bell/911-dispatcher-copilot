"""The two subscription paths (Req 1.7, 9.3).

subscribe_all feeds the Delta_Accumulator for prompt construction.
subscribe_ch0 is a low-latency path straight to the Coordinator's supersede
watch, bypassing the inference path entirely, so a Dispatcher utterance can stop
an in-flight line without waiting on anything in the inference path. The ch_0
path carries Stabilized_Partials, because Req 9.3 names them explicitly.
"""

from __future__ import annotations

from typing import Callable

from ..models import TranscriptItem

Sink = Callable[[TranscriptItem], None]


class Subscriptions:
    def __init__(self) -> None:
        self._all: list[Sink] = []
        self._ch0: list[Sink] = []

    def subscribe_all(self, sink: Sink) -> None:
        self._all.append(sink)

    def subscribe_ch0(self, sink: Sink) -> None:
        self._ch0.append(sink)

    def publish(self, item: TranscriptItem) -> None:
        # Fan out to all-subscribers always.
        for sink in self._all:
            sink(item)
        # ch_0 fast path: deliver ch_0 items (including stabilized partials) to
        # the supersede watch with no inference-path dependency.
        if item.channel == "ch_0":
            for sink in self._ch0:
                sink(item)
