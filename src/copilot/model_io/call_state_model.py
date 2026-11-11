"""The single Call_State_Model invocation site (Req 2.1, 2.5, 2.6, 2.10).

invoke() wraps the streaming inference and is the ONLY place in the codebase
permitted to call it, so the exactly-one-per-Turn invariant is enforceable by
construction and countable per Turn. The model identifier is read from config at
call start and applied to every Turn; an absent or uninvokable identifier
substitutes Amazon Nova Micro and records the substitution in the Async_Lane.

The concrete Bedrock ConverseStream client is injected (a callable), so this
module has no boto3 dependency and is fully testable against a fake. Live wiring
happens in section 12.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterator

from .prompt_builder import CachedPrefix

DEFAULT_MODEL_ID = "amazon.nova-micro-v1:0"

# a stream client: (prefix, variable, model_id) -> token iterator
StreamClient = Callable[[CachedPrefix, str, str], Iterator[str]]


@dataclass
class InvocationResult:
    tokens: Iterator[str]
    model_id: str
    substituted: bool


class CallStateModel:
    def __init__(
        self,
        client: StreamClient,
        configured_model_id: str,
        invocable: Callable[[str], bool] | None = None,
    ) -> None:
        self._client = client
        self._configured = configured_model_id
        # a predicate that reports whether a model id can be invoked
        self._invocable = invocable or (lambda m: True)
        self.invocation_count = 0

    def resolve_model_id(self) -> tuple[str, bool]:
        """Return (model_id, substituted). Absent/uninvokable -> Nova Micro."""
        mid = self._configured
        if not mid or not self._invocable(mid):
            return DEFAULT_MODEL_ID, True
        return mid, False

    def invoke(self, prefix: CachedPrefix, variable: str) -> InvocationResult:
        """Called exactly once per Turn. Increments the invocation counter."""
        self.invocation_count += 1
        model_id, substituted = self.resolve_model_id()
        tokens = self._client(prefix, variable, model_id)
        return InvocationResult(tokens=tokens, model_id=model_id, substituted=substituted)
