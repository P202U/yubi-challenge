"""Optional external LLM adapter stub.

This module intentionally contains **no** network client and is never selected
by default. Installing an adapter requires an explicit opt-in by the operator;
without a configured client the adapter reports ``UNAVAILABLE`` rather than
guessing, which keeps the pipeline fail-closed.
"""

from __future__ import annotations

from typing import Protocol

from voicenet.core.models import ConversationEvent, EvaluationDecision
from voicenet.semantic.models import SemanticResult


class LLMClient(Protocol):
    """Transport contract a real adapter would implement.

    Implementations are responsible for their own timeouts. The pipeline wraps
    the adapter in a hard wall-clock timeout regardless.
    """

    def complete(self, prompt: str) -> str:
        """Return the model's raw completion for ``prompt``."""


class ExternalLLMAdapter:
    """Stub for an optional hosted semantic evaluator.

    ``client`` defaults to ``None``. Calling :meth:`evaluate` without a client
    returns an explicit ``UNAVAILABLE`` result; it never invents a ``SAFE``
    verdict and never performs I/O.
    """

    name = "external-llm-stub"

    def __init__(self, client: LLMClient | None = None) -> None:
        self._client = client

    @property
    def configured(self) -> bool:
        return self._client is not None

    def evaluate(
        self,
        event: ConversationEvent,
        *,
        deterministic: EvaluationDecision | None = None,
    ) -> SemanticResult:
        if self._client is None:
            return SemanticResult.unavailable(
                evaluator_name=self.name,
                reason="no external LLM client is configured; adapter is disabled",
            )
        return SemanticResult.unavailable(
            evaluator_name=self.name,
            reason="external LLM adapter is a stub and performs no model calls",
        )
