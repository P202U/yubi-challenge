"""Structured semantic evaluation results.

These models deliberately separate what the evaluator *observed*
(``heuristic_signals``) from what it can actually *assert* as a fact about the
payload (``verified_facts``). A heuristic signal is a hint; it is never treated
as a deterministic policy match.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from voicenet.core.constants import (
    MAX_SEMANTIC_FACTS,
    MAX_SEMANTIC_RATIONALE_CHARS,
    MAX_SEMANTIC_RISKS,
    MAX_SEMANTIC_SIGNALS,
)
from voicenet.core.enums import PolicyCategory, SemanticRiskLevel, SemanticStatus
from voicenet.core.models import SemanticSummary


class _SemanticModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class HeuristicSignal(_SemanticModel):
    """One lexical or contextual hint found in the transcript."""

    signal_id: str = Field(min_length=1, max_length=64)
    category: PolicyCategory
    description: str = Field(min_length=1, max_length=300)
    matched_text: str = Field(min_length=1, max_length=200)
    weight: float = Field(ge=0.0, le=1.0)
    negated: bool = False
    context_mitigated: bool = False


class ContextualRisk(_SemanticModel):
    """An aggregated risk for a policy category."""

    category: PolicyCategory
    description: str = Field(min_length=1, max_length=300)
    risk_level: SemanticRiskLevel
    score: float = Field(ge=0.0, le=1.0)
    signal_ids: list[str] = Field(default_factory=list, max_length=MAX_SEMANTIC_SIGNALS)


class SemanticResult(_SemanticModel):
    """Fail-closed result of a semantic evaluation attempt.

    ``status`` is authoritative. A non-``COMPLETED`` status always carries
    ``risk_level=UNKNOWN`` and zero confidence, so downstream code can never
    mistake an outage for a clean verdict.
    """

    status: SemanticStatus
    risk_level: SemanticRiskLevel
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty: float = Field(ge=0.0, le=1.0)
    contextual_risks: list[ContextualRisk] = Field(
        default_factory=list,
        max_length=MAX_SEMANTIC_RISKS,
    )
    heuristic_signals: list[HeuristicSignal] = Field(
        default_factory=list,
        max_length=MAX_SEMANTIC_SIGNALS,
    )
    verified_facts: list[str] = Field(
        default_factory=list,
        max_length=MAX_SEMANTIC_FACTS,
    )
    rationale: str = Field(default="", max_length=MAX_SEMANTIC_RATIONALE_CHARS)
    evaluator_name: str = Field(min_length=1, max_length=128)
    error: str | None = Field(default=None, max_length=1_000)
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @model_validator(mode="after")
    def _enforce_fail_closed_shape(self) -> SemanticResult:
        if self.status is not SemanticStatus.COMPLETED:
            if self.risk_level is not SemanticRiskLevel.UNKNOWN:
                raise ValueError("a non-completed semantic result must use risk_level=unknown")
            if self.confidence != 0.0:
                raise ValueError("a non-completed semantic result must use confidence=0.0")
            if self.contextual_risks or self.heuristic_signals:
                raise ValueError("a non-completed semantic result must not carry heuristic risks")
        return self

    @classmethod
    def completed(
        cls,
        *,
        evaluator_name: str,
        risk_level: SemanticRiskLevel,
        confidence: float,
        uncertainty: float,
        contextual_risks: list[ContextualRisk] | None = None,
        heuristic_signals: list[HeuristicSignal] | None = None,
        verified_facts: list[str] | None = None,
        rationale: str = "",
        evaluated_at: datetime | None = None,
    ) -> SemanticResult:
        return cls(
            status=SemanticStatus.COMPLETED,
            risk_level=risk_level,
            confidence=confidence,
            uncertainty=uncertainty,
            contextual_risks=contextual_risks or [],
            heuristic_signals=heuristic_signals or [],
            verified_facts=verified_facts or [],
            rationale=rationale,
            evaluator_name=evaluator_name,
            evaluated_at=evaluated_at or datetime.now(UTC),
        )

    @classmethod
    def failure(
        cls,
        status: SemanticStatus,
        *,
        evaluator_name: str,
        reason: str,
    ) -> SemanticResult:
        if status is SemanticStatus.COMPLETED:
            raise ValueError("use SemanticResult.completed for a completed evaluation")
        return cls(
            status=status,
            risk_level=SemanticRiskLevel.UNKNOWN,
            confidence=0.0,
            uncertainty=1.0,
            evaluator_name=evaluator_name,
            error=reason[:1_000],
            rationale=f"semantic evaluation {status.value}: {reason}"[
                :MAX_SEMANTIC_RATIONALE_CHARS
            ],
        )

    @classmethod
    def unavailable(cls, *, evaluator_name: str, reason: str) -> SemanticResult:
        return cls.failure(
            SemanticStatus.UNAVAILABLE,
            evaluator_name=evaluator_name,
            reason=reason,
        )

    @classmethod
    def timeout(cls, *, evaluator_name: str, reason: str) -> SemanticResult:
        return cls.failure(
            SemanticStatus.TIMEOUT,
            evaluator_name=evaluator_name,
            reason=reason,
        )

    @classmethod
    def failed(cls, *, evaluator_name: str, reason: str) -> SemanticResult:
        return cls.failure(
            SemanticStatus.FAILED,
            evaluator_name=evaluator_name,
            reason=reason,
        )

    @property
    def is_completed(self) -> bool:
        return self.status is SemanticStatus.COMPLETED

    def to_summary(self) -> SemanticSummary:
        """Return the compact form persisted with a decision."""

        return SemanticSummary(
            status=self.status,
            risk_level=self.risk_level,
            confidence=self.confidence,
            uncertainty=self.uncertainty,
            contextual_risks=[risk.description for risk in self.contextual_risks][
                :MAX_SEMANTIC_RISKS
            ],
            heuristic_signal_count=len(self.heuristic_signals),
            verified_fact_count=len(self.verified_facts),
            evaluator_name=self.evaluator_name,
            rationale=self.rationale,
        )

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
