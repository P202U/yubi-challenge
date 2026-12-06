"""Strict Pydantic models for events, decisions, violations, and failures."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from voicenet.core.constants import (
    MAX_ERROR_MESSAGE_CHARS,
    MAX_ERROR_TYPE_CHARS,
    MAX_EVIDENCE_SPANS,
    MAX_FAILURE_PAYLOAD_BYTES,
    MAX_METADATA_BYTES,
    MAX_METADATA_KEYS,
    MAX_POLICY_IDS,
    MAX_RATIONALE_CHARS,
    MAX_SEMANTIC_RISKS,
    MAX_SESSION_ID_CHARS,
    MAX_TRANSCRIPT_CHARS,
    MAX_TURN_INDEX,
)
from voicenet.core.enums import (
    DecisionAction,
    FailureStage,
    PolicyCategory,
    SemanticRiskLevel,
    SemanticStatus,
    Severity,
    SpeakerRole,
)
from voicenet.core.normalization import (
    normalize_text,
    normalize_timestamp,
    normalize_transcript,
    validate_json_mapping,
)
from voicenet.core.types import ConfigHash, PolicyId, PolicyVersion

_SESSION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]*$"


class _StrictModel(BaseModel):
    """Base model that rejects unknown fields and validates assignments."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=False,
    )


class ConversationEvent(_StrictModel):
    """A single normalized turn received from a voice-agent pipeline."""

    event_id: UUID
    trace_id: UUID = Field(default_factory=uuid4)
    session_id: str = Field(
        min_length=1,
        max_length=MAX_SESSION_ID_CHARS,
        pattern=_SESSION_PATTERN,
    )
    turn_index: int = Field(ge=0, le=MAX_TURN_INDEX)
    occurred_at: datetime
    speaker: SpeakerRole
    transcript: str = Field(min_length=1, max_length=MAX_TRANSCRIPT_CHARS)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("session_id", mode="before")
    @classmethod
    def _normalize_session_id(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("session_id must be a string")
        return value.strip()

    @field_validator("transcript", mode="before")
    @classmethod
    def _normalize_transcript(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("transcript must be a string")
        normalized = normalize_transcript(value)
        if not normalized:
            raise ValueError("transcript must contain non-whitespace characters")
        if len(normalized) > MAX_TRANSCRIPT_CHARS:
            raise ValueError(f"transcript exceeds {MAX_TRANSCRIPT_CHARS} characters")
        return normalized

    @field_validator("occurred_at")
    @classmethod
    def _normalize_occurred_at(cls, value: datetime) -> datetime:
        return normalize_timestamp(value)

    @field_validator("metadata", mode="before")
    @classmethod
    def _validate_metadata(cls, value: object) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("metadata must be a JSON object")
        return validate_json_mapping(
            value,
            field_name="metadata",
            max_bytes=MAX_METADATA_BYTES,
            max_keys=MAX_METADATA_KEYS,
        )

    @property
    def transcript_sha256(self) -> str:
        """Stable digest used for duplicate-content auditing."""

        return hashlib.sha256(self.transcript.encode("utf-8")).hexdigest()


class EvidenceSpan(_StrictModel):
    """Exact character span that triggered a deterministic rule."""

    rule_id: str = Field(min_length=1, max_length=64)
    start: int = Field(ge=0)
    end: int = Field(ge=1)
    text: str = Field(min_length=1, max_length=2_000)

    @model_validator(mode="after")
    def _validate_span(self) -> EvidenceSpan:
        if self.end <= self.start:
            raise ValueError("evidence end must be greater than start")
        if len(self.text) != self.end - self.start:
            raise ValueError("evidence text length must match its span")
        return self


class Violation(_StrictModel):
    """A deterministic policy violation tied to one conversation event."""

    violation_id: UUID = Field(default_factory=uuid4)
    event_id: UUID
    trace_id: UUID
    policy_id: PolicyId
    policy_version: PolicyVersion
    category: PolicyCategory
    severity: Severity
    action: DecisionAction
    risk_contribution: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(min_length=1, max_length=MAX_RATIONALE_CHARS)
    evidence: list[EvidenceSpan] = Field(default_factory=list, max_length=MAX_EVIDENCE_SPANS)
    detected_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("action")
    @classmethod
    def _reject_allow_violation(cls, value: DecisionAction) -> DecisionAction:
        if value is DecisionAction.ALLOW:
            raise ValueError("a violation cannot have action=allow")
        return value

    @field_validator("explanation", mode="before")
    @classmethod
    def _normalize_explanation(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("explanation must be a string")
        return normalize_text(
            value,
            field_name="explanation",
            max_chars=MAX_RATIONALE_CHARS,
        )

    @field_validator("detected_at")
    @classmethod
    def _normalize_detected_at(cls, value: datetime) -> datetime:
        return normalize_timestamp(value)


class SemanticSummary(_StrictModel):
    """Compact, persistable view of a semantic evaluation.

    The full semantic result keeps heuristic signals and verified facts; this
    summary is what travels with a committed decision so compliance reporting
    can aggregate semantic outcomes without replaying transcripts.
    """

    status: SemanticStatus
    risk_level: SemanticRiskLevel
    confidence: float = Field(ge=0.0, le=1.0)
    uncertainty: float = Field(ge=0.0, le=1.0)
    contextual_risks: list[str] = Field(
        default_factory=list,
        max_length=MAX_SEMANTIC_RISKS,
    )
    heuristic_signal_count: int = Field(default=0, ge=0)
    verified_fact_count: int = Field(default=0, ge=0)
    evaluator_name: str = Field(default="unknown", min_length=1, max_length=128)
    rationale: str = Field(default="", max_length=MAX_RATIONALE_CHARS)

    @model_validator(mode="after")
    def _enforce_fail_closed_status(self) -> SemanticSummary:
        if self.status is not SemanticStatus.COMPLETED and self.risk_level is (
            SemanticRiskLevel.SAFE
        ):
            raise ValueError("a non-completed semantic status cannot report risk_level=safe")
        if self.status is not SemanticStatus.COMPLETED and self.confidence != 0.0:
            raise ValueError("a non-completed semantic status must report confidence=0.0")
        return self


class EvaluationDecision(_StrictModel):
    """Deterministic outcome persisted for an event."""

    decision_id: UUID = Field(default_factory=uuid4)
    event_id: UUID
    trace_id: UUID
    policy_set_version: PolicyVersion
    policy_config_hash: ConfigHash | None = None
    action: DecisionAction
    risk_score: float = Field(ge=0.0, le=1.0)
    matched_policy_ids: list[PolicyId] = Field(
        default_factory=list,
        max_length=MAX_POLICY_IDS,
    )
    violations: list[Violation] = Field(
        default_factory=list,
        max_length=MAX_POLICY_IDS,
    )
    rationale: str = Field(default="", max_length=MAX_RATIONALE_CHARS)
    semantic: SemanticSummary | None = None
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("matched_policy_ids")
    @classmethod
    def _deduplicate_policy_ids(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("matched_policy_ids must not contain duplicates")
        return sorted(value)

    @field_validator("violations")
    @classmethod
    def _validate_violations(cls, value: list[Violation]) -> list[Violation]:
        violation_ids = [item.violation_id for item in value]
        if len(set(violation_ids)) != len(violation_ids):
            raise ValueError("violation IDs must be unique")
        return sorted(value, key=lambda item: (item.policy_id, str(item.violation_id)))

    @field_validator("evaluated_at")
    @classmethod
    def _normalize_evaluated_at(cls, value: datetime) -> datetime:
        return normalize_timestamp(value)

    @model_validator(mode="after")
    def _validate_cross_references(self) -> EvaluationDecision:
        matched = set(self.matched_policy_ids)
        violation_policies = {item.policy_id for item in self.violations}
        if violation_policies != matched:
            raise ValueError("matched_policy_ids must exactly match the policies in violations")
        for violation in self.violations:
            if violation.event_id != self.event_id:
                raise ValueError("violation event_id does not match decision event_id")
            if violation.trace_id != self.trace_id:
                raise ValueError("violation trace_id does not match decision trace_id")
        return self


class FailureRecord(_StrictModel):
    """Durable record for a rejected request or failed pipeline stage."""

    failure_id: UUID = Field(default_factory=uuid4)
    trace_id: UUID | None = None
    event_id: UUID | None = None
    stage: FailureStage
    error_type: str = Field(min_length=1, max_length=MAX_ERROR_TYPE_CHARS)
    error_message: str = Field(min_length=1, max_length=MAX_ERROR_MESSAGE_CHARS)
    payload: dict[str, Any] = Field(default_factory=dict)
    occurred_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    durable: bool = True

    @field_validator("error_type", "error_message", mode="before")
    @classmethod
    def _normalize_message(cls, value: object, info: Any) -> str:
        if not isinstance(value, str):
            raise ValueError(f"{info.field_name} must be a string")
        max_chars = (
            MAX_ERROR_TYPE_CHARS if info.field_name == "error_type" else MAX_ERROR_MESSAGE_CHARS
        )
        return normalize_text(value, field_name=info.field_name, max_chars=max_chars)

    @field_validator("payload", mode="before")
    @classmethod
    def _validate_payload(cls, value: object) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("payload must be a JSON object")
        return validate_json_mapping(
            value,
            field_name="payload",
            max_bytes=MAX_FAILURE_PAYLOAD_BYTES,
            max_keys=MAX_METADATA_KEYS,
        )

    @field_validator("occurred_at")
    @classmethod
    def _normalize_occurred_at(cls, value: datetime) -> datetime:
        return normalize_timestamp(value)
