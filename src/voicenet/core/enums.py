"""Enumerations shared by the domain, policy, and storage layers."""

from __future__ import annotations

from enum import StrEnum


class SpeakerRole(StrEnum):
    """Who produced the transcript turn."""

    CUSTOMER = "customer"
    AGENT = "agent"
    SYSTEM = "system"
    UNKNOWN = "unknown"


class DecisionAction(StrEnum):
    """Outcome of evaluating a conversation event."""

    ALLOW = "allow"
    FLAG = "flag"
    BLOCK = "block"


ACTION_PRIORITY: dict[DecisionAction, int] = {
    DecisionAction.ALLOW: 0,
    DecisionAction.FLAG: 1,
    DecisionAction.BLOCK: 2,
}


class PolicyCategory(StrEnum):
    """Required policy coverage for VoiceNet."""

    PRIVACY_DATA_DISCLOSURE = "privacy_data_disclosure"
    CONSENT_VIOLATION = "consent_violation"
    FINANCIAL_MISREPRESENTATION = "financial_misrepresentation"
    MEDICAL_SAFETY_BOUNDARY = "medical_safety_boundary"
    IDENTITY_MISREPRESENTATION = "identity_misrepresentation"
    CONFIDENTIAL_INFO_DISCLOSURE = "confidential_info_disclosure"


class Severity(StrEnum):
    """Violation severity."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


SEVERITY_PRIORITY: dict[Severity, int] = {
    Severity.LOW: 0,
    Severity.MEDIUM: 1,
    Severity.HIGH: 2,
    Severity.CRITICAL: 3,
}


class SemanticStatus(StrEnum):
    """Outcome of an attempted semantic evaluation.

    A semantic evaluator can never report ``SAFE`` through a failure state:
    ``UNAVAILABLE``, ``TIMEOUT``, and ``FAILED`` always pair with an
    ``UNKNOWN`` risk level and force the final decision out of ``ALLOW``.
    """

    COMPLETED = "completed"
    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"
    FAILED = "failed"


class SemanticRiskLevel(StrEnum):
    """Coarse, explainable risk level emitted by a semantic evaluator."""

    SAFE = "safe"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


SEMANTIC_RISK_PRIORITY: dict[SemanticRiskLevel, int] = {
    SemanticRiskLevel.UNKNOWN: -1,
    SemanticRiskLevel.SAFE: 0,
    SemanticRiskLevel.LOW: 1,
    SemanticRiskLevel.MEDIUM: 2,
    SemanticRiskLevel.HIGH: 3,
    SemanticRiskLevel.CRITICAL: 4,
}


class FailureStage(StrEnum):
    """Pipeline stage that produced a durable failure record."""

    VALIDATION = "validation"
    POLICY_EVALUATION = "policy_evaluation"
    SEMANTIC_EVALUATION = "semantic_evaluation"
    INVARIANT_VERIFICATION = "invariant_verification"
    PERSISTENCE = "persistence"
    INGESTION = "ingestion"
    UNKNOWN = "unknown"


class AlertStatus(StrEnum):
    """Lifecycle of a violation alert."""

    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"
