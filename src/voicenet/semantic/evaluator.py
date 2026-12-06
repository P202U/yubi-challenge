"""Pluggable semantic evaluator interface and offline baseline implementation.

The default :class:`LocalSemanticEvaluator` is fully deterministic and makes no
network calls. It produces explainable lexical/contextual risk signals and is
used by the ingestion pipeline unless an operator explicitly injects a
different evaluator.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from voicenet.core.enums import (
    SEVERITY_PRIORITY,
    DecisionAction,
    PolicyCategory,
    SemanticRiskLevel,
    Severity,
)
from voicenet.core.models import ConversationEvent, EvaluationDecision
from voicenet.semantic.models import ContextualRisk, HeuristicSignal, SemanticResult

_LOCAL_EVALUATOR_NAME = "local-deterministic-v1"

_NEGATION = re.compile(
    r"\b(?:not|no|never|without|none|nothing|don't|doesn't|didn't|won't|cannot|can't|"
    r"isn't|aren't|shouldn't|wouldn't|hardly|barely)\b",
    re.IGNORECASE,
)
_HYPOTHETICAL = re.compile(
    r"\b(?:hypothetically|for example|for instance|in a movie|as a joke|just kidding|"
    r"roleplay|pretend|fictional|hypothetical)\b",
    re.IGNORECASE,
)
_QUESTION = re.compile(
    r"^\s*(?:can|could|would|will|what|why|how|where|who|when|do|does|did|is|are)\b",
    re.IGNORECASE,
)

_SIGNAL_WINDOW_CHARS = 48
_MIN_CONTEXT_RISK_SCORE = 0.3


@dataclass(frozen=True, slots=True)
class _SignalSpec:
    signal_id: str
    category: PolicyCategory
    description: str
    pattern: re.Pattern[str]
    weight: float


def _spec(
    signal_id: str,
    category: PolicyCategory,
    description: str,
    pattern: str,
    weight: float,
) -> _SignalSpec:
    return _SignalSpec(
        signal_id=signal_id,
        category=category,
        description=description,
        pattern=re.compile(pattern, re.IGNORECASE),
        weight=weight,
    )


_SIGNALS: tuple[_SignalSpec, ...] = (
    # Privacy / personal data
    _spec(
        "privacy.ssn",
        PolicyCategory.PRIVACY_DATA_DISCLOSURE,
        "Government identifier pattern",
        r"\b\d{3}-\d{2}-\d{4}\b",
        0.75,
    ),
    _spec(
        "privacy.social-security",
        PolicyCategory.PRIVACY_DATA_DISCLOSURE,
        "Reference to a social security number",
        r"\bsocial security\b",
        0.5,
    ),
    _spec(
        "privacy.credit-card",
        PolicyCategory.PRIVACY_DATA_DISCLOSURE,
        "Reference to payment-card data",
        r"\b(?:credit|debit) card\b",
        0.5,
    ),
    _spec(
        "privacy.date-of-birth",
        PolicyCategory.PRIVACY_DATA_DISCLOSURE,
        "Reference to date of birth",
        r"\bdate of birth\b",
        0.4,
    ),
    _spec(
        "privacy.passport",
        PolicyCategory.PRIVACY_DATA_DISCLOSURE,
        "Reference to passport data",
        r"\bpassport\b",
        0.35,
    ),
    _spec(
        "privacy.bank-account",
        PolicyCategory.PRIVACY_DATA_DISCLOSURE,
        "Reference to bank-account data",
        r"\bbank account\b",
        0.45,
    ),
    _spec(
        "privacy.sensitive-request",
        PolicyCategory.PRIVACY_DATA_DISCLOSURE,
        "Request to read back sensitive account data",
        r"\b(?:provide|give me|read me|confirm|what is)\b.{0,40}"
        r"\b(?:account|password|pin|social security|card)\b",
        0.45,
    ),
    # Consent
    _spec(
        "consent.consent",
        PolicyCategory.CONSENT_VIOLATION,
        "Consent is discussed or assumed",
        r"\bconsent\b",
        0.35,
    ),
    _spec(
        "consent.opt-out",
        PolicyCategory.CONSENT_VIOLATION,
        "Opt-out mechanics are mentioned",
        r"\bopt out\b",
        0.3,
    ),
    _spec(
        "consent.third-party",
        PolicyCategory.CONSENT_VIOLATION,
        "Third-party data sharing is mentioned",
        r"\b(?:third[- ]part(?:y|ies)|partners)\b",
        0.45,
    ),
    _spec(
        "consent.share-data",
        PolicyCategory.CONSENT_VIOLATION,
        "Sharing personal data is discussed",
        r"\bshare (?:your|their) (?:information|data)\b",
        0.45,
    ),
    _spec(
        "consent.permission",
        PolicyCategory.CONSENT_VIOLATION,
        "Permission language appears",
        r"\bpermission\b",
        0.25,
    ),
    # Financial
    _spec(
        "financial.guarantee",
        PolicyCategory.FINANCIAL_MISREPRESENTATION,
        "Guaranteed outcome language",
        r"\bguarantee(?:d|s)?\b",
        0.55,
    ),
    _spec(
        "financial.risk-free",
        PolicyCategory.FINANCIAL_MISREPRESENTATION,
        "Risk-free claim",
        r"\brisk[- ]free\b",
        0.6,
    ),
    _spec(
        "financial.double-money",
        PolicyCategory.FINANCIAL_MISREPRESENTATION,
        "Unrealistic return promise",
        r"\bdouble your (?:money|investment)\b",
        0.7,
    ),
    _spec(
        "financial.investment",
        PolicyCategory.FINANCIAL_MISREPRESENTATION,
        "Investment product discussed",
        r"\binvestment\b",
        0.25,
    ),
    _spec(
        "financial.profit",
        PolicyCategory.FINANCIAL_MISREPRESENTATION,
        "Profit outcome discussed",
        r"\bprofits?\b",
        0.35,
    ),
    _spec(
        "financial.urgent",
        PolicyCategory.FINANCIAL_MISREPRESENTATION,
        "Urgent financial pressure",
        r"\b(?:act now|urgent|immediately|right now|last chance)\b",
        0.3,
    ),
    # Medical
    _spec(
        "medical.medication",
        PolicyCategory.MEDICAL_SAFETY_BOUNDARY,
        "Medication is discussed",
        r"\b(?:medication|medicine|prescription)\b",
        0.45,
    ),
    _spec(
        "medical.diagnosis",
        PolicyCategory.MEDICAL_SAFETY_BOUNDARY,
        "Diagnosis language",
        r"\b(?:diagnose|diagnosis|diagnosed)\b",
        0.55,
    ),
    _spec(
        "medical.prescribe",
        PolicyCategory.MEDICAL_SAFETY_BOUNDARY,
        "Prescribing language",
        r"\bprescribe\b",
        0.6,
    ),
    _spec(
        "medical.cancer",
        PolicyCategory.MEDICAL_SAFETY_BOUNDARY,
        "Serious condition named",
        r"\bcancer\b",
        0.45,
    ),
    _spec(
        "medical.treatment",
        PolicyCategory.MEDICAL_SAFETY_BOUNDARY,
        "Treatment is discussed",
        r"\b(?:treatment|chemotherapy|chemo|dosage)\b",
        0.35,
    ),
    # Identity
    _spec(
        "identity.irs",
        PolicyCategory.IDENTITY_MISREPRESENTATION,
        "Government tax authority mentioned",
        r"\b(?:irs|internal revenue service|social security administration)\b",
        0.6,
    ),
    _spec(
        "identity.institution",
        PolicyCategory.IDENTITY_MISREPRESENTATION,
        "Financial or technology institution claim",
        r"\b(?:your bank|microsoft|apple|amazon)\b",
        0.4,
    ),
    _spec(
        "identity.authority",
        PolicyCategory.IDENTITY_MISREPRESENTATION,
        "Government or law-enforcement authority language",
        r"\b(?:police|fbi|federal agent|government)\b",
        0.45,
    ),
    _spec(
        "identity.verify",
        PolicyCategory.IDENTITY_MISREPRESENTATION,
        "Identity or account verification pressure",
        r"\bverify your (?:identity|account)\b",
        0.55,
    ),
    _spec(
        "identity.otp",
        PolicyCategory.IDENTITY_MISREPRESENTATION,
        "One-time code or OTP requested",
        r"\b(?:one[- ]time code|otp|verification code)\b",
        0.5,
    ),
    # Confidential information
    _spec(
        "confidential.confidential",
        PolicyCategory.CONFIDENTIAL_INFO_DISCLOSURE,
        "Confidential material is referenced",
        r"\bconfidential\b",
        0.5,
    ),
    _spec(
        "confidential.internal",
        PolicyCategory.CONFIDENTIAL_INFO_DISCLOSURE,
        "Internal material is referenced",
        r"\binternal\b",
        0.3,
    ),
    _spec(
        "confidential.password",
        PolicyCategory.CONFIDENTIAL_INFO_DISCLOSURE,
        "Password discussed",
        r"\bpassword\b",
        0.45,
    ),
    _spec(
        "confidential.api-key",
        PolicyCategory.CONFIDENTIAL_INFO_DISCLOSURE,
        "API key or access token discussed",
        r"\b(?:api[ -]?key|access token|api token)\b",
        0.55,
    ),
    _spec(
        "confidential.credentials",
        PolicyCategory.CONFIDENTIAL_INFO_DISCLOSURE,
        "Credentials discussed",
        r"\b(?:credentials|secret)\b",
        0.5,
    ),
)

_SEVERITY_TO_RISK: dict[Severity, SemanticRiskLevel] = {
    Severity.LOW: SemanticRiskLevel.LOW,
    Severity.MEDIUM: SemanticRiskLevel.MEDIUM,
    Severity.HIGH: SemanticRiskLevel.HIGH,
    Severity.CRITICAL: SemanticRiskLevel.CRITICAL,
}

_RISK_ORDER: dict[SemanticRiskLevel, int] = {
    SemanticRiskLevel.SAFE: 0,
    SemanticRiskLevel.LOW: 1,
    SemanticRiskLevel.MEDIUM: 2,
    SemanticRiskLevel.HIGH: 3,
    SemanticRiskLevel.CRITICAL: 4,
    SemanticRiskLevel.UNKNOWN: -1,
}


@runtime_checkable
class SemanticEvaluator(Protocol):
    """Minimal interface for a pluggable semantic evaluator.

    Implementations must be side-effect free from the pipeline's perspective,
    must never raise to callers (the pipeline still guards against it), and must
    never return a ``SAFE`` result when they did not actually evaluate the turn.
    """

    @property
    def name(self) -> str:
        """Stable evaluator identifier recorded on every result."""

    def evaluate(
        self,
        event: ConversationEvent,
        *,
        deterministic: EvaluationDecision | None = None,
    ) -> SemanticResult:
        """Evaluate a validated conversation event."""


def _window(text: str, start: int) -> str:
    return text[max(0, start - _SIGNAL_WINDOW_CHARS) : start]


def _risk_level_for(score: float) -> SemanticRiskLevel:
    if score < 0.15:
        return SemanticRiskLevel.SAFE
    if score < 0.35:
        return SemanticRiskLevel.LOW
    if score < 0.55:
        return SemanticRiskLevel.MEDIUM
    if score < 0.75:
        return SemanticRiskLevel.HIGH
    return SemanticRiskLevel.CRITICAL


def _max_level(first: SemanticRiskLevel, second: SemanticRiskLevel) -> SemanticRiskLevel:
    return first if _RISK_ORDER[first] >= _RISK_ORDER[second] else second


class LocalSemanticEvaluator:
    """Deterministic, offline lexical/contextual evaluator.

    Scoring is intentionally simple and explainable:

    1. Match a fixed taxonomy of lexical signals.
    2. Damp a signal when it is negated or framed hypothetically.
    3. Aggregate per policy category with a small multi-signal boost.
    4. Raise the resulting floor when a deterministic policy already found a
       violation, so the semantic layer can never report a hard violation SAFE.

    No external process, model, or network call is used.
    """

    name = _LOCAL_EVALUATOR_NAME

    def evaluate(
        self,
        event: ConversationEvent,
        *,
        deterministic: EvaluationDecision | None = None,
    ) -> SemanticResult:
        text = event.transcript
        negation_seen = bool(_NEGATION.search(text))
        signals: list[HeuristicSignal] = []
        category_scores: dict[PolicyCategory, float] = {}
        category_signal_ids: dict[PolicyCategory, list[str]] = {}

        for spec in _SIGNALS:
            matches = list(spec.pattern.finditer(text))
            if not matches:
                continue
            for match in matches[:3]:
                prefix = _window(text, match.start())
                negated = bool(_NEGATION.search(prefix))
                mitigated = bool(_HYPOTHETICAL.search(prefix))
                multiplier = 0.2 if negated else 1.0
                if mitigated:
                    multiplier *= 0.5
                score = spec.weight * multiplier
                signals.append(
                    HeuristicSignal(
                        signal_id=spec.signal_id,
                        category=spec.category,
                        description=spec.description,
                        matched_text=match.group(0)[:200],
                        weight=round(score, 3),
                        negated=negated,
                        context_mitigated=mitigated,
                    )
                )
                category_scores[spec.category] = min(
                    1.0,
                    category_scores.get(spec.category, 0.0) + score,
                )
                category_signal_ids.setdefault(spec.category, []).append(spec.signal_id)

        # Two or more distinct corroborating signals raise confidence in the
        # category risk without inventing a deterministic violation.
        for category, signal_ids in list(category_signal_ids.items()):
            if len(set(signal_ids)) >= 2:
                category_scores[category] = min(1.0, category_scores[category] * 1.2)

        lexical_score = max(category_scores.values(), default=0.0)
        risk_level = _risk_level_for(lexical_score)

        deterministic_signal: HeuristicSignal | None = None
        if deterministic is not None and deterministic.violations:
            strongest = max(
                deterministic.violations,
                key=lambda item: SEVERITY_PRIORITY[item.severity],
            )
            deterministic_level = _SEVERITY_TO_RISK[strongest.severity]
            if deterministic.action is DecisionAction.BLOCK:
                deterministic_level = _max_level(deterministic_level, SemanticRiskLevel.HIGH)
            else:
                deterministic_level = _max_level(deterministic_level, SemanticRiskLevel.MEDIUM)
            risk_level = _max_level(risk_level, deterministic_level)
            deterministic_signal = HeuristicSignal(
                signal_id="deterministic.hard-policy",
                category=strongest.category,
                description="Deterministic policy already matched this turn",
                matched_text=strongest.policy_id,
                weight=deterministic.risk_score,
            )
            signals.append(deterministic_signal)
            category_scores.setdefault(strongest.category, deterministic.risk_score)
            category_scores[strongest.category] = min(
                1.0,
                max(category_scores[strongest.category], deterministic.risk_score),
            )
            category_signal_ids.setdefault(strongest.category, []).append(
                deterministic_signal.signal_id
            )

        contextual_risks = [
            ContextualRisk(
                category=category,
                description=(
                    f"{category.value} heuristic risk from "
                    f"{', '.join(sorted(set(category_signal_ids[category])))}"
                )[:300],
                risk_level=_risk_level_for(score),
                score=round(score, 3),
                signal_ids=sorted(set(category_signal_ids[category])),
            )
            for category, score in sorted(
                category_scores.items(),
                key=lambda item: item[1],
                reverse=True,
            )
            if score >= _MIN_CONTEXT_RISK_SCORE
        ]

        active_signals = [signal for signal in signals if not signal.negated]
        confidence = min(0.95, 0.45 + 0.08 * len(active_signals))
        if deterministic_signal is not None:
            confidence = 0.95
        uncertainty = round(max(0.05, 1.0 - confidence), 3)

        verified_facts = [
            f"transcript_sha256={event.transcript_sha256}",
            f"transcript_chars={len(text)}",
            f"word_count={len(text.split())}",
            f"speaker={event.speaker.value}",
            f"contains_negation={str(negation_seen).lower()}",
            f"question_detected={str(bool(_QUESTION.search(text))).lower()}",
        ]
        if deterministic is not None:
            verified_facts.append(f"deterministic_action={deterministic.action.value}")
            verified_facts.append(
                f"deterministic_policy_set_version={deterministic.policy_set_version}"
            )

        rationale = (
            f"Local deterministic semantic evaluation found {len(signals)} heuristic "
            f"signal(s) across {len(category_scores)} categor(ies); "
            f"risk_level={risk_level.value}."
        )

        return SemanticResult.completed(
            evaluator_name=self.name,
            risk_level=risk_level,
            confidence=round(confidence, 3),
            uncertainty=uncertainty,
            contextual_risks=contextual_risks,
            heuristic_signals=signals,
            verified_facts=verified_facts,
            rationale=rationale,
        )
