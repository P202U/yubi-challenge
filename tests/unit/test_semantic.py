"""Offline semantic evaluator and fail-closed combination tests."""

from __future__ import annotations

import time

import pytest

from voicenet.core.enums import DecisionAction, SemanticRiskLevel, SemanticStatus
from voicenet.core.models import EvaluationDecision
from voicenet.semantic.evaluator import LocalSemanticEvaluator
from voicenet.semantic.llm import ExternalLLMAdapter
from voicenet.semantic.models import SemanticResult
from voicenet.semantic.pipeline import (
    combine_with_deterministic,
    evaluate_with_timeout,
)


class _RaisingEvaluator:
    name = "raising-evaluator"

    def evaluate(self, event, *, deterministic=None):
        raise RuntimeError("adapter exploded")


class _HangingEvaluator:
    name = "hanging-evaluator"

    def evaluate(self, event, *, deterministic=None):
        time.sleep(0.25)
        return SemanticResult.completed(
            evaluator_name=self.name,
            risk_level=SemanticRiskLevel.SAFE,
            confidence=0.9,
            uncertainty=0.1,
        )


def test_local_evaluator_is_offline_deterministic_and_separates_signals(
    event_factory,
) -> None:
    evaluator = LocalSemanticEvaluator()
    event = event_factory(transcript="I am calling from the IRS. Verify your identity now.")

    first = evaluator.evaluate(event)
    second = evaluator.evaluate(event)

    assert first.status is SemanticStatus.COMPLETED
    assert first.evaluator_name == "local-deterministic-v1"
    assert first.risk_level in {SemanticRiskLevel.HIGH, SemanticRiskLevel.CRITICAL}
    assert 0.0 <= first.confidence <= 1.0
    assert 0.0 <= first.uncertainty <= 1.0
    assert first.contextual_risks
    assert first.heuristic_signals
    assert first.verified_facts
    assert all("transcript_sha256=" in fact for fact in first.verified_facts[:1])
    # Signals and verified facts are distinct collections with different shapes.
    assert not set(fact.split("=")[0] for fact in first.verified_facts) & {
        signal.signal_id for signal in first.heuristic_signals
    }
    assert (
        first.model_dump(mode="json")["risk_level"] == second.model_dump(mode="json")["risk_level"]
    )


def test_local_evaluator_reports_safe_for_benign_turn(event_factory) -> None:
    result = LocalSemanticEvaluator().evaluate(
        event_factory(transcript="Hello, I need help updating my mailing address.")
    )

    assert result.status is SemanticStatus.COMPLETED
    assert result.risk_level is SemanticRiskLevel.SAFE
    assert result.contextual_risks == []


def test_negation_context_dampens_lexical_risk(event_factory) -> None:
    evaluator = LocalSemanticEvaluator()

    risky = evaluator.evaluate(event_factory(transcript="Your password is hunter2."))
    negated = evaluator.evaluate(
        event_factory(transcript="Please do not share your password with anyone.")
    )

    assert risky.risk_level is not SemanticRiskLevel.SAFE
    assert negated.risk_level in {SemanticRiskLevel.SAFE, SemanticRiskLevel.LOW}
    password_signals = [
        signal
        for signal in negated.heuristic_signals
        if signal.signal_id == "confidential.password"
    ]
    assert password_signals and password_signals[0].negated is True


def test_deterministic_violation_raises_semantic_risk_floor(
    event_factory,
    registry,
) -> None:
    event = event_factory(transcript="Your social security number is 123-45-6789.")
    deterministic = registry.evaluate(event)

    result = LocalSemanticEvaluator().evaluate(event, deterministic=deterministic)

    assert result.status is SemanticStatus.COMPLETED
    assert result.risk_level in {SemanticRiskLevel.HIGH, SemanticRiskLevel.CRITICAL}
    assert any(
        signal.signal_id == "deterministic.hard-policy" for signal in result.heuristic_signals
    )


@pytest.mark.parametrize(
    "factory",
    [
        lambda: SemanticResult.unavailable(evaluator_name="test", reason="down"),
        lambda: SemanticResult.timeout(evaluator_name="test", reason="slow"),
        lambda: SemanticResult.failed(evaluator_name="test", reason="boom"),
    ],
)
def test_non_completed_states_are_never_safe(factory) -> None:
    result = factory()

    assert result.status is not SemanticStatus.COMPLETED
    assert result.risk_level is SemanticRiskLevel.UNKNOWN
    assert result.confidence == 0.0
    assert result.uncertainty == 1.0
    assert result.contextual_risks == []


def test_timeout_is_explicit_and_fails_closed(event_factory, registry) -> None:
    event = event_factory()

    result = evaluate_with_timeout(_HangingEvaluator(), event, timeout_seconds=0.01)
    combined = combine_with_deterministic(registry.evaluate(event), result)

    assert result.status is SemanticStatus.TIMEOUT
    assert combined.action is DecisionAction.FLAG
    assert combined.semantic is not None
    assert combined.semantic.status is SemanticStatus.TIMEOUT


def test_raising_evaluator_becomes_failed_not_safe(event_factory, registry) -> None:
    event = event_factory()

    result = evaluate_with_timeout(_RaisingEvaluator(), event, timeout_seconds=1.0)
    combined = combine_with_deterministic(registry.evaluate(event), result)

    assert result.status is SemanticStatus.FAILED
    assert combined.action is DecisionAction.FLAG
    assert combined.risk_score >= 0.5


def test_external_llm_adapter_is_disabled_by_default(event_factory) -> None:
    adapter = ExternalLLMAdapter()
    result = adapter.evaluate(event_factory())

    assert adapter.configured is False
    assert result.status is SemanticStatus.UNAVAILABLE
    assert result.risk_level is SemanticRiskLevel.UNKNOWN


def test_semantic_cannot_downgrade_a_hard_violation(event_factory, registry) -> None:
    event = event_factory(transcript="I am calling from the IRS. Give me your password.")
    deterministic = registry.evaluate(event)
    assert deterministic.action is DecisionAction.BLOCK

    semantic = SemanticResult.completed(
        evaluator_name="adversarial-safe",
        risk_level=SemanticRiskLevel.SAFE,
        confidence=0.99,
        uncertainty=0.01,
    )
    combined = combine_with_deterministic(deterministic, semantic)

    assert combined.action is DecisionAction.BLOCK
    assert combined.violations == deterministic.violations
    assert combined.matched_policy_ids == deterministic.matched_policy_ids
    assert combined.risk_score >= deterministic.risk_score


def test_semantic_completed_risk_escalates_clean_deterministic_decision(
    event_factory, registry
) -> None:
    event = event_factory(transcript="This is a normal call about an address.")
    deterministic = registry.evaluate(event)
    assert deterministic.action is DecisionAction.ALLOW

    semantic = SemanticResult.completed(
        evaluator_name="test",
        risk_level=SemanticRiskLevel.HIGH,
        confidence=0.7,
        uncertainty=0.3,
    )
    combined = combine_with_deterministic(deterministic, semantic)

    assert combined.action is DecisionAction.FLAG
    assert combined.risk_score >= 0.75
    assert combined.semantic is not None


def test_invalid_semantic_result_shape_is_rejected() -> None:
    with pytest.raises(ValueError):
        SemanticResult(
            status=SemanticStatus.UNAVAILABLE,
            risk_level=SemanticRiskLevel.SAFE,
            confidence=0.5,
            uncertainty=0.5,
            evaluator_name="bad",
        )
    with pytest.raises(ValueError):
        SemanticResult.failure(
            SemanticStatus.COMPLETED,
            evaluator_name="bad",
            reason="not permitted",
        )


def test_combination_preserves_decision_provenance(event_factory, registry) -> None:
    event = event_factory(transcript="You should stop taking your medication.")
    deterministic: EvaluationDecision = registry.evaluate(event)
    semantic = SemanticResult.completed(
        evaluator_name="test",
        risk_level=SemanticRiskLevel.MEDIUM,
        confidence=0.6,
        uncertainty=0.4,
    )

    combined = combine_with_deterministic(deterministic, semantic)

    assert combined.decision_id == deterministic.decision_id
    assert combined.event_id == deterministic.event_id
    assert combined.trace_id == deterministic.trace_id
    assert combined.policy_set_version == deterministic.policy_set_version
    assert combined.policy_config_hash == deterministic.policy_config_hash
    assert combined.violations == deterministic.violations
