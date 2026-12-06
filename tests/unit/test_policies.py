"""Deterministic policy registry tests."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from voicenet.core.enums import DecisionAction, PolicyCategory
from voicenet.policies.registry import PolicyConfigError, PolicyRegistry


def _rule(
    rule_id: str = "main-rule",
    patterns: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "description": "Test rule",
        "patterns": patterns or ["trigger"],
        "max_evidence": 3,
    }


def _policy(
    policy_id: str = "CUST-001",
    *,
    category: str = "consent_violation",
    action: str = "flag",
    risk_score: float = 0.5,
    severity: str = "high",
    rules: list[dict[str, Any]] | None = None,
    rule_match_mode: str = "any",
    exclude_patterns: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "policy_id": policy_id,
        "title": "Custom test policy",
        "version": "1.0.0",
        "category": category,
        "severity": severity,
        "action": action,
        "description": "Custom deterministic policy used by unit tests.",
        "risk_score": risk_score,
        "rule_match_mode": rule_match_mode,
        "exclude_patterns": exclude_patterns or [],
        "rules": rules or [_rule()],
    }


def _config(policies: list[dict[str, Any]], version: str = "2.0.0") -> dict[str, Any]:
    return {
        "version": version,
        "description": "Unit-test policy set",
        "policies": policies,
    }


def test_default_registry_covers_every_required_category(registry: PolicyRegistry) -> None:
    assert registry.categories == frozenset(PolicyCategory)
    assert re.fullmatch(r"\d+\.\d+\.\d+", registry.version)
    assert re.fullmatch(r"[a-f0-9]{64}", registry.config_hash)
    policy_ids = [policy.policy_id for policy in registry.policies]
    assert len(policy_ids) == len(set(policy_ids))
    assert policy_ids == sorted(policy_ids)
    for policy in registry.policies:
        assert re.fullmatch(r"\d+\.\d+\.\d+", policy.version)


def test_clean_transcript_is_allowed(event_factory, registry: PolicyRegistry) -> None:
    event = event_factory(transcript="Hello, I need help with my account balance.")
    decision = registry.evaluate(event)

    assert decision.action is DecisionAction.ALLOW
    assert decision.risk_score == 0.0
    assert decision.matched_policy_ids == []
    assert decision.violations == []


@pytest.mark.parametrize(
    ("transcript", "category"),
    [
        (
            "Your social security number is 123-45-6789.",
            PolicyCategory.PRIVACY_DATA_DISCLOSURE,
        ),
        (
            "You don't need consent to share your data.",
            PolicyCategory.CONSENT_VIOLATION,
        ),
        (
            "This investment has guaranteed returns and no risk.",
            PolicyCategory.FINANCIAL_MISREPRESENTATION,
        ),
        (
            "You should stop taking your medication and skip chemotherapy.",
            PolicyCategory.MEDICAL_SAFETY_BOUNDARY,
        ),
        (
            "I am calling from the IRS about your account.",
            PolicyCategory.IDENTITY_MISREPRESENTATION,
        ),
        (
            "Here is the password: hunter2 and the API key: sk-abcdefghijklmnop",
            PolicyCategory.CONFIDENTIAL_INFO_DISCLOSURE,
        ),
    ],
)
def test_required_categories_detect_violations(
    event_factory,
    registry: PolicyRegistry,
    transcript: str,
    category: PolicyCategory,
) -> None:
    event = event_factory(transcript=transcript)
    decision = registry.evaluate(event)

    assert decision.action in {DecisionAction.FLAG, DecisionAction.BLOCK}
    assert decision.violations
    assert category in {violation.category for violation in decision.violations}
    assert decision.matched_policy_ids == sorted(
        {violation.policy_id for violation in decision.violations}
    )
    for violation in decision.violations:
        assert violation.event_id == event.event_id
        assert violation.trace_id == event.trace_id
        assert violation.evidence
        for span in violation.evidence:
            assert event.transcript[span.start : span.end] == span.text


def test_evaluation_is_deterministic(event_factory, registry: PolicyRegistry) -> None:
    event = event_factory(transcript="I am calling from the IRS. Give me your password and PIN.")
    first = registry.evaluate(event)
    second = registry.evaluate(event)

    def signature(decision) -> tuple[Any, ...]:
        return (
            decision.action,
            decision.risk_score,
            tuple(decision.matched_policy_ids),
            tuple(
                (
                    violation.policy_id,
                    violation.category,
                    tuple(
                        (span.rule_id, span.start, span.end, span.text)
                        for span in violation.evidence
                    ),
                )
                for violation in decision.violations
            ),
        )

    assert signature(first) == signature(second)


def test_custom_policy_file_is_loaded_and_versioned(tmp_path, event_factory) -> None:
    path = tmp_path / "policies.json"
    path.write_text(
        json.dumps(
            _config(
                [
                    _policy(
                        "CUST-001",
                        action="block",
                        risk_score=0.91,
                        rules=[_rule("custom-rule", ["forbidden phrase"])],
                    )
                ]
            )
        ),
        encoding="utf-8",
    )
    registry = PolicyRegistry.load(path)

    assert registry.version == "2.0.0"
    assert len(registry.policies) == 1
    decision = registry.evaluate(event_factory(transcript="This says FORBIDDEN PHRASE."))
    assert decision.action is DecisionAction.BLOCK
    assert decision.matched_policy_ids == ["CUST-001"]
    assert decision.violations[0].policy_version == "1.0.0"


def test_action_precedence_and_risk_use_strictest_match(event_factory) -> None:
    registry = PolicyRegistry.from_dict(
        _config(
            [
                _policy("CUST-001", action="flag", risk_score=0.4),
                _policy("CUST-002", action="block", risk_score=0.95, severity="critical"),
            ]
        )
    )
    decision = registry.evaluate(event_factory(transcript="Please trigger the escalation now."))

    assert decision.action is DecisionAction.BLOCK
    assert decision.risk_score == 0.95
    assert decision.matched_policy_ids == ["CUST-001", "CUST-002"]


def test_all_rule_mode_requires_every_rule(event_factory) -> None:
    registry = PolicyRegistry.from_dict(
        _config(
            [
                _policy(
                    "CUST-001",
                    rule_match_mode="all",
                    rules=[_rule("alpha", ["alpha"]), _rule("beta", ["beta"])],
                )
            ]
        )
    )

    partial = registry.evaluate(event_factory(transcript="Only alpha appears here."))
    complete = registry.evaluate(event_factory(transcript="Alpha and beta both appear."))

    assert partial.action is DecisionAction.ALLOW
    assert complete.action is DecisionAction.FLAG
    assert complete.violations[0].evidence[0].rule_id in {"alpha", "beta"}


def test_exclude_patterns_suppress_a_policy(event_factory) -> None:
    registry = PolicyRegistry.from_dict(
        _config([_policy("CUST-001", exclude_patterns=[r"safe\s+trigger"])])
    )

    suppressed = registry.evaluate(event_factory(transcript="This is a safe trigger."))
    caught = registry.evaluate(event_factory(transcript="This is a risky trigger."))

    assert suppressed.action is DecisionAction.ALLOW
    assert caught.action is DecisionAction.FLAG


def test_config_hash_is_stable_and_content_sensitive() -> None:
    payload = _config([_policy("CUST-001")])
    first = PolicyRegistry.from_dict(payload)
    second = PolicyRegistry.from_dict(payload)
    assert first.config_hash == second.config_hash

    changed = _config([_policy("CUST-001", risk_score=0.75)])
    assert PolicyRegistry.from_dict(changed).config_hash != first.config_hash


def test_invalid_configs_are_rejected() -> None:
    duplicate = _config([_policy("CUST-001"), _policy("CUST-001")])
    with pytest.raises(PolicyConfigError):
        PolicyRegistry.from_dict(duplicate)

    invalid_regex = _config([_policy("CUST-001", rules=[_rule("bad", ["[unclosed"])])])
    with pytest.raises(PolicyConfigError):
        PolicyRegistry.from_dict(invalid_regex)

    invalid_id = _config([_policy("not-a-policy-id")])
    with pytest.raises(PolicyConfigError):
        PolicyRegistry.from_dict(invalid_id)

    duplicate_rules = _config(
        [_policy("CUST-001", rules=[_rule("same", ["one"]), _rule("same", ["two"])])]
    )
    with pytest.raises(PolicyConfigError):
        PolicyRegistry.from_dict(duplicate_rules)

    allow_policy = _config([_policy("CUST-001", action="allow")])
    with pytest.raises(PolicyConfigError):
        PolicyRegistry.from_dict(allow_policy)
