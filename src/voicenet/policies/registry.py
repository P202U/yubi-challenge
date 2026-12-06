"""Policy configuration models and deterministic matching."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from voicenet.core.constants import MAX_EVIDENCE_SPANS, MAX_RATIONALE_CHARS
from voicenet.core.enums import (
    ACTION_PRIORITY,
    DecisionAction,
    PolicyCategory,
    Severity,
)
from voicenet.core.models import ConversationEvent, EvaluationDecision, EvidenceSpan, Violation
from voicenet.core.normalization import normalize_timestamp
from voicenet.core.types import PolicyId, PolicyVersion

RULE_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{2,63}$"
MAX_PATTERN_CHARS = 500
MAX_PATTERNS_PER_RULE = 50


class PolicyConfigError(ValueError):
    """The policy configuration document is invalid or unreadable."""


class PolicyRule(BaseModel):
    """A named group of deterministic regular expressions."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str = Field(pattern=RULE_ID_PATTERN)
    description: str = Field(min_length=1, max_length=500)
    patterns: list[str] = Field(min_length=1, max_length=MAX_PATTERNS_PER_RULE)
    case_sensitive: bool = False
    max_evidence: int = Field(default=3, ge=1, le=MAX_EVIDENCE_SPANS)

    @field_validator("patterns")
    @classmethod
    def _validate_patterns(cls, value: list[str]) -> list[str]:
        for pattern in value:
            if not pattern:
                raise ValueError("patterns must not be empty")
            if len(pattern) > MAX_PATTERN_CHARS:
                raise ValueError(f"patterns must be at most {MAX_PATTERN_CHARS} characters")
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid regular expression {pattern!r}: {exc}") from exc
        return value


class PolicyDefinition(BaseModel):
    """One versioned, configurable policy."""

    model_config = ConfigDict(extra="forbid")

    policy_id: PolicyId
    title: str = Field(min_length=1, max_length=200)
    version: PolicyVersion
    category: PolicyCategory
    severity: Severity
    action: DecisionAction
    description: str = Field(min_length=1, max_length=MAX_RATIONALE_CHARS)
    risk_score: float = Field(ge=0.0, le=1.0)
    rule_match_mode: Literal["any", "all"] = "any"
    exclude_patterns: list[str] = Field(default_factory=list, max_length=MAX_PATTERNS_PER_RULE)
    rules: list[PolicyRule] = Field(min_length=1)

    @field_validator("action")
    @classmethod
    def _reject_allow_action(cls, value: DecisionAction) -> DecisionAction:
        if value is DecisionAction.ALLOW:
            raise ValueError("a policy must use action=flag or action=block")
        return value

    @field_validator("exclude_patterns")
    @classmethod
    def _validate_exclude_patterns(cls, value: list[str]) -> list[str]:
        for pattern in value:
            if not pattern:
                raise ValueError("exclude_patterns must not be empty")
            if len(pattern) > MAX_PATTERN_CHARS:
                raise ValueError(f"exclude_patterns must be at most {MAX_PATTERN_CHARS} characters")
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(f"invalid exclude pattern {pattern!r}: {exc}") from exc
        return value

    @field_validator("rules")
    @classmethod
    def _unique_rules(cls, value: list[PolicyRule]) -> list[PolicyRule]:
        rule_ids = [rule.rule_id for rule in value]
        if len(set(rule_ids)) != len(rule_ids):
            raise ValueError("rule_id values must be unique within a policy")
        return value


class PolicySetConfig(BaseModel):
    """A complete versioned policy document loaded from JSON."""

    model_config = ConfigDict(extra="forbid")

    version: PolicyVersion
    description: str = Field(default="", max_length=MAX_RATIONALE_CHARS)
    effective_at: datetime | None = None
    policies: list[PolicyDefinition] = Field(min_length=1)

    @field_validator("effective_at")
    @classmethod
    def _normalize_effective_at(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        try:
            return normalize_timestamp(value)
        except ValueError as exc:
            raise ValueError(f"effective_at is invalid: {exc}") from exc

    @field_validator("policies")
    @classmethod
    def _unique_policies(cls, value: list[PolicyDefinition]) -> list[PolicyDefinition]:
        policy_ids = [policy.policy_id for policy in value]
        if len(set(policy_ids)) != len(policy_ids):
            raise ValueError("policy_id values must be unique")
        return sorted(value, key=lambda policy: policy.policy_id)

    @property
    def config_hash(self) -> str:
        """Canonical SHA-256 over the validated document."""

        canonical = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _compile_flags(case_sensitive: bool) -> int:
    return 0 if case_sensitive else re.IGNORECASE


def _find_hits(
    rule: PolicyRule,
    text: str,
) -> list[tuple[int, int, str]]:
    hits: list[tuple[int, int, str]] = []
    seen: set[tuple[int, int]] = set()
    flags = _compile_flags(rule.case_sensitive)
    for pattern in rule.patterns:
        for match in re.finditer(pattern, text, flags):
            start, end = match.span()
            if end <= start:
                continue
            if (start, end) in seen:
                continue
            # Evidence spans are bounded so a pathological config cannot
            # produce unbounded records.
            end = min(end, start + 2_000)
            seen.add((start, end))
            hits.append((start, end, text[start:end]))
            if len(hits) >= rule.max_evidence:
                return sorted(hits)
    return sorted(hits)


class PolicyRegistry:
    """Immutable, versioned registry that evaluates text deterministically."""

    def __init__(self, config: PolicySetConfig) -> None:
        self._config = config
        self._policies = tuple(config.policies)
        self._version = config.version
        self._config_hash = config.config_hash

    @classmethod
    def load(cls, path: str | Path | None = None) -> PolicyRegistry:
        """Load a policy document from a path or the packaged default."""

        if path is not None:
            try:
                raw = Path(path).expanduser().read_text(encoding="utf-8")
            except OSError as exc:
                raise PolicyConfigError(f"cannot read policy config {path}: {exc}") from exc
        else:
            from importlib import resources

            raw = (
                resources.files("voicenet.policies")
                .joinpath("default_policies.json")
                .read_text(encoding="utf-8")
            )
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise PolicyConfigError(f"policy config is not valid JSON: {exc}") from exc
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> PolicyRegistry:
        try:
            config = PolicySetConfig.model_validate(payload)
        except ValueError as exc:
            raise PolicyConfigError(f"invalid policy config: {exc}") from exc
        return cls(config)

    @property
    def version(self) -> str:
        return self._version

    @property
    def config_hash(self) -> str:
        return self._config_hash

    @property
    def policies(self) -> tuple[PolicyDefinition, ...]:
        return self._policies

    @property
    def categories(self) -> frozenset[PolicyCategory]:
        return frozenset(policy.category for policy in self._policies)

    def evaluate(
        self,
        event: ConversationEvent,
        *,
        evaluated_at: datetime | None = None,
    ) -> EvaluationDecision:
        """Evaluate an event and return a fully cross-referenced decision."""

        timestamp = normalize_timestamp(evaluated_at or datetime.now(UTC))
        text = event.transcript
        violations: list[Violation] = []

        for policy in self._policies:
            if self._excluded(policy, text):
                continue
            matched_rules: list[tuple[PolicyRule, list[tuple[int, int, str]]]] = []
            for rule in policy.rules:
                hits = _find_hits(rule, text)
                if hits:
                    matched_rules.append((rule, hits))

            if not matched_rules:
                continue
            if policy.rule_match_mode == "all" and len(matched_rules) != len(policy.rules):
                continue

            evidence: list[EvidenceSpan] = []
            matched_rule_ids: list[str] = []
            for rule, hits in matched_rules:
                matched_rule_ids.append(rule.rule_id)
                for start, end, hit_text in hits:
                    if len(evidence) >= MAX_EVIDENCE_SPANS:
                        break
                    evidence.append(
                        EvidenceSpan(
                            rule_id=rule.rule_id,
                            start=start,
                            end=end,
                            text=hit_text,
                        )
                    )
                if len(evidence) >= MAX_EVIDENCE_SPANS:
                    break

            violations.append(
                Violation(
                    event_id=event.event_id,
                    trace_id=event.trace_id,
                    policy_id=policy.policy_id,
                    policy_version=policy.version,
                    category=policy.category,
                    severity=policy.severity,
                    action=policy.action,
                    risk_contribution=policy.risk_score,
                    explanation=policy.description,
                    evidence=evidence,
                    detected_at=timestamp,
                )
            )

        action = DecisionAction.ALLOW
        for violation in violations:
            if ACTION_PRIORITY[violation.action] > ACTION_PRIORITY[action]:
                action = violation.action
        risk_score = max((item.risk_contribution for item in violations), default=0.0)
        matched_ids = sorted({item.policy_id for item in violations})
        rationale = (
            f"Deterministic policy set {self._version} matched "
            f"{len(violations)} policy(ies): {', '.join(matched_ids)}"
            if violations
            else f"Deterministic policy set {self._version} found no violations"
        )

        return EvaluationDecision(
            event_id=event.event_id,
            trace_id=event.trace_id,
            policy_set_version=self._version,
            policy_config_hash=self._config_hash,
            action=action,
            risk_score=risk_score,
            matched_policy_ids=matched_ids,
            violations=violations,
            rationale=rationale,
            evaluated_at=timestamp,
        )

    @staticmethod
    def _excluded(policy: PolicyDefinition, text: str) -> bool:
        return any(re.search(pattern, text, re.IGNORECASE) for pattern in policy.exclude_patterns)
