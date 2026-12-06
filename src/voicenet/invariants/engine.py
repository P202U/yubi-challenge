"""Runtime invariant verification for evaluation outcomes.

The engine is split into a pre-commit pass (payload, provenance, fail-closed
semantics, replay determinism) and a post-commit pass (durable state, alert
origins, rollback completeness). A violation raises
:class:`InvariantViolationError`, which the ingestion route converts into a
durable failure record and a 500 response.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from uuid import UUID

from voicenet.core.enums import (
    SEVERITY_PRIORITY,
    DecisionAction,
    SemanticRiskLevel,
    SemanticStatus,
    Severity,
)
from voicenet.core.errors import VoiceNetError
from voicenet.core.models import ConversationEvent, EvaluationDecision
from voicenet.storage.models import (
    AlertRow,
    ConversationEventRow,
    EvaluationDecisionRow,
    ViolationRow,
)
from voicenet.storage.repository import Repository

_HASH_PATTERN = re.compile(r"^[a-f0-9]{64}$")
_HARD_SEVERITIES = frozenset({Severity.HIGH, Severity.CRITICAL})


class InvariantViolationError(VoiceNetError):
    """A runtime invariant (INV-01..INV-10) was violated."""

    def __init__(self, invariant_id: str, message: str) -> None:
        self.invariant_id = invariant_id
        super().__init__(f"{invariant_id}: {message}")


def _fail(invariant_id: str, message: str) -> None:
    raise InvariantViolationError(invariant_id, message)


def _is_hard_violation(decision: EvaluationDecision) -> bool:
    return any(
        violation.action is DecisionAction.BLOCK or violation.severity in _HARD_SEVERITIES
        for violation in decision.violations
    )


@dataclass(frozen=True, slots=True)
class _PostCommitState:
    """One consistent snapshot of all rows belonging to a committed event."""

    event: ConversationEventRow | None
    evaluations: list[EvaluationDecisionRow]
    violations: list[ViolationRow]
    alerts: list[AlertRow]


class InvariantEngine:
    """Verify INV-01 through INV-10 against a repository-backed pipeline."""

    def __init__(self, repository: Repository) -> None:
        self._repository = repository

    # ------------------------------------------------------------------
    # Pre-commit checks: run before the ingestion transaction starts.
    # ------------------------------------------------------------------
    def verify_pre_commit(
        self,
        event: ConversationEvent,
        decision: EvaluationDecision,
    ) -> None:
        self.check_validated_payload(event)
        self.check_policy_provenance(decision)
        self.check_hard_violations_block_allow(decision)
        self.check_replay_determinism(event, decision)
        self.check_semantic_fail_closed(decision)

    def check_validated_payload(self, event: ConversationEvent) -> None:
        """INV-02: only validated, non-empty payloads enter evaluation."""

        if not isinstance(event, ConversationEvent):
            _fail("INV-02", f"payload is {type(event).__name__}, expected ConversationEvent")
        if not event.transcript.strip():
            _fail("INV-02", "payload transcript is empty after validation")
        if event.event_id is None or event.trace_id is None:
            _fail("INV-02", "payload is missing event_id or trace_id")

    def check_policy_provenance(self, decision: EvaluationDecision) -> None:
        """INV-03: every evaluation carries a policy version and config hash."""

        if not decision.policy_set_version.strip():
            _fail("INV-03", "decision is missing a non-empty policy_set_version")
        if not decision.policy_config_hash:
            _fail("INV-03", "decision is missing a policy_config_hash")
        if not _HASH_PATTERN.fullmatch(decision.policy_config_hash):
            _fail("INV-03", "policy_config_hash is not a SHA-256 hex digest")

    def check_hard_violations_block_allow(self, decision: EvaluationDecision) -> None:
        """INV-04: a hard deterministic violation forbids ALLOW/SAFE."""

        if _is_hard_violation(decision) and decision.action is DecisionAction.ALLOW:
            _fail("INV-04", "a hard deterministic violation cannot produce action=allow")
        if decision.violations and decision.action is DecisionAction.ALLOW:
            _fail("INV-04", "any deterministic violation cannot produce action=allow")
        if (
            decision.violations
            and decision.semantic is not None
            and decision.semantic.risk_level is SemanticRiskLevel.SAFE
        ):
            _fail("INV-04", "semantic layer cannot downgrade a violation to SAFE")

    def check_replay_determinism(
        self,
        event: ConversationEvent,
        decision: EvaluationDecision,
    ) -> None:
        """INV-08: identical event + policy version yields identical decision."""

        existing = self._repository.get_latest_evaluation(event.event_id)
        if existing is None:
            return
        if existing.policy_set_version != decision.policy_set_version:
            # Different policy provenance: replay equivalence does not apply.
            return
        if existing.action != decision.action.value:
            _fail(
                "INV-08",
                f"replay action {decision.action.value!r} differs from stored {existing.action!r}",
            )
        if abs(existing.risk_score - decision.risk_score) > 1e-9:
            _fail(
                "INV-08",
                f"replay risk_score {decision.risk_score} differs from "
                f"stored {existing.risk_score}",
            )
        if existing.matched_policy_ids_json != list(decision.matched_policy_ids):
            _fail("INV-08", "replay matched_policy_ids differ from stored evaluation")

    def check_semantic_fail_closed(self, decision: EvaluationDecision) -> None:
        """INV-10: unavailable/timed-out/failed semantics never become SAFE/ALLOW."""

        semantic = decision.semantic
        if semantic is None:
            return
        if semantic.status is not SemanticStatus.COMPLETED:
            if semantic.risk_level is not SemanticRiskLevel.UNKNOWN:
                _fail(
                    "INV-10",
                    "non-completed semantic status cannot carry a known risk level",
                )
            if decision.action is DecisionAction.ALLOW:
                _fail(
                    "INV-10",
                    f"semantic status {semantic.status.value} cannot produce action=allow",
                )
        if semantic.risk_level is SemanticRiskLevel.SAFE and _is_hard_violation(decision):
            _fail("INV-10", "semantic SAFE cannot coerce a hard violation to SAFE")

    # ------------------------------------------------------------------
    # Post-commit checks: verify durable, complete DB state.
    # ------------------------------------------------------------------
    def _load_post_commit_state(self, event_id: UUID | str) -> _PostCommitState:
        return _PostCommitState(
            event=self._repository.get_event(event_id),
            evaluations=self._repository.list_evaluations(event_id),
            violations=self._repository.list_violations(event_id),
            alerts=self._repository.list_alerts(event_id),
        )

    def verify_post_commit(self, event_id: UUID | str) -> None:
        # Load the event's rows once; all four checks reason over the same
        # snapshot instead of re-querying PostgreSQL thirteen times.
        state = self._load_post_commit_state(event_id)
        self._check_no_duplicate_audit_records(state, event_id)
        self._check_no_partial_state(state)
        self._check_alert_origins(state, event_id)
        self._check_committed_state_consistent(state, event_id)

    def check_no_duplicate_audit_records(self, event_id: UUID | str) -> None:
        """INV-01: exactly one event row and at most one evaluation per event."""

        self._check_no_duplicate_audit_records(
            self._load_post_commit_state(event_id),
            event_id,
        )

    def _check_no_duplicate_audit_records(
        self,
        state: _PostCommitState,
        event_id: UUID | str,
    ) -> None:
        if state.event is None:
            _fail("INV-01", "expected a committed event row")
        if len(state.evaluations) > 1:
            _fail(
                "INV-01",
                f"found {len(state.evaluations)} audit evaluations for one event_id",
            )

    def check_no_partial_state(self, event_id: UUID | str) -> None:
        """INV-09: a committed event has evaluation/violation/alert rows or none."""

        self._check_no_partial_state(self._load_post_commit_state(event_id))

    def _check_no_partial_state(self, state: _PostCommitState) -> None:
        if state.event is None:
            if state.evaluations or state.violations or state.alerts:
                _fail("INV-09", "orphan evaluation/violation/alert rows without an event")
            return
        if not state.evaluations:
            _fail("INV-09", "committed event is missing its evaluation row")
        evaluation_ids = {row.evaluation_id for row in state.evaluations}
        for violation in state.violations:
            if violation.evaluation_id not in evaluation_ids:
                _fail("INV-09", "violation row references a missing evaluation")
        # Alerts are only required for high/critical findings; a violation may
        # legitimately be below the alert threshold.
        if state.alerts and not state.violations:
            _fail("INV-09", "alert rows exist without violations")

    def check_alert_origins(self, event_id: UUID | str) -> None:
        """INV-07: every alert references an existing event and violation."""

        self._check_alert_origins(self._load_post_commit_state(event_id), event_id)

    def _check_alert_origins(
        self,
        state: _PostCommitState,
        event_id: UUID | str,
    ) -> None:
        violation_ids = {row.violation_id for row in state.violations}
        for alert in state.alerts:
            if state.event is None or alert.event_id != str(event_id):
                _fail("INV-07", f"alert {alert.alert_id} references a missing event")
            if alert.violation_id not in violation_ids:
                _fail("INV-07", f"alert {alert.alert_id} references a missing violation")

    def check_committed_state_consistent(self, event_id: UUID | str) -> None:
        """INV-06: concurrent submissions leave one complete, consistent state."""

        self._check_committed_state_consistent(
            self._load_post_commit_state(event_id),
            event_id,
        )

    def _check_committed_state_consistent(
        self,
        state: _PostCommitState,
        event_id: UUID | str,
    ) -> None:
        if state.event is None:
            _fail("INV-06", "committed event row is missing")
        if len(state.evaluations) != 1:
            _fail(
                "INV-06",
                f"expected exactly one evaluation, found {len(state.evaluations)}",
            )
        evaluation = state.evaluations[0]
        if evaluation.event_id != str(event_id):
            _fail("INV-06", "evaluation event_id does not match the committed event")
        for violation in state.violations:
            if violation.policy_id not in evaluation.matched_policy_ids_json:
                _fail("INV-06", "violation policy is absent from the committed evaluation")
        expected_alerts = sum(
            1
            for violation in state.violations
            if SEVERITY_PRIORITY[Severity(violation.severity)] >= SEVERITY_PRIORITY[Severity.HIGH]
            or violation.action == DecisionAction.BLOCK.value
        )
        if len(state.alerts) != expected_alerts:
            _fail(
                "INV-06",
                f"expected {expected_alerts} alert(s) for {len(state.violations)} "
                f"violation(s), found {len(state.alerts)}",
            )

    # ------------------------------------------------------------------
    # INV-05: evaluation/persistence/semantic failures are durable.
    # ------------------------------------------------------------------
    def verify_failure_recorded(self, failure_id: UUID | str) -> None:
        """INV-05: a reported failure must have a durable failure row."""

        failures = self._repository.list_failures()
        if not any(row.failure_id == str(failure_id) for row in failures):
            _fail("INV-05", f"failure {failure_id} was not recorded durably")
