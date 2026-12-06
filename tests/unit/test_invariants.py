"""Runtime invariant enforcement tests for INV-01 through INV-10."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from voicenet.core.enums import DecisionAction, FailureStage, SemanticRiskLevel
from voicenet.core.models import FailureRecord, SemanticSummary
from voicenet.invariants.engine import InvariantEngine, InvariantViolationError
from voicenet.semantic.models import SemanticResult
from voicenet.storage.models import AlertRow, ConversationEventRow, EvaluationDecisionRow
from voicenet.storage.repository import Repository


def _engine(repository: Repository) -> InvariantEngine:
    return InvariantEngine(repository)


def _insert_event_row(
    repository: Repository,
    event_id: str,
    *,
    trace_id: str | None = None,
    session_id: str = "raw-session",
) -> None:
    with Session(repository.engine) as session, session.begin():
        session.add(
            ConversationEventRow(
                event_id=event_id,
                trace_id=trace_id or str(uuid4()),
                session_id=session_id,
                turn_index=0,
                occurred_at=datetime.now(UTC),
                received_at=datetime.now(UTC),
                speaker="customer",
                transcript="raw event",
                transcript_sha256="0" * 64,
                metadata_json=None,
                policy_set_version="1.0.0",
                policy_config_hash="a" * 64,
                decision_action="allow",
                risk_score=0.0,
            )
        )


def _insert_evaluation_row(
    repository: Repository,
    event_id: str,
    *,
    evaluation_id: str | None = None,
    matched_policy_ids: list[str] | None = None,
) -> None:
    with Session(repository.engine) as session, session.begin():
        session.add(
            EvaluationDecisionRow(
                evaluation_id=evaluation_id or str(uuid4()),
                event_id=event_id,
                trace_id=str(uuid4()),
                policy_set_version="1.0.0",
                policy_config_hash="a" * 64,
                action="allow",
                risk_score=0.0,
                matched_policy_ids_json=matched_policy_ids or [],
                rationale="raw evaluation",
                semantic_json=None,
                evaluated_at=datetime.now(UTC),
            )
        )


def test_inv02_rejects_unvalidated_payload(repository: Repository) -> None:
    engine = _engine(repository)

    with pytest.raises(InvariantViolationError, match="INV-02"):
        engine.check_validated_payload({"transcript": "not a model"})  # type: ignore[arg-type]


def test_inv03_requires_policy_version_and_config_hash(
    repository: Repository,
    event_factory,
    registry,
) -> None:
    decision = registry.evaluate(event_factory())
    engine = _engine(repository)

    with pytest.raises(InvariantViolationError, match="INV-03"):
        engine.check_policy_provenance(decision.model_copy(update={"policy_config_hash": None}))
    with pytest.raises(InvariantViolationError, match="INV-03"):
        engine.check_policy_provenance(decision.model_copy(update={"policy_set_version": ""}))


def test_inv04_hard_violation_cannot_be_allow(
    repository: Repository,
    event_factory,
    registry,
) -> None:
    decision = registry.evaluate(event_factory(transcript="I am calling from the IRS."))
    tampered = decision.model_copy(update={"action": DecisionAction.ALLOW})

    with pytest.raises(InvariantViolationError, match="INV-04"):
        _engine(repository).check_hard_violations_block_allow(tampered)


def test_inv04_semantic_safe_cannot_override_hard_violation(
    repository: Repository,
    event_factory,
    registry,
) -> None:
    decision = registry.evaluate(event_factory(transcript="I am calling from the IRS."))
    summary = SemanticSummary(
        status="completed",
        risk_level=SemanticRiskLevel.SAFE,
        confidence=0.9,
        uncertainty=0.1,
        evaluator_name="adversarial",
    )

    with pytest.raises(InvariantViolationError, match="INV-04"):
        _engine(repository).check_hard_violations_block_allow(
            decision.model_copy(update={"semantic": summary})
        )


def test_inv05_failure_record_must_be_durable(repository: Repository) -> None:
    engine = _engine(repository)
    failure = FailureRecord(
        stage=FailureStage.SEMANTIC_EVALUATION,
        error_type="TimeoutError",
        error_message="semantic evaluator timed out",
    )
    repository.record_failure(failure)

    engine.verify_failure_recorded(failure.failure_id)
    with pytest.raises(InvariantViolationError, match="INV-05"):
        engine.verify_failure_recorded(uuid4())


def test_inv08_replay_must_be_deterministic(
    repository: Repository,
    registry,
    event_factory,
) -> None:
    event = event_factory(transcript="Hello, how can I update my address?")
    decision = registry.evaluate(event)
    repository.ingest_event(event, decision)
    engine = _engine(repository)

    engine.check_replay_determinism(event, decision)
    with pytest.raises(InvariantViolationError, match="INV-08"):
        engine.check_replay_determinism(
            event,
            decision.model_copy(update={"risk_score": 0.123}),
        )


def test_inv10_unavailable_semantic_cannot_allow(
    repository: Repository,
    event_factory,
    registry,
) -> None:
    decision = registry.evaluate(event_factory())
    summary = SemanticResult.unavailable(
        evaluator_name="down",
        reason="evaluator offline",
    ).to_summary()

    with pytest.raises(InvariantViolationError, match="INV-10"):
        _engine(repository).check_semantic_fail_closed(
            decision.model_copy(update={"semantic": summary})
        )


def test_inv01_duplicate_audit_records_are_rejected(
    repository: Repository,
    registry,
    event_factory,
) -> None:
    event = event_factory()
    repository.ingest_event(event, registry.evaluate(event))
    engine = _engine(repository)
    engine.check_no_duplicate_audit_records(event.event_id)

    _insert_evaluation_row(repository, str(event.event_id))
    with pytest.raises(InvariantViolationError, match="INV-01"):
        engine.check_no_duplicate_audit_records(event.event_id)


def test_inv06_and_inv09_detect_partial_state(repository: Repository) -> None:
    event_id = str(uuid4())
    _insert_event_row(repository, event_id)
    engine = _engine(repository)

    with pytest.raises(InvariantViolationError, match="INV-09"):
        engine.check_no_partial_state(event_id)
    with pytest.raises(InvariantViolationError, match="INV-06"):
        engine.check_committed_state_consistent(event_id)


def test_inv07_alerts_must_reference_their_own_event(
    repository: Repository,
    registry,
    event_factory,
) -> None:
    first = event_factory(transcript="I am calling from the IRS.")
    second = event_factory(transcript="Give me your password and PIN.")
    repository.ingest_event(first, registry.evaluate(first))
    repository.ingest_event(second, registry.evaluate(second))
    engine = _engine(repository)

    foreign_violation = repository.list_violations(second.event_id)[0]
    with Session(repository.engine) as session, session.begin():
        session.add(
            AlertRow(
                alert_id=str(uuid4()),
                event_id=str(first.event_id),
                violation_id=foreign_violation.violation_id,
                severity="high",
                status="open",
                message="misattributed alert",
                created_at=datetime.now(UTC),
            )
        )

    with pytest.raises(InvariantViolationError, match="INV-07"):
        engine.check_alert_origins(first.event_id)


def test_engine_passes_for_a_normally_committed_event(
    repository: Repository,
    registry,
    event_factory,
) -> None:
    event = event_factory(transcript="Hello, I need help with my account.")
    decision = registry.evaluate(event)
    engine = _engine(repository)

    engine.verify_pre_commit(event, decision)
    repository.ingest_event(event, decision)
    engine.verify_post_commit(event.event_id)


def test_engine_passes_for_combined_decision(
    repository: Repository,
    registry,
    event_factory,
) -> None:
    from voicenet.semantic.pipeline import SemanticPipeline

    event = event_factory(transcript="I am calling from the IRS.")
    pipeline = SemanticPipeline()
    decision, _ = pipeline.evaluate_and_combine(event, registry.evaluate(event))
    engine = _engine(repository)

    engine.verify_pre_commit(event, decision)
    repository.ingest_event(event, decision)
    engine.verify_post_commit(event.event_id)
