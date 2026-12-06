"""Transactional persistence tests using isolated SQLite databases."""

from __future__ import annotations

from uuid import uuid4

import pytest

from voicenet.core.enums import (
    DecisionAction,
    FailureStage,
    PolicyCategory,
)
from voicenet.core.errors import (
    DuplicateEventError,
    FailurePersistenceError,
    PolicyVersionConflictError,
)
from voicenet.core.models import FailureRecord
from voicenet.policies.registry import PolicyRegistry
from voicenet.storage.repository import Repository


def test_ingestion_persists_event_evaluation_violation_alert_and_version(
    repository: Repository,
    registry: PolicyRegistry,
    event_factory,
) -> None:
    event = event_factory(
        transcript="Here is the password: hunter2. The API key: sk-abcdefghijklmnop",
        metadata={"channel": "voice", "campaign": 7},
    )
    decision = registry.evaluate(event)

    result = repository.ingest_event(event, decision)

    assert result.event_id == event.event_id
    assert result.evaluation_id == decision.decision_id
    assert result.action is DecisionAction.BLOCK
    assert len(result.violation_ids) == len(decision.violations)
    assert len(result.alert_ids) == len(decision.violations)

    stored = repository.get_event(event.event_id)
    assert stored is not None
    assert stored.transcript == event.transcript
    assert stored.transcript_sha256 == event.transcript_sha256
    assert stored.metadata_json == {"channel": "voice", "campaign": 7}
    assert stored.decision_action == "block"
    assert stored.policy_set_version == registry.version
    assert stored.policy_config_hash == registry.config_hash

    evaluation = repository.get_latest_evaluation(event.event_id)
    assert evaluation is not None
    assert evaluation.evaluation_id == str(decision.decision_id)
    assert evaluation.action == "block"
    assert evaluation.matched_policy_ids_json == decision.matched_policy_ids

    violations = repository.list_violations(event.event_id)
    assert len(violations) == len(decision.violations)
    assert {row.policy_id for row in violations} == set(decision.matched_policy_ids)
    assert all(row.evidence_json for row in violations)

    alerts = repository.list_alerts(event.event_id)
    assert len(alerts) == len(result.alert_ids)
    assert {row.status for row in alerts} == {"open"}

    version = repository.get_policy_version(registry.version)
    assert version is not None
    assert version.config_hash == registry.config_hash
    assert repository.healthcheck() is True


def test_clean_event_persists_without_violations_or_alerts(
    repository: Repository,
    registry: PolicyRegistry,
    event_factory,
) -> None:
    event = event_factory(transcript="Hello, how can I update my mailing address?")
    decision = registry.evaluate(event)
    result = repository.ingest_event(event, decision)

    assert result.action is DecisionAction.ALLOW
    assert result.violation_ids == ()
    assert result.alert_ids == ()
    assert repository.list_violations(event.event_id) == []
    assert repository.list_alerts(event.event_id) == []


def test_duplicate_event_rolls_back_and_preserves_first_ingestion(
    repository: Repository,
    registry: PolicyRegistry,
    event_factory,
) -> None:
    event = event_factory(transcript="I am calling from the IRS.")
    decision = registry.evaluate(event)
    first = repository.ingest_event(event, decision)

    with pytest.raises(DuplicateEventError):
        repository.ingest_event(event, decision)

    assert repository.count_events() == 1
    assert len(repository.list_evaluations(event.event_id)) == 1
    assert len(repository.list_violations(event.event_id)) == len(first.violation_ids)
    assert len(repository.list_alerts(event.event_id)) == len(first.alert_ids)


def test_mismatched_decision_is_rejected_before_any_write(
    repository: Repository,
    registry: PolicyRegistry,
    event_factory,
) -> None:
    event = event_factory()
    decision = registry.evaluate(event)

    wrong_event = decision.model_copy(update={"event_id": uuid4()})
    with pytest.raises(ValueError, match="event_id mismatch"):
        repository.ingest_event(event, wrong_event)

    wrong_trace = decision.model_copy(update={"trace_id": uuid4()})
    with pytest.raises(ValueError, match="trace_id mismatch"):
        repository.ingest_event(event, wrong_trace)

    assert repository.count_events() == 0
    assert repository.list_evaluations(event.event_id) == []
    assert repository.list_failures() == []


def test_ingestion_requires_a_policy_config_hash(
    repository: Repository,
    registry: PolicyRegistry,
    event_factory,
) -> None:
    event = event_factory()
    decision = registry.evaluate(event).model_copy(update={"policy_config_hash": None})

    with pytest.raises(ValueError, match="policy_config_hash"):
        repository.ingest_event(event, decision)
    assert repository.count_events() == 0


def test_policy_version_registration_is_idempotent_and_conflict_safe(
    repository: Repository,
) -> None:
    assert repository.register_policy_version("9.9.9", "a" * 64, policy_count=3) is True
    assert repository.register_policy_version("9.9.9", "a" * 64, policy_count=3) is False

    with pytest.raises(PolicyVersionConflictError):
        repository.register_policy_version("9.9.9", "b" * 64, policy_count=3)

    with pytest.raises(ValueError):
        repository.register_policy_version("9.9.8", "not-a-hash")


def test_failure_records_are_durable_and_independent(
    repository: Repository,
    registry: PolicyRegistry,
    event_factory,
) -> None:
    event = event_factory()
    decision = registry.evaluate(event)
    repository.ingest_event(event, decision)

    failure = FailureRecord(
        trace_id=event.trace_id,
        event_id=event.event_id,
        stage=FailureStage.PERSISTENCE,
        error_type="OperationalError",
        error_message="database briefly unavailable",
        payload={"attempt": 1},
    )
    repository.record_failure(failure)

    failures = repository.list_failures(event.event_id)
    assert len(failures) == 1
    assert failures[0].failure_id == str(failure.failure_id)
    assert failures[0].stage == "persistence"
    assert failures[0].durable is True
    assert repository.count_events() == 1

    with pytest.raises(FailurePersistenceError):
        repository.record_failure(failure)

    orphan_failure = FailureRecord(
        stage=FailureStage.VALIDATION,
        error_type="ValidationError",
        error_message="rejected before persistence",
        event_id=uuid4(),
    )
    repository.record_failure(orphan_failure)
    assert len(repository.list_failures(orphan_failure.event_id)) == 1


def test_violations_can_be_filtered_by_event_and_category(
    repository: Repository,
    registry: PolicyRegistry,
    event_factory,
) -> None:
    first = event_factory(transcript="You should stop taking your medication.")
    second = event_factory(transcript="I am calling from the IRS.")
    repository.ingest_event(first, registry.evaluate(first))
    repository.ingest_event(second, registry.evaluate(second))

    medical = repository.list_violations(
        first.event_id,
        category=PolicyCategory.MEDICAL_SAFETY_BOUNDARY,
    )
    assert len(medical) == 1
    assert medical[0].category == "medical_safety_boundary"

    assert (
        repository.list_violations(
            first.event_id,
            category=PolicyCategory.IDENTITY_MISREPRESENTATION,
        )
        == []
    )
    assert len(repository.list_alerts()) == 2
