"""Failure-injection and lifecycle resilience tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

import voicenet.storage.repository as repository_module
from tests.fixtures import (
    BENIGN_TRANSCRIPT,
    HARD_VIOLATION_TRANSCRIPT,
    RaisingEvaluator,
    SlowEvaluator,
    build_app,
    build_settings,
    event_payload,
)
from voicenet.core.errors import PolicyVersionConflictError
from voicenet.main import create_app
from voicenet.semantic.llm import ExternalLLMAdapter
from voicenet.semantic.pipeline import SemanticPipeline


class _ExplodingAlertRow:
    def __init__(self, **_kwargs) -> None:
        raise RuntimeError("simulated database failure while inserting an alert")


def test_database_outage_mid_ingestion_rolls_back_and_records_failure(
    tmp_path,
    monkeypatch,
) -> None:
    app = build_app(tmp_path)
    payload = event_payload(transcript=BENIGN_TRANSCRIPT)
    with TestClient(app) as client:
        repository = app.state.repository

        def outage(*_args, **_kwargs):
            raise OperationalError("INSERT", {}, Exception("database connection lost"))

        monkeypatch.setattr(repository, "_ensure_policy_version", outage)
        response = client.post("/events", json=payload)

        assert response.status_code == 500
        detail = response.json()["detail"]
        assert detail["code"] == "persistence_failed"
        assert repository.count_events() == 0
        assert repository.list_evaluations(payload["event_id"]) == []

        failures = repository.list_failures()
        assert len(failures) == 1
        assert failures[0].stage == "persistence"
        assert failures[0].durable is True
        assert failures[0].error_type == "PersistenceError"


def test_database_failure_mid_commit_rolls_back_all_rows(tmp_path, monkeypatch) -> None:
    app = build_app(tmp_path)
    monkeypatch.setattr(repository_module, "AlertRow", _ExplodingAlertRow)

    with TestClient(app) as client:
        payload = event_payload(transcript=HARD_VIOLATION_TRANSCRIPT)
        response = client.post("/events", json=payload)
        # Restore the ORM class before querying so the test can count real rows.
        monkeypatch.undo()
        repository = app.state.repository

        assert response.status_code == 500
        assert response.json()["detail"]["code"] == "ingestion_failed"
        assert repository.count_events() == 0
        assert repository.list_evaluations(payload["event_id"]) == []
        assert repository.list_violations(payload["event_id"]) == []
        assert repository.list_alerts(payload["event_id"]) == []

        failures = repository.list_failures(payload["event_id"])
        assert len(failures) == 1
        assert failures[0].stage == "ingestion"
        assert failures[0].durable is True


def test_semantic_timeout_fails_closed_and_persists_failure(tmp_path) -> None:
    app = build_app(tmp_path, semantic_timeout_seconds=0.01)
    with TestClient(app) as client:
        app.state.semantic_pipeline = SemanticPipeline(
            SlowEvaluator(delay_seconds=0.5),
            timeout_seconds=0.01,
        )
        response = client.post("/events", json=event_payload(transcript=BENIGN_TRANSCRIPT))

    assert response.status_code == 201
    body = response.json()
    assert body["action"] == "flag"
    assert body["semantic"]["status"] == "timeout"
    assert body["semantic"]["risk_level"] == "unknown"
    assert body["semantic"]["confidence"] == 0.0

    failures = app.state.repository.list_failures(body["event_id"])
    assert len(failures) == 1
    assert failures[0].stage == "semantic_evaluation"


def test_semantic_runtime_exception_fails_closed_and_persists_failure(tmp_path) -> None:
    app = build_app(tmp_path)
    with TestClient(app) as client:
        app.state.semantic_pipeline = SemanticPipeline(RaisingEvaluator())
        response = client.post("/events", json=event_payload(transcript=BENIGN_TRANSCRIPT))

    assert response.status_code == 201
    body = response.json()
    assert body["action"] == "flag"
    assert body["semantic"]["status"] == "failed"
    assert body["semantic"]["risk_level"] == "unknown"

    stored = app.state.repository.get_latest_evaluation(body["event_id"])
    assert stored is not None
    assert stored.action == "flag"
    assert stored.semantic_json is not None
    assert stored.semantic_json["status"] == "failed"

    failures = app.state.repository.list_failures(body["event_id"])
    assert failures and failures[0].stage == "semantic_evaluation"


def test_conflicting_policy_version_is_rejected_without_partial_state(
    tmp_path,
    monkeypatch,
) -> None:
    app = build_app(tmp_path)
    with TestClient(app) as client:
        repository = app.state.repository

        with pytest.raises(PolicyVersionConflictError):
            repository.register_policy_version("1.0.0", "0" * 64)

        original_evaluate = app.state.registry.evaluate

        def conflicting(event):
            decision = original_evaluate(event)
            return decision.model_copy(update={"policy_config_hash": "0" * 64})

        monkeypatch.setattr(app.state.registry, "evaluate", conflicting)
        response = client.post("/events", json=event_payload())

        assert response.status_code == 500
        assert response.json()["detail"]["code"] == "policy_version_conflict"
        assert repository.count_events() == 0

        registered = repository.get_policy_version("1.0.0")
        assert registered is not None
        assert registered.config_hash == app.state.registry.config_hash
        failures = repository.list_failures()
        assert len(failures) == 1
        assert failures[0].stage == "persistence"
        assert failures[0].error_type == "PolicyVersionConflictError"


def test_duplicate_event_id_with_conflicting_content_keeps_original_audit(tmp_path) -> None:
    app = build_app(tmp_path)
    original = event_payload(transcript=HARD_VIOLATION_TRANSCRIPT, session_id="version-a")
    conflicting = event_payload(
        transcript=BENIGN_TRANSCRIPT,
        session_id="version-b",
        event_id=original["event_id"],
        turn_index=99,
    )

    with TestClient(app) as client:
        first = client.post("/events", json=original)
        duplicate = client.post("/events", json=conflicting)

    assert first.status_code == 201
    assert duplicate.status_code == 409
    assert duplicate.json()["detail"]["code"] == "duplicate_event"

    repository = app.state.repository
    assert repository.count_events() == 1
    evaluations = repository.list_evaluations(original["event_id"])
    assert len(evaluations) == 1
    assert evaluations[0].action == "block"
    stored_event = repository.get_event(original["event_id"])
    assert stored_event is not None
    assert stored_event.session_id == "version-a"
    assert stored_event.transcript == HARD_VIOLATION_TRANSCRIPT
    assert len(repository.compliance_snapshot()["policy_versions"]) == 1


def test_high_concurrency_burst_same_and_distinct_event_ids(tmp_path) -> None:
    app = build_app(tmp_path)
    shared = event_payload(transcript=HARD_VIOLATION_TRANSCRIPT)
    distinct = [
        event_payload(transcript=f"Burst turn number {index}.", turn_index=index)
        for index in range(4)
    ]

    with TestClient(app) as client:

        def submit(payload: dict[str, object]) -> int:
            return client.post("/events", json=payload).status_code

        with ThreadPoolExecutor(max_workers=6) as pool:
            shared_statuses = list(pool.map(submit, [shared] * 6))
            distinct_statuses = list(pool.map(submit, distinct))

        report = client.get("/reports/compliance").json()

    assert sorted(shared_statuses) == [201, 409, 409, 409, 409, 409]
    assert distinct_statuses == [201, 201, 201, 201]

    repository = app.state.repository
    assert repository.count_events() == 5
    assert len(repository.list_evaluations(shared["event_id"])) == 1
    assert len(repository.list_alerts(shared["event_id"])) == len(
        repository.list_violations(shared["event_id"])
    )
    for payload in distinct:
        assert len(repository.list_evaluations(payload["event_id"])) == 1
    assert report["totals"]["events"] == 5
    assert report["totals"]["evaluations"] == 5


def test_application_restart_preserves_history_idempotency_and_reporting(tmp_path) -> None:
    settings = build_settings(tmp_path)
    hard_payload = event_payload(transcript=HARD_VIOLATION_TRANSCRIPT)
    benign_payload = event_payload(transcript=BENIGN_TRANSCRIPT, turn_index=1)

    first_app = create_app(settings)
    with TestClient(first_app) as client:
        assert client.post("/events", json=hard_payload).status_code == 201
        assert client.post("/events", json=benign_payload).status_code == 201
        report_before = client.get("/reports/compliance").json()
        health_before = client.get("/health").json()

    # Re-instantiate the application against the persisted database state.
    second_app = create_app(settings)
    with TestClient(second_app) as client:
        report_after = client.get("/reports/compliance").json()
        health_after = client.get("/health").json()
        duplicate = client.post(
            "/events",
            json=event_payload(
                transcript=BENIGN_TRANSCRIPT,
                event_id=hard_payload["event_id"],
            ),
        )
        replayed_benign = client.post("/events", json=benign_payload)
        events_after = second_app.state.repository.count_events()

    assert health_after["status"] == "ok"
    assert health_after["database"] == "ok"
    assert health_after["semantic_ready"] is True
    assert health_after["semantic_evaluator"] == health_before["semantic_evaluator"]

    assert report_after["totals"] == report_before["totals"]
    assert report_after["violations"] == report_before["violations"]
    assert report_after["semantic"] == report_before["semantic"]
    assert report_after["evaluations"] == report_before["evaluations"]
    assert len(report_after["policy_versions"]) == 1

    assert duplicate.status_code == 409
    assert replayed_benign.status_code == 409
    assert events_after == 2

    repository = second_app.state.repository
    assert repository.get_event(hard_payload["event_id"]) is not None
    assert repository.get_event(benign_payload["event_id"]) is not None
    assert len(repository.list_evaluations(hard_payload["event_id"])) == 1
    assert len(repository.list_failures()) == report_after["totals"]["failures"]


def test_health_reports_semantic_evaluator_readiness(tmp_path) -> None:
    app = build_app(tmp_path)
    with TestClient(app) as client:
        default_health = client.get("/health")
        assert default_health.status_code == 200
        default_body = default_health.json()
        assert default_body["semantic_ready"] is True
        assert default_body["semantic_evaluator"] == "local-deterministic-v1"
        assert default_body["semantic_timeout_seconds"] > 0

        app.state.semantic_pipeline = SemanticPipeline(ExternalLLMAdapter())
        disabled_body = client.get("/health").json()
        assert disabled_body["semantic_ready"] is False
        assert disabled_body["status"] == "ok"
        assert disabled_body["database"] == "ok"

        app.state.semantic_pipeline = SemanticPipeline(object())  # type: ignore[arg-type]
        broken_body = client.get("/health").json()
        assert broken_body["semantic_ready"] is False
