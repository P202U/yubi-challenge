"""HTTP contract tests for ingestion, health, and failure handling."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from voicenet.core.config import Settings
from voicenet.core.errors import PersistenceError
from voicenet.main import create_app


@pytest.fixture
def app(tmp_path):
    settings = Settings(
        database_url=f"sqlite+pysqlite:///{tmp_path / 'voicenet-test.db'}",
        policy_config_path=None,
        auto_create_schema=True,
        max_request_bytes=5_000,
    )
    return create_app(settings)


@pytest.fixture
def client(app):
    with TestClient(app) as test_client:
        yield test_client


def _payload(**overrides) -> dict[str, object]:
    payload: dict[str, object] = {
        "event_id": str(uuid4()),
        "session_id": "api-session-1",
        "turn_index": 0,
        "occurred_at": datetime.now(UTC).isoformat(),
        "speaker": "agent",
        "transcript": "I am calling from the IRS.",
        "metadata": {"channel": "voice"},
    }
    payload.update(overrides)
    return payload


def test_events_ingestion_returns_201_and_persists(client: TestClient, app) -> None:
    response = client.post("/events", json=_payload())

    assert response.status_code == 201
    body = response.json()
    assert body["action"] == "block"
    assert body["risk_score"] > 0
    assert body["violation_ids"]
    assert body["alert_ids"]
    assert response.headers["x-trace-id"] == body["trace_id"]
    assert app.state.repository.get_event(body["event_id"]) is not None


def test_duplicate_event_returns_409(client: TestClient) -> None:
    payload = _payload()
    assert client.post("/events", json=payload).status_code == 201

    duplicate = client.post("/events", json=payload)

    assert duplicate.status_code == 409
    assert duplicate.json()["detail"]["code"] == "duplicate_event"


def test_schema_rejection_returns_422_and_records_failure(
    client: TestClient,
    app,
) -> None:
    response = client.post("/events", json=_payload(transcript="   "))

    assert response.status_code == 422
    assert response.json()["trace_id"]
    assert app.state.repository.count_failures() == 1
    failure = app.state.repository.list_failures()[0]
    assert failure.stage == "validation"


def test_oversized_body_returns_413(client: TestClient) -> None:
    payload = _payload(transcript="x" * 6_000)
    response = client.post(
        "/events",
        content=json.dumps(payload),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 413
    assert response.json()["code"] == "request_too_large"


def test_trace_header_is_validated_and_propagated(client: TestClient) -> None:
    invalid = client.post("/events", json=_payload(), headers={"X-Trace-ID": "not-a-uuid"})
    assert invalid.status_code == 400
    assert invalid.json()["detail"]["code"] == "invalid_trace_id"

    trace_id = str(uuid4())
    valid = client.post("/events", json=_payload(), headers={"X-Trace-ID": trace_id})
    assert valid.status_code == 201
    assert valid.json()["trace_id"] == trace_id


def test_health_returns_200_when_database_is_available(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["policy_set_version"] == "1.0.0"
    assert body["semantic_ready"] is True
    assert body["semantic_evaluator"] == "local-deterministic-v1"
    assert body["semantic_timeout_seconds"] > 0


def test_health_returns_503_when_database_is_unavailable(
    client: TestClient,
    app,
    monkeypatch,
) -> None:
    monkeypatch.setattr(app.state.repository, "healthcheck", lambda: False)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["status"] == "unavailable"
    assert response.json()["database"] == "unavailable"


def test_policy_failure_returns_500_and_records_failure(
    client: TestClient,
    app,
    monkeypatch,
) -> None:
    def boom(_event):
        raise RuntimeError("evaluator exploded")

    monkeypatch.setattr(app.state.registry, "evaluate", boom)

    response = client.post("/events", json=_payload())

    assert response.status_code == 500
    assert response.json()["detail"]["code"] == "policy_evaluation_failed"
    failures = app.state.repository.list_failures()
    assert len(failures) == 1
    assert failures[0].stage == "policy_evaluation"


def test_persistence_failure_returns_500_and_records_failure(
    client: TestClient,
    app,
    monkeypatch,
) -> None:
    def boom(_event, _decision):
        raise PersistenceError("database write failed")

    monkeypatch.setattr(app.state.repository, "ingest_event", boom)

    response = client.post("/events", json=_payload())

    assert response.status_code == 500
    assert response.json()["detail"]["code"] == "persistence_failed"
    failures = app.state.repository.list_failures()
    assert len(failures) == 1
    assert failures[0].stage == "persistence"
    assert failures[0].error_type == "PersistenceError"
