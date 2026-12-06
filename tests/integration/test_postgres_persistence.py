"""PostgreSQL-backed persistence, concurrency, and restart integration tests.

These tests exercise the real PostgreSQL dialect and transaction behavior that
SQLite cannot reproduce. They connect to ``VOICENET_TEST_DATABASE_URL`` and skip
cleanly when that database is unreachable.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

import voicenet.storage.repository as repository_module
from tests.fixtures import HARD_VIOLATION_TRANSCRIPT, event_payload
from voicenet.core.config import Settings
from voicenet.main import create_app
from voicenet.storage.engine import create_db_engine
from voicenet.storage.repository import Repository

DEFAULT_TEST_DATABASE_URL = "postgresql+psycopg://voicenet:voicenet@localhost:5432/voicenet_test"
TEST_DATABASE_URL = os.environ.get(
    "VOICENET_TEST_DATABASE_URL",
    DEFAULT_TEST_DATABASE_URL,
)

_TRUNCATE = text(
    "TRUNCATE TABLE alerts, violations, evaluation_decisions, "
    "conversation_events, failure_records, policy_versions RESTART IDENTITY CASCADE"
)


class _ExplodingAlertRow:
    def __init__(self, **_kwargs) -> None:
        raise RuntimeError("simulated PostgreSQL failure while inserting an alert")


@pytest.fixture(scope="module")
def pg_url() -> str:
    engine = create_db_engine(TEST_DATABASE_URL)
    try:
        if not Repository(engine).healthcheck():
            pytest.skip(f"PostgreSQL is unavailable at {TEST_DATABASE_URL}")
        Repository(engine).create_schema()
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"PostgreSQL is unavailable at {TEST_DATABASE_URL}: {exc}")
    finally:
        engine.dispose()
    return TEST_DATABASE_URL


@pytest.fixture(autouse=True)
def clean_database(pg_url: str) -> None:
    engine = create_db_engine(pg_url)
    try:
        with engine.begin() as connection:
            connection.execute(_TRUNCATE)
        yield
        with engine.begin() as connection:
            connection.execute(_TRUNCATE)
    finally:
        engine.dispose()


@pytest.fixture
def app(pg_url: str, clean_database: None):
    settings = Settings(
        database_url=pg_url,
        policy_config_path=None,
        auto_create_schema=True,
        max_request_bytes=1_048_576,
        semantic_timeout_seconds=2.0,
    )
    return create_app(settings)


@pytest.fixture
def client(app):
    with TestClient(app) as test_client:
        yield test_client


def _count_rows(pg_url: str, table: str) -> int:
    engine = create_db_engine(pg_url)
    try:
        with engine.connect() as connection:
            return int(connection.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one())
    finally:
        engine.dispose()


def test_postgres_concurrent_duplicate_event_id(app) -> None:
    payload = event_payload(transcript=HARD_VIOLATION_TRANSCRIPT)

    with TestClient(app) as client:

        def submit(_: int) -> int:
            return client.post("/events", json=payload).status_code

        with ThreadPoolExecutor(max_workers=8) as pool:
            statuses = list(pool.map(submit, range(8)))

        repository = app.state.repository
        assert sorted(statuses) == [201, 409, 409, 409, 409, 409, 409, 409]
        assert repository.count_events() == 1
        assert len(repository.list_evaluations(payload["event_id"])) == 1
        assert len(repository.list_violations(payload["event_id"])) == len(
            repository.list_alerts(payload["event_id"])
        )
        assert _count_rows(app.state.settings.database_url, "conversation_events") == 1
        assert _count_rows(app.state.settings.database_url, "evaluation_decisions") == 1


def test_postgres_concurrent_distinct_ingestion(app) -> None:
    payloads = [
        event_payload(
            transcript=f"Concurrent PostgreSQL turn {index}.",
            turn_index=index,
        )
        for index in range(20)
    ]

    with TestClient(app) as client:

        def submit(payload: dict[str, object]) -> int:
            return client.post("/events", json=payload).status_code

        with ThreadPoolExecutor(max_workers=12) as pool:
            statuses = list(pool.map(submit, payloads))

        report = client.get("/reports/compliance").json()

    assert statuses == [201] * 20
    assert report["totals"]["events"] == 20
    assert report["totals"]["evaluations"] == 20
    for payload in payloads:
        assert app.state.repository.get_event(payload["event_id"]) is not None
        assert len(app.state.repository.list_evaluations(payload["event_id"])) == 1


def test_postgres_transaction_rollback_atomicity(app, monkeypatch) -> None:
    monkeypatch.setattr(repository_module, "AlertRow", _ExplodingAlertRow)
    payload = event_payload(transcript=HARD_VIOLATION_TRANSCRIPT)

    with TestClient(app) as client:
        response = client.post("/events", json=payload)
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

    assert _count_rows(app.state.settings.database_url, "conversation_events") == 0
    assert _count_rows(app.state.settings.database_url, "evaluation_decisions") == 0
    # Failure records are written in an independent transaction and survive.
    engine = create_db_engine(app.state.settings.database_url)
    try:
        with engine.connect() as connection:
            durable = connection.execute(
                text("SELECT COUNT(*) FROM failure_records WHERE event_id = :event_id"),
                {"event_id": payload["event_id"]},
            ).scalar_one()
    finally:
        engine.dispose()
    assert durable == 1


def test_postgres_durable_failure_record_on_database_error(app, monkeypatch) -> None:
    payload = event_payload()

    with TestClient(app) as client:
        repository = app.state.repository

        def outage(*_args, **_kwargs):
            raise OperationalError("INSERT", {}, Exception("connection reset"))

        monkeypatch.setattr(repository, "_ensure_policy_version", outage)
        response = client.post("/events", json=payload)

        assert response.status_code == 500
        assert response.json()["detail"]["code"] == "persistence_failed"
        assert repository.count_events() == 0

        failures = repository.list_failures()
        assert len(failures) == 1
        assert failures[0].stage == "persistence"
        assert failures[0].event_id == payload["event_id"]
        assert failures[0].durable is True
        assert failures[0].error_type == "PersistenceError"


def test_postgres_state_survives_application_restart() -> None:
    settings = Settings(
        database_url=TEST_DATABASE_URL,
        policy_config_path=None,
        auto_create_schema=True,
    )

    hard_payload = event_payload(transcript=HARD_VIOLATION_TRANSCRIPT)
    benign_payload = event_payload(transcript="Restart-safe benign turn.", turn_index=1)

    first_app = create_app(settings)
    with TestClient(first_app) as client:
        assert client.post("/events", json=hard_payload).status_code == 201
        assert client.post("/events", json=benign_payload).status_code == 201
        report_before = client.get("/reports/compliance").json()

    second_app = create_app(settings)
    with TestClient(second_app) as client:
        report_after = client.get("/reports/compliance").json()
        duplicate = client.post(
            "/events",
            json=event_payload(
                transcript="Different content for the same id.",
                event_id=hard_payload["event_id"],
            ),
        )
        health = client.get("/health")

    assert health.status_code == 200
    assert report_after["policy"]["version"] == report_before["policy"]["version"]
    assert report_after["totals"] == report_before["totals"]
    assert report_after["totals"]["events"] == 2
    assert report_after["totals"]["evaluations"] == 2
    assert report_after["violations"] == report_before["violations"]
    assert duplicate.status_code == 409

    repository = second_app.state.repository
    stored = repository.get_latest_evaluation(hard_payload["event_id"])
    assert stored is not None
    assert stored.action == "block"
    assert stored.policy_config_hash == second_app.state.registry.config_hash
    assert len(repository.list_evaluations(hard_payload["event_id"])) == 1
    assert repository.get_event(benign_payload["event_id"]) is not None
