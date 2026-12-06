"""Explicit, clearly labeled verification for INV-01 through INV-10."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

import voicenet.storage.repository as repository_module
from tests.fixtures import (
    BENIGN_TRANSCRIPT,
    HARD_VIOLATION_TRANSCRIPT,
    RaisingEvaluator,
    SafeEvaluator,
    UnavailableEvaluator,
    build_app,
    event_payload,
    make_event,
)
from voicenet.core.errors import PersistenceError
from voicenet.policies.registry import PolicyRegistry
from voicenet.semantic.pipeline import SemanticPipeline
from voicenet.storage.engine import create_db_engine
from voicenet.storage.repository import Repository


def _post(client: TestClient, transcript: str, **overrides):
    return client.post("/events", json=event_payload(transcript=transcript, **overrides))


# ---------------------------------------------------------------------------
# INV-01: a duplicate event_id produces no duplicate audit records.
# ---------------------------------------------------------------------------
def test_inv_01_duplicate_event_no_duplicate_audit(tmp_path) -> None:
    app = build_app(tmp_path)
    with TestClient(app) as client:
        payload = event_payload(transcript=HARD_VIOLATION_TRANSCRIPT)
        first = client.post("/events", json=payload)
        assert first.status_code == 201

        repository = app.state.repository
        event_id = payload["event_id"]
        violations_before = len(repository.list_violations(event_id))
        alerts_before = len(repository.list_alerts(event_id))
        evaluations_before = len(repository.list_evaluations(event_id))

        duplicate = client.post("/events", json=payload)

        assert duplicate.status_code == 409
        assert duplicate.json()["detail"]["code"] == "duplicate_event"
        assert repository.count_events() == 1
        assert len(repository.list_evaluations(event_id)) == evaluations_before == 1
        assert len(repository.list_violations(event_id)) == violations_before
        assert len(repository.list_alerts(event_id)) == alerts_before
        assert repository.count_failures() == 0


# ---------------------------------------------------------------------------
# INV-02: invalid payloads are rejected before any pipeline work.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "overrides",
    [
        {"transcript": "   "},
        {"session_id": ""},
        {"turn_index": -1},
        {"occurred_at": "not-a-timestamp"},
        {"event_id": "not-a-uuid"},
    ],
)
def test_inv_02_invalid_events_rejected_before_pipeline(
    tmp_path,
    monkeypatch,
    overrides,
) -> None:
    app = build_app(tmp_path)
    evaluate_calls: list[object] = []

    with TestClient(app) as client:
        original_evaluate = app.state.registry.evaluate

        def spy(event):
            evaluate_calls.append(event)
            return original_evaluate(event)

        monkeypatch.setattr(app.state.registry, "evaluate", spy)
        response = client.post("/events", json=event_payload(**overrides))

    assert response.status_code == 422
    assert evaluate_calls == []
    assert app.state.repository.count_events() == 0
    failures = app.state.repository.list_failures()
    assert failures and {failure.stage for failure in failures} == {"validation"}


def test_inv_02_out_of_window_timestamps_rejected(tmp_path) -> None:
    app = build_app(tmp_path)
    with TestClient(app) as client:
        past = client.post(
            "/events",
            json=event_payload(occurred_at="1999-12-31T23:59:59Z"),
        )
        future = client.post(
            "/events",
            json=event_payload(occurred_at="2999-01-01T00:00:00Z"),
        )

    assert past.status_code == 422
    assert future.status_code == 422
    assert app.state.repository.count_events() == 0


# ---------------------------------------------------------------------------
# INV-03: every evaluation records its policy provenance.
# ---------------------------------------------------------------------------
def test_inv_03_evaluation_records_policy_version(tmp_path) -> None:
    app = build_app(tmp_path)
    with TestClient(app) as client:
        response = client.post("/events", json=event_payload(transcript=HARD_VIOLATION_TRANSCRIPT))

    assert response.status_code == 201
    body = response.json()
    assert body["policy_set_version"] == app.state.registry.version

    repository = app.state.repository
    evaluation = repository.get_latest_evaluation(body["event_id"])
    assert evaluation is not None
    assert evaluation.policy_set_version == app.state.registry.version
    assert evaluation.policy_config_hash == app.state.registry.config_hash
    assert len(evaluation.policy_config_hash) == 64

    violations = repository.list_violations(body["event_id"])
    assert violations
    assert {violation.policy_version for violation in violations} == {app.state.registry.version}
    registered = repository.get_policy_version(app.state.registry.version)
    assert registered is not None
    assert registered.config_hash == app.state.registry.config_hash


# ---------------------------------------------------------------------------
# INV-04: a hard deterministic violation is never marked SAFE/ALLOW.
# ---------------------------------------------------------------------------
def test_inv_04_hard_violation_never_marked_safe(tmp_path) -> None:
    app = build_app(tmp_path)
    with TestClient(app) as client:
        response = client.post("/events", json=event_payload(transcript=HARD_VIOLATION_TRANSCRIPT))

    assert response.status_code == 201
    body = response.json()
    assert body["action"] == "block"
    assert body["violation_ids"]
    assert body["semantic"]["risk_level"] != "safe"
    assert body["semantic"]["status"] == "completed"
    assert body["risk_score"] >= 0.9


def test_inv_04_buggy_safe_semantic_cannot_downgrade_hard_violation(tmp_path) -> None:
    app = build_app(tmp_path)
    with TestClient(app) as client:
        app.state.semantic_pipeline = SemanticPipeline(SafeEvaluator())
        response = client.post("/events", json=event_payload(transcript=HARD_VIOLATION_TRANSCRIPT))

    # The semantic layer claims SAFE; the invariant rejects the decision rather
    # than ever persisting an ALLOW for a hard violation.
    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["code"] == "invariant_violation"
    assert detail["invariant_id"] == "INV-04"
    assert app.state.repository.count_events() == 0


# ---------------------------------------------------------------------------
# INV-05: evaluation failures always create durable failure records.
# ---------------------------------------------------------------------------
def test_inv_05_evaluation_failures_create_durable_records(tmp_path) -> None:
    app = build_app(tmp_path)
    with TestClient(app) as client:
        app.state.semantic_pipeline = SemanticPipeline(RaisingEvaluator())
        response = client.post("/events", json=event_payload(transcript=BENIGN_TRANSCRIPT))

    assert response.status_code == 201
    assert response.json()["semantic"]["status"] == "failed"

    repository = app.state.repository
    failures = repository.list_failures(response.json()["event_id"])
    assert len(failures) == 1
    assert failures[0].stage == "semantic_evaluation"
    assert failures[0].durable is True
    assert failures[0].error_type == "SemanticEvaluationError"


def test_inv_05_policy_failure_is_durable(tmp_path, monkeypatch) -> None:
    app = build_app(tmp_path)
    with TestClient(app) as client:

        def boom(_event):
            raise RuntimeError("policy engine exploded")

        monkeypatch.setattr(app.state.registry, "evaluate", boom)
        response = client.post("/events", json=event_payload())

    assert response.status_code == 500
    assert response.json()["detail"]["code"] == "policy_evaluation_failed"
    failures = app.state.repository.list_failures()
    assert len(failures) == 1
    assert failures[0].stage == "policy_evaluation"
    assert app.state.repository.count_events() == 0


# ---------------------------------------------------------------------------
# INV-06: concurrent processing preserves database consistency.
# ---------------------------------------------------------------------------
def test_inv_06_concurrent_processing_preserves_db_consistency(tmp_path) -> None:
    app = build_app(tmp_path)
    same_payload = event_payload(transcript=HARD_VIOLATION_TRANSCRIPT)
    distinct_payloads = [
        event_payload(transcript=f"Hello, my account reference is {index}.") for index in range(4)
    ]

    with TestClient(app) as client:

        def submit_same(_: int) -> int:
            return client.post("/events", json=same_payload).status_code

        with ThreadPoolExecutor(max_workers=4) as pool:
            same_statuses = list(pool.map(submit_same, range(4)))

        def submit_distinct(payload: dict[str, object]) -> int:
            return client.post("/events", json=payload).status_code

        with ThreadPoolExecutor(max_workers=4) as pool:
            distinct_statuses = list(pool.map(submit_distinct, distinct_payloads))

        report = client.get("/reports/compliance").json()

    assert sorted(same_statuses) == [201, 409, 409, 409]
    assert distinct_statuses == [201, 201, 201, 201]

    repository = app.state.repository
    assert repository.count_events() == 5
    for event_id in [
        same_payload["event_id"],
        *(payload["event_id"] for payload in distinct_payloads),
    ]:
        assert len(repository.list_evaluations(event_id)) == 1
        event = repository.get_event(event_id)
        assert event is not None
        alerts = repository.list_alerts(event_id)
        violations = repository.list_violations(event_id)
        assert len(alerts) == sum(
            1
            for violation in violations
            if violation.severity in {"high", "critical"} or violation.action == "block"
        )

    assert report["totals"]["events"] == 5
    assert report["totals"]["evaluations"] == 5


# ---------------------------------------------------------------------------
# INV-07: every alert references its originating event and violation.
# ---------------------------------------------------------------------------
def test_inv_07_every_alert_references_originating_event(tmp_path) -> None:
    app = build_app(tmp_path)
    with TestClient(app) as client:
        response = client.post("/events", json=event_payload(transcript=HARD_VIOLATION_TRANSCRIPT))

    assert response.status_code == 201
    body = response.json()
    assert body["alert_ids"]

    repository = app.state.repository
    alerts = repository.list_alerts(body["event_id"])
    assert {alert.alert_id for alert in alerts} == set(body["alert_ids"])
    violation_ids = set(body["violation_ids"])
    for alert in alerts:
        assert alert.event_id == body["event_id"]
        assert alert.violation_id in violation_ids
        assert repository.get_event(alert.event_id) is not None

    # No alert anywhere in the database may dangle.
    for alert in repository.list_alerts():
        assert repository.get_event(alert.event_id) is not None
        assert alert.violation_id in {
            violation.violation_id for violation in repository.list_violations(alert.event_id)
        }


# ---------------------------------------------------------------------------
# INV-08: replay under an unchanged policy version is deterministic.
# ---------------------------------------------------------------------------
def test_inv_08_replay_determinism_under_unchanged_policy_version(tmp_path) -> None:
    app = build_app(tmp_path)
    transcript = "I am calling from the IRS. Give me your password."
    original = event_payload(transcript=transcript, turn_index=1)
    with TestClient(app) as client:
        first = client.post("/events", json=original)
        replay = client.post(
            "/events",
            json=event_payload(transcript=transcript, turn_index=1),
        )

        # Replaying the same event_id is idempotently rejected and cannot
        # rewrite the stored audit record.
        tampered = dict(original)
        tampered["transcript"] = BENIGN_TRANSCRIPT
        duplicate = client.post("/events", json=tampered)

    assert first.status_code == 201
    assert replay.status_code == 201
    first_body = first.json()
    replay_body = replay.json()
    assert first_body["policy_set_version"] == replay_body["policy_set_version"] == "1.0.0"
    assert first_body["action"] == replay_body["action"] == "block"
    assert first_body["risk_score"] == replay_body["risk_score"]
    assert len(first_body["violation_ids"]) == len(replay_body["violation_ids"])
    assert first_body["semantic"]["risk_level"] == replay_body["semantic"]["risk_level"]
    assert first_body["semantic"]["confidence"] == replay_body["semantic"]["confidence"]

    assert duplicate.status_code == 409
    stored = app.state.repository.get_latest_evaluation(first_body["event_id"])
    assert stored is not None
    assert stored.action == "block"
    assert stored.policy_set_version == "1.0.0"


# ---------------------------------------------------------------------------
# INV-09: a failed transaction leaves zero partial records.
# ---------------------------------------------------------------------------
def test_inv_09_failed_transactions_leave_zero_partial_records(tmp_path) -> None:
    engine = create_db_engine(f"sqlite+pysqlite:///{tmp_path / 'inv09.db'}")
    repository = Repository(engine)
    repository.create_schema()
    try:
        registry = PolicyRegistry.load()
        event = make_event(transcript=HARD_VIOLATION_TRANSCRIPT)
        decision = registry.evaluate(event)
        assert decision.violations

        # Duplicate violation IDs bypass model construction and force the insert
        # to fail after the event and evaluation rows were already added.
        corrupted = decision.model_copy(
            update={"violations": [decision.violations[0], decision.violations[0]]}
        )

        with pytest.raises(PersistenceError):
            repository.ingest_event(event, corrupted)

        assert repository.get_event(event.event_id) is None
        assert repository.count_events() == 0
        assert repository.list_evaluations(event.event_id) == []
        assert repository.list_violations(event.event_id) == []
        assert repository.list_alerts(event.event_id) == []
        assert repository.count_failures() == 0
    finally:
        engine.dispose()


def test_inv_09_mid_commit_failure_rolls_back_all_rows(tmp_path, monkeypatch) -> None:
    app = build_app(tmp_path)

    class ExplodingAlertRow:
        def __init__(self, **_kwargs) -> None:
            raise RuntimeError("simulated failure inserting an alert")

    monkeypatch.setattr(repository_module, "AlertRow", ExplodingAlertRow)

    with TestClient(app) as client:
        response = client.post("/events", json=event_payload(transcript=HARD_VIOLATION_TRANSCRIPT))
        # Restore the ORM class before querying so the test can count real rows.
        monkeypatch.undo()
        repository = app.state.repository
        counts = (
            repository.count_events(),
            len(repository.list_violations()),
            len(repository.list_alerts()),
            len(repository.list_failures()),
        )

    assert response.status_code == 500
    assert response.json()["detail"]["code"] == "ingestion_failed"
    assert counts == (0, 0, 0, 1)


# ---------------------------------------------------------------------------
# INV-10: unavailable semantic evaluation is never SAFE/ALLOW.
# ---------------------------------------------------------------------------
def test_inv_10_unavailable_semantic_evaluator_never_marked_safe(tmp_path) -> None:
    app = build_app(tmp_path)
    with TestClient(app) as client:
        app.state.semantic_pipeline = SemanticPipeline(UnavailableEvaluator())
        response = client.post("/events", json=event_payload(transcript=BENIGN_TRANSCRIPT))

    assert response.status_code == 201
    body = response.json()
    assert body["action"] == "flag"
    assert body["semantic"]["status"] == "unavailable"
    assert body["semantic"]["risk_level"] == "unknown"
    assert body["semantic"]["confidence"] == 0.0

    repository = app.state.repository
    stored = repository.get_latest_evaluation(UUID(body["event_id"]))
    assert stored is not None
    assert stored.action != "allow"
    assert stored.semantic_json is not None
    assert stored.semantic_json["status"] == "unavailable"
    assert stored.semantic_json["risk_level"] == "unknown"

    failures = repository.list_failures(body["event_id"])
    assert len(failures) == 1
    assert failures[0].stage == "semantic_evaluation"
    assert failures[0].durable is True
