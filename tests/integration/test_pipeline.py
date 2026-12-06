"""End-to-end pipeline tests: semantic fail-closed behavior and invariants."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from uuid import uuid4

from fastapi.testclient import TestClient

import voicenet.api.routes as routes
from voicenet.core.config import Settings
from voicenet.main import create_app
from voicenet.semantic.pipeline import SemanticPipeline


class _RaisingEvaluator:
    name = "integration-raising"

    def evaluate(self, event, *, deterministic=None):
        raise RuntimeError("semantic backend crashed")


class _SlowEvaluator:
    name = "integration-slow"

    def evaluate(self, event, *, deterministic=None):
        time.sleep(0.2)
        raise AssertionError("slow evaluator should have timed out")


class _UnavailableEvaluator:
    name = "integration-unavailable"

    def evaluate(self, event, *, deterministic=None):
        from voicenet.semantic.models import SemanticResult

        return SemanticResult.unavailable(
            evaluator_name=self.name,
            reason="backend disabled",
        )


def _app(tmp_path):
    return create_app(
        Settings(
            database_url=f"sqlite+pysqlite:///{tmp_path / 'integration.db'}",
            policy_config_path=None,
            auto_create_schema=True,
            max_request_bytes=10_000,
            semantic_timeout_seconds=0.05,
        )
    )


def _payload(transcript: str = "Hello, I need help with my address.") -> dict[str, object]:
    return {
        "event_id": str(uuid4()),
        "session_id": "integration-session",
        "turn_index": 0,
        "occurred_at": datetime.now(UTC).isoformat(),
        "speaker": "customer",
        "transcript": transcript,
        "metadata": {"channel": "voice"},
    }


def test_semantic_failure_fails_closed_and_is_recorded(tmp_path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        app.state.semantic_pipeline = SemanticPipeline(_RaisingEvaluator())
        response = client.post("/events", json=_payload())
        report = client.get("/reports/compliance").json()

    assert response.status_code == 201
    body = response.json()
    assert body["action"] == "flag"
    assert body["semantic"]["status"] == "failed"
    assert body["semantic"]["risk_level"] == "unknown"
    assert body["risk_score"] >= 0.5

    failures = app.state.repository.list_failures()
    assert any(failure.stage == "semantic_evaluation" for failure in failures)
    assert report["semantic"]["status_breakdown"]["failed"] == 1
    assert report["evaluations"]["by_action"]["flag"] == 1


def test_semantic_timeout_fails_closed(tmp_path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        app.state.semantic_pipeline = SemanticPipeline(
            _SlowEvaluator(),
            timeout_seconds=0.01,
        )
        response = client.post("/events", json=_payload())

    assert response.status_code == 201
    body = response.json()
    assert body["action"] == "flag"
    assert body["semantic"]["status"] == "timeout"
    assert body["semantic"]["risk_level"] == "unknown"
    assert body["semantic"]["confidence"] == 0.0


def test_runtime_invariant_violation_returns_500(tmp_path, monkeypatch) -> None:
    app = _app(tmp_path)

    def unsafe_combine(deterministic, semantic):
        # Simulates a defective combination step that allows an unavailable
        # semantic evaluation. INV-10 must catch this before commit.
        return deterministic.model_copy(update={"semantic": semantic.to_summary()})

    monkeypatch.setattr(routes, "combine_with_deterministic", unsafe_combine)

    with TestClient(app) as client:
        app.state.semantic_pipeline = SemanticPipeline(_UnavailableEvaluator())
        response = client.post("/events", json=_payload())

    assert response.status_code == 500
    detail = response.json()["detail"]
    assert detail["code"] == "invariant_violation"
    assert detail["invariant_id"] == "INV-10"

    failures = app.state.repository.list_failures()
    stages = {failure.stage for failure in failures}
    assert "invariant_verification" in stages
    assert app.state.repository.count_events() == 0


def test_concurrent_submissions_commit_consistent_state(tmp_path) -> None:
    app = _app(tmp_path)
    payloads = [_payload(f"Hello, I need help with account {index}.") for index in range(4)]

    with TestClient(app) as client:

        def submit(payload: dict[str, object]) -> int:
            return client.post("/events", json=payload).status_code

        with ThreadPoolExecutor(max_workers=4) as pool:
            statuses = list(pool.map(submit, payloads))

        report = client.get("/reports/compliance").json()

    assert statuses == [201, 201, 201, 201]
    assert report["totals"]["events"] == 4
    assert report["totals"]["evaluations"] == 4
    assert report["semantic"]["status_breakdown"]["completed"] == 4
    for payload in payloads:
        assert app.state.repository.get_event(payload["event_id"]) is not None
