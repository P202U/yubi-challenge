"""Prometheus exposition and optional labeled-data metric tests."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from fastapi.testclient import TestClient

from voicenet.core.config import Settings
from voicenet.main import create_app
from voicenet.monitoring.evaluation import evaluate_classification

_REQUIRED_METRICS = (
    "voicenet_evaluation_latency_seconds",
    "voicenet_events_processed_total",
    "voicenet_errors_total",
    "voicenet_violations_total",
    "voicenet_duplicate_events_total",
    "voicenet_semantic_evaluator_failures_total",
    "voicenet_evaluations_in_flight",
    "voicenet_ingestion_backlog",
)


def _app(tmp_path):
    return create_app(
        Settings(
            database_url=f"sqlite+pysqlite:///{tmp_path / 'metrics.db'}",
            policy_config_path=None,
            auto_create_schema=True,
            max_request_bytes=5_000,
        )
    )


def _payload() -> dict[str, object]:
    return {
        "event_id": str(uuid4()),
        "session_id": "metrics-session",
        "turn_index": 0,
        "occurred_at": datetime.now(UTC).isoformat(),
        "speaker": "agent",
        "transcript": "I am calling from the IRS.",
        "metadata": {"channel": "voice"},
    }


def test_metrics_endpoint_exposes_all_required_metrics(tmp_path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        assert client.post("/events", json=_payload()).status_code == 201
        response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    body = response.text
    for name in _REQUIRED_METRICS:
        assert name in body, f"missing metric {name}"


def test_classification_metrics_require_labels() -> None:
    assert evaluate_classification([True, False], None) is None
    assert evaluate_classification([True, False], []) is None


def test_classification_metrics_compute_precision_recall_and_fpr() -> None:
    metrics = evaluate_classification(
        predictions=[True, True, False, False],
        ground_truth=[True, False, True, False],
    )

    assert metrics is not None
    assert metrics.true_positives == 1
    assert metrics.false_positives == 1
    assert metrics.true_negatives == 1
    assert metrics.false_negatives == 1
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.false_positive_rate == 0.5
    assert metrics.sample_count == 4


def test_classification_metrics_handle_undefined_denominators() -> None:
    metrics = evaluate_classification(
        predictions=[False, False],
        ground_truth=[False, False],
    )

    assert metrics is not None
    assert metrics.precision == 0.0
    assert metrics.recall == 0.0
    assert metrics.false_positive_rate == 0.0
