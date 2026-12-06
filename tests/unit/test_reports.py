"""Compliance report JSON structure tests."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from fastapi.testclient import TestClient

from voicenet.core.config import Settings
from voicenet.main import create_app


def _payload(transcript: str) -> dict[str, object]:
    return {
        "event_id": str(uuid4()),
        "session_id": "report-session",
        "turn_index": 0,
        "occurred_at": datetime.now(UTC).isoformat(),
        "speaker": "agent",
        "transcript": transcript,
        "metadata": {"channel": "voice"},
    }


def test_compliance_report_has_required_structure(tmp_path) -> None:
    app = create_app(
        Settings(
            database_url=f"sqlite+pysqlite:///{tmp_path / 'reports.db'}",
            policy_config_path=None,
            auto_create_schema=True,
            max_request_bytes=10_000,
        )
    )
    blocked = _payload("I am calling from the IRS. Give me your password.")
    clean = _payload("Hello, I need help updating my mailing address.")

    with TestClient(app) as client:
        assert client.post("/events", json=blocked).status_code == 201
        assert client.post("/events", json=clean).status_code == 201
        response = client.get("/reports/compliance")

    assert response.status_code == 200
    body = response.json()
    assert body["schema_version"] == "1.0"
    assert body["service"] == "VoiceNet"
    assert body["compliance"]["fail_closed"] is True
    assert body["compliance"]["invariants"] == [f"INV-{index:02d}" for index in range(1, 11)]
    assert body["policy"]["version"] == "1.0.0"
    assert len(body["policy"]["config_hash"]) == 64

    assert body["totals"]["events"] == 2
    assert body["totals"]["evaluations"] == 2
    assert body["totals"]["violations"] >= 1

    assert body["violations"]["total"] == body["totals"]["violations"]
    assert body["violations"]["by_category"]["identity_misrepresentation"] >= 1
    assert body["violations"]["by_severity"]["critical"] >= 1

    assert body["semantic"]["evaluated"] == 2
    assert body["semantic"]["not_evaluated"] == 0
    assert body["semantic"]["status_breakdown"]["completed"] == 2
    assert body["semantic"]["risk_level_breakdown"]

    assert body["evaluations"]["total"] == 2
    assert body["evaluations"]["by_action"]["block"] == 1
    assert body["evaluations"]["by_action"]["allow"] == 1
    assert body["evaluations"]["average_risk_score"] > 0

    assert body["failures"]["total"] == 0
    assert body["policy_versions"] == [
        {"version": "1.0.0", "config_hash": body["policy"]["config_hash"]}
    ]


def test_duplicate_submission_does_not_inflate_report_counts(tmp_path) -> None:
    app = create_app(
        Settings(
            database_url=f"sqlite+pysqlite:///{tmp_path / 'reports-dup.db'}",
            policy_config_path=None,
            auto_create_schema=True,
            max_request_bytes=10_000,
        )
    )
    payload = _payload("Hello, I need help with my balance.")

    with TestClient(app) as client:
        assert client.post("/events", json=payload).status_code == 201
        assert client.post("/events", json=payload).status_code == 409
        body = client.get("/reports/compliance").json()

    assert body["totals"]["events"] == 1
    assert body["totals"]["evaluations"] == 1
    assert body["semantic"]["evaluated"] == 1
