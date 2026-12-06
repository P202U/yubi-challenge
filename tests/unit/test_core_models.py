"""Schema and normalization rejection tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from pydantic import ValidationError

from voicenet.core.constants import (
    MAX_ERROR_MESSAGE_CHARS,
    MAX_METADATA_KEYS,
    MAX_TRANSCRIPT_CHARS,
)
from voicenet.core.enums import DecisionAction, FailureStage, PolicyCategory, Severity
from voicenet.core.models import (
    EvaluationDecision,
    EvidenceSpan,
    FailureRecord,
    Violation,
)


def test_valid_event_normalizes_transcript_and_timestamp(event_factory) -> None:
    event = event_factory(
        session_id="  session-001  ",
        transcript="  \uff28\uff45\uff4c\uff4c\uff4f\n\t   world  ",
        occurred_at=datetime(2025, 5, 1, 12, 30),
    )

    assert event.session_id == "session-001"
    assert event.transcript == "Hello world"
    assert event.occurred_at == datetime(2025, 5, 1, 12, 30, tzinfo=UTC)
    assert event.transcript_sha256 == __import__("hashlib").sha256(b"Hello world").hexdigest()


def test_trace_ids_are_generated_and_unique(event_factory) -> None:
    first = event_factory()
    second = event_factory()
    assert first.trace_id != second.trace_id


def test_event_rejects_unknown_fields(event_factory) -> None:
    with pytest.raises(ValidationError):
        event_factory(unexpected="field")


def test_event_rejects_whitespace_only_transcript(event_factory) -> None:
    with pytest.raises(ValidationError):
        event_factory(transcript=" \n\t ")


def test_event_rejects_oversized_transcript(event_factory) -> None:
    with pytest.raises(ValidationError):
        event_factory(transcript="a" * (MAX_TRANSCRIPT_CHARS + 1))


def test_event_rejects_bad_identifiers_and_enums(event_factory) -> None:
    with pytest.raises(ValidationError):
        event_factory(event_id="not-a-uuid")
    with pytest.raises(ValidationError):
        event_factory(session_id="bad session!")
    with pytest.raises(ValidationError):
        event_factory(turn_index=-1)
    with pytest.raises(ValidationError):
        event_factory(speaker="robot")


def test_event_rejects_implausible_timestamps(event_factory) -> None:
    with pytest.raises(ValidationError):
        event_factory(occurred_at=datetime.now(UTC) + timedelta(days=8))
    with pytest.raises(ValidationError):
        event_factory(occurred_at=datetime(1999, 12, 31, tzinfo=UTC))


def test_event_rejects_unbounded_or_unserializable_metadata(event_factory) -> None:
    with pytest.raises(ValidationError):
        event_factory(metadata={f"key-{i}": i for i in range(MAX_METADATA_KEYS + 1)})
    with pytest.raises(ValidationError):
        event_factory(metadata={"bad": {1, 2, 3}})
    with pytest.raises(ValidationError):
        event_factory(metadata={"x" * 65: "value"})


def test_evidence_span_must_match_its_bounds() -> None:
    with pytest.raises(ValidationError):
        EvidenceSpan(rule_id="rule", start=2, end=1, text="a")
    with pytest.raises(ValidationError):
        EvidenceSpan(rule_id="rule", start=0, end=3, text="ab")


def test_violation_rejects_allow_action() -> None:
    with pytest.raises(ValidationError):
        Violation(
            event_id=uuid4(),
            trace_id=uuid4(),
            policy_id="PRIV-001",
            policy_version="1.0.0",
            category=PolicyCategory.PRIVACY_DATA_DISCLOSURE,
            severity=Severity.HIGH,
            action=DecisionAction.ALLOW,
            risk_contribution=0.5,
            explanation="not allowed",
        )


def test_decision_rejects_cross_reference_mismatch(event_factory, registry) -> None:
    event = event_factory(transcript="Your social security number is 123-45-6789.")
    decision = registry.evaluate(event)
    dumped = decision.model_dump()
    dumped["event_id"] = uuid4()

    with pytest.raises(ValidationError):
        EvaluationDecision.model_validate(dumped)


def test_decision_rejects_duplicate_or_inconsistent_policy_ids(event_factory, registry) -> None:
    event = event_factory()
    decision = registry.evaluate(event)
    dumped = decision.model_dump()
    dumped["matched_policy_ids"] = ["PRIV-001", "PRIV-001"]
    dumped["violations"] = []
    with pytest.raises(ValidationError):
        EvaluationDecision.model_validate(dumped)

    dumped = decision.model_dump()
    dumped["matched_policy_ids"] = ["PRIV-001"]
    with pytest.raises(ValidationError):
        EvaluationDecision.model_validate(dumped)


def test_decision_rejects_out_of_range_risk(event_factory, registry) -> None:
    decision = registry.evaluate(event_factory())
    dumped = decision.model_dump()
    dumped["risk_score"] = 1.1
    with pytest.raises(ValidationError):
        EvaluationDecision.model_validate(dumped)


def test_failure_record_normalizes_and_bounds_fields() -> None:
    record = FailureRecord(
        stage=FailureStage.PERSISTENCE,
        error_type="  DatabaseError  ",
        error_message="  boom\n\t happened  ",
        payload={"attempt": 1},
    )
    assert record.error_type == "DatabaseError"
    assert record.error_message == "boom happened"
    assert record.durable is True

    with pytest.raises(ValidationError):
        FailureRecord(
            stage=FailureStage.PERSISTENCE,
            error_type="DatabaseError",
            error_message="x" * (MAX_ERROR_MESSAGE_CHARS + 1),
        )
    with pytest.raises(ValidationError):
        FailureRecord(
            stage=FailureStage.PERSISTENCE,
            error_type="DatabaseError",
            error_message="boom",
            payload={"bad": object()},
        )


def test_event_metadata_accepts_nested_json(event_factory) -> None:
    event = event_factory(metadata={"nested": {"list": [1, 2, 3], "ok": True}})
    assert event.metadata["nested"]["list"] == [1, 2, 3]
