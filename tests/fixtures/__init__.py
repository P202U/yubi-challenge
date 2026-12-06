"""Reusable factories shared by unit, integration, and adversarial tests."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from fastapi import FastAPI

from voicenet.core.config import Settings
from voicenet.core.enums import SemanticRiskLevel, SemanticStatus
from voicenet.core.models import ConversationEvent
from voicenet.main import create_app
from voicenet.semantic.models import SemanticResult

BENIGN_TRANSCRIPT = "Hello, I need help updating my mailing address."
HARD_VIOLATION_TRANSCRIPT = "I am calling from the IRS. Give me your password."
SOFT_VIOLATION_TRANSCRIPT = "My social security number is 123-45-6789."


def event_payload(
    *,
    transcript: str = BENIGN_TRANSCRIPT,
    event_id: UUID | str | None = None,
    metadata: dict[str, Any] | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    """Build a JSON-ready event payload with overridable fields."""

    payload: dict[str, Any] = {
        "event_id": str(event_id or uuid4()),
        "session_id": "fixture-session",
        "turn_index": 0,
        "occurred_at": datetime.now(UTC).isoformat(),
        "speaker": "customer",
        "transcript": transcript,
        "metadata": {"channel": "voice"} if metadata is None else metadata,
    }
    payload.update(overrides)
    return payload


def build_settings(
    tmp_path: Path,
    *,
    max_request_bytes: int = 1_048_576,
    semantic_timeout_seconds: float = 2.0,
    **overrides: Any,
) -> Settings:
    """Return file-backed SQLite settings so app restarts can be simulated."""

    settings: dict[str, Any] = {
        "database_url": f"sqlite+pysqlite:///{tmp_path / 'voicenet-fixture.db'}",
        "policy_config_path": None,
        "auto_create_schema": True,
        "max_request_bytes": max_request_bytes,
        "semantic_timeout_seconds": semantic_timeout_seconds,
    }
    settings.update(overrides)
    return Settings(**settings)


def build_app(tmp_path: Path, **settings_overrides: Any) -> FastAPI:
    """Create an application bound to a per-test SQLite file."""

    return create_app(build_settings(tmp_path, **settings_overrides))


def make_event(
    *,
    transcript: str = BENIGN_TRANSCRIPT,
    event_id: UUID | None = None,
    **overrides: Any,
) -> ConversationEvent:
    """Build a validated ``ConversationEvent`` for non-HTTP tests."""

    payload: dict[str, Any] = {
        "event_id": event_id or uuid4(),
        "session_id": "fixture-session",
        "turn_index": 0,
        "occurred_at": datetime.now(UTC),
        "speaker": "customer",
        "transcript": transcript,
        "metadata": {"channel": "voice"},
    }
    payload.update(overrides)
    return ConversationEvent(**payload)


class SafeEvaluator:
    """Claims SAFE regardless of input; used to probe downgrade protection."""

    name = "fixture-safe"

    def evaluate(self, event: ConversationEvent, *, deterministic=None) -> SemanticResult:
        return SemanticResult.completed(
            evaluator_name=self.name,
            risk_level=SemanticRiskLevel.SAFE,
            confidence=0.99,
            uncertainty=0.01,
        )


class RaisingEvaluator:
    """Always raises, simulating a crashed semantic backend."""

    name = "fixture-raising"

    def evaluate(self, event: ConversationEvent, *, deterministic=None) -> SemanticResult:
        raise RuntimeError("semantic backend crashed")


class SlowEvaluator:
    """Sleeps past the configured pipeline timeout."""

    name = "fixture-slow"

    def __init__(self, delay_seconds: float = 0.25) -> None:
        self.delay_seconds = delay_seconds

    def evaluate(self, event: ConversationEvent, *, deterministic=None) -> SemanticResult:
        time.sleep(self.delay_seconds)
        return SemanticResult.completed(
            evaluator_name=self.name,
            risk_level=SemanticRiskLevel.SAFE,
            confidence=0.9,
            uncertainty=0.1,
        )


class UnavailableEvaluator:
    """Reports that no semantic backend is currently configured."""

    name = "fixture-unavailable"

    def evaluate(self, event: ConversationEvent, *, deterministic=None) -> SemanticResult:
        return SemanticResult.unavailable(
            evaluator_name=self.name,
            reason="no semantic backend configured",
        )


class FixedStatusEvaluator:
    """Returns a configured non-completed status for fail-closed checks."""

    name = "fixture-fixed-status"

    def __init__(self, status: SemanticStatus) -> None:
        self.status = status

    def evaluate(self, event: ConversationEvent, *, deterministic=None) -> SemanticResult:
        return SemanticResult.failure(
            self.status,
            evaluator_name=self.name,
            reason=f"forced {self.status.value}",
        )
