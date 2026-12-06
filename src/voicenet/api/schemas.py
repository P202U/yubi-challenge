"""Response schemas for the HTTP API."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel

from voicenet.core.enums import DecisionAction
from voicenet.core.models import SemanticSummary


class EventIngestResponse(BaseModel):
    """Result of a committed event ingestion."""

    event_id: UUID
    trace_id: UUID
    evaluation_id: UUID
    action: DecisionAction
    risk_score: float
    policy_set_version: str
    violation_ids: list[UUID]
    alert_ids: list[UUID]
    semantic: SemanticSummary | None = None


class HealthResponse(BaseModel):
    """Liveness and dependency status."""

    status: str
    database: str
    policy_set_version: str
    policy_config_hash: str
    semantic_evaluator: str
    semantic_ready: bool
    semantic_timeout_seconds: float
