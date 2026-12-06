"""Event ingestion, health, metrics, and compliance reporting routes."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from time import perf_counter
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from voicenet.api.schemas import EventIngestResponse, HealthResponse
from voicenet.core.constants import MAX_ERROR_MESSAGE_CHARS
from voicenet.core.enums import (
    DecisionAction,
    FailureStage,
    SemanticStatus,
)
from voicenet.core.errors import (
    DuplicateEventError,
    PersistenceError,
    PolicyVersionConflictError,
    SemanticEvaluationError,
)
from voicenet.core.models import ConversationEvent, EvaluationDecision, FailureRecord
from voicenet.invariants.engine import InvariantEngine, InvariantViolationError
from voicenet.monitoring.metrics import (
    DUPLICATE_EVENTS,
    ERRORS,
    EVALUATION_LATENCY,
    EVALUATIONS_IN_FLIGHT,
    EVENTS_PROCESSED,
    INGESTION_BACKLOG,
    SEMANTIC_EVALUATOR_FAILURES,
    VIOLATIONS,
)
from voicenet.policies.registry import PolicyRegistry
from voicenet.semantic.models import SemanticResult
from voicenet.semantic.pipeline import SemanticPipeline, combine_with_deterministic
from voicenet.storage.repository import Repository

logger = logging.getLogger(__name__)

router = APIRouter()

INVARIANT_IDS = tuple(f"INV-{index:02d}" for index in range(1, 11))


@router.post(
    "/events",
    response_model=EventIngestResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        400: {"description": "Invalid trace header"},
        409: {"description": "Duplicate event_id"},
        413: {"description": "Request body too large"},
        422: {"description": "Schema validation failed"},
        500: {"description": "Policy evaluation, invariant, or persistence failure"},
    },
)
def ingest_event(
    event: ConversationEvent,
    request: Request,
    response: Response,
) -> EventIngestResponse:
    repository: Repository = request.app.state.repository
    registry: PolicyRegistry = request.app.state.registry
    semantic_pipeline: SemanticPipeline = request.app.state.semantic_pipeline
    invariants = InvariantEngine(repository)

    trace_header = request.headers.get("x-trace-id")
    if trace_header:
        try:
            event = event.model_copy(update={"trace_id": UUID(trace_header)})
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"code": "invalid_trace_id", "message": "X-Trace-ID must be a UUID"},
            ) from exc

    response.headers["X-Trace-ID"] = str(event.trace_id)

    # Reject replays before evaluating them. This keeps duplicate submissions
    # idempotent (409) regardless of any conflicting content or policy
    # provenance, instead of surfacing them as invariant failures.
    try:
        existing_event = repository.get_event(event.event_id)
    except Exception:
        # An unavailable database is handled by the ingestion path below, which
        # records the failure durably instead of masking it here.
        logger.exception("duplicate pre-check failed for event %s", event.event_id)
        existing_event = None
    if existing_event is not None:
        DUPLICATE_EVENTS.inc()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "duplicate_event",
                "message": "event_id has already been ingested",
                "event_id": str(event.event_id),
                "trace_id": str(event.trace_id),
            },
        )

    started = perf_counter()
    EVALUATIONS_IN_FLIGHT.inc()
    INGESTION_BACKLOG.inc()
    try:
        try:
            deterministic = registry.evaluate(event)
        except Exception as exc:
            logger.exception("policy evaluation failed for event %s", event.event_id)
            ERRORS.labels(stage=FailureStage.POLICY_EVALUATION.value).inc()
            record_failure(
                repository,
                stage=FailureStage.POLICY_EVALUATION,
                error=exc,
                event_id=event.event_id,
                trace_id=event.trace_id,
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"code": "policy_evaluation_failed", "trace_id": str(event.trace_id)},
            ) from exc

        semantic = _safe_semantic_evaluation(
            semantic_pipeline,
            event,
            deterministic,
        )
        if semantic.status is not SemanticStatus.COMPLETED:
            SEMANTIC_EVALUATOR_FAILURES.labels(status=semantic.status.value).inc()
            record_failure(
                repository,
                stage=FailureStage.SEMANTIC_EVALUATION,
                error=SemanticEvaluationError(
                    semantic.status.value,
                    semantic.error or "semantic evaluation did not complete",
                ),
                event_id=event.event_id,
                trace_id=event.trace_id,
                payload={
                    "semantic_status": semantic.status.value,
                    "evaluator": semantic.evaluator_name,
                },
            )

        decision = combine_with_deterministic(deterministic, semantic)

        try:
            invariants.verify_pre_commit(event, decision)
        except InvariantViolationError as exc:
            ERRORS.labels(stage=FailureStage.INVARIANT_VERIFICATION.value).inc()
            record_failure(
                repository,
                stage=FailureStage.INVARIANT_VERIFICATION,
                error=exc,
                event_id=event.event_id,
                trace_id=event.trace_id,
                payload={"invariant_id": exc.invariant_id},
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={
                    "code": "invariant_violation",
                    "invariant_id": exc.invariant_id,
                    "trace_id": str(event.trace_id),
                },
            ) from exc

        try:
            result = repository.ingest_event(event, decision)
        except DuplicateEventError as exc:
            DUPLICATE_EVENTS.inc()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "code": "duplicate_event",
                    "message": "event_id has already been ingested",
                    "event_id": str(event.event_id),
                    "trace_id": str(event.trace_id),
                },
            ) from exc
        except PolicyVersionConflictError as exc:
            logger.exception("policy version conflict for event %s", event.event_id)
            ERRORS.labels(stage=FailureStage.PERSISTENCE.value).inc()
            record_failure(
                repository,
                stage=FailureStage.PERSISTENCE,
                error=exc,
                event_id=event.event_id,
                trace_id=event.trace_id,
            )
            _verify_rollback(invariants, event.event_id)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"code": "policy_version_conflict", "trace_id": str(event.trace_id)},
            ) from exc
        except (PersistenceError, ValueError) as exc:
            logger.exception("persistence failed for event %s", event.event_id)
            ERRORS.labels(stage=FailureStage.PERSISTENCE.value).inc()
            record_failure(
                repository,
                stage=FailureStage.PERSISTENCE,
                error=exc,
                event_id=event.event_id,
                trace_id=event.trace_id,
            )
            _verify_rollback(invariants, event.event_id)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"code": "persistence_failed", "trace_id": str(event.trace_id)},
            ) from exc
        except Exception as exc:
            logger.exception("unexpected ingestion failure for event %s", event.event_id)
            ERRORS.labels(stage=FailureStage.INGESTION.value).inc()
            record_failure(
                repository,
                stage=FailureStage.INGESTION,
                error=exc,
                event_id=event.event_id,
                trace_id=event.trace_id,
            )
            _verify_rollback(invariants, event.event_id)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"code": "ingestion_failed", "trace_id": str(event.trace_id)},
            ) from exc

        try:
            invariants.verify_post_commit(event.event_id)
        except InvariantViolationError as exc:
            ERRORS.labels(stage=FailureStage.INVARIANT_VERIFICATION.value).inc()
            record_failure(
                repository,
                stage=FailureStage.INVARIANT_VERIFICATION,
                error=exc,
                event_id=event.event_id,
                trace_id=event.trace_id,
                payload={"invariant_id": exc.invariant_id, "phase": "post_commit"},
            )
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={
                    "code": "invariant_violation",
                    "invariant_id": exc.invariant_id,
                    "trace_id": str(event.trace_id),
                },
            ) from exc

        EVENTS_PROCESSED.labels(action=decision.action.value).inc()
        for violation in decision.violations:
            VIOLATIONS.labels(
                category=violation.category.value,
                severity=violation.severity.value,
            ).inc()

        return EventIngestResponse(
            event_id=result.event_id,
            trace_id=event.trace_id,
            evaluation_id=result.evaluation_id,
            action=DecisionAction(result.action),
            risk_score=result.risk_score,
            policy_set_version=result.policy_set_version,
            violation_ids=list(result.violation_ids),
            alert_ids=list(result.alert_ids),
            semantic=decision.semantic,
        )
    finally:
        EVALUATIONS_IN_FLIGHT.dec()
        INGESTION_BACKLOG.dec()
        EVALUATION_LATENCY.observe(perf_counter() - started)


@router.get(
    "/health",
    response_model=HealthResponse,
    responses={503: {"description": "Database unavailable"}},
)
def health(request: Request) -> HealthResponse | JSONResponse:
    repository: Repository = request.app.state.repository
    registry: PolicyRegistry = request.app.state.registry
    semantic_pipeline: SemanticPipeline = request.app.state.semantic_pipeline
    semantic_health = semantic_pipeline.health()
    database_ok = repository.healthcheck()
    payload = {
        "status": "ok" if database_ok else "unavailable",
        "database": "ok" if database_ok else "unavailable",
        "policy_set_version": registry.version,
        "policy_config_hash": registry.config_hash,
        "semantic_evaluator": str(semantic_health["evaluator"]),
        "semantic_ready": bool(semantic_health["ready"]),
        "semantic_timeout_seconds": float(semantic_health["timeout_seconds"]),
    }
    if not database_ok:
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=payload)
    return HealthResponse(**payload)


@router.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Prometheus exposition format for the process registry."""

    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/reports/compliance")
def compliance_report(request: Request) -> dict[str, object]:
    """Machine-readable compliance summary derived from durable records."""

    repository: Repository = request.app.state.repository
    registry: PolicyRegistry = request.app.state.registry
    snapshot = repository.compliance_snapshot()
    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "service": "VoiceNet",
        "compliance": {
            "status": "ok",
            "fail_closed": True,
            "invariants": list(INVARIANT_IDS),
        },
        "policy": {
            "version": registry.version,
            "config_hash": registry.config_hash,
        },
        **snapshot,
    }


@router.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"service": "VoiceNet", "version": "0.1.0"}


def _safe_semantic_evaluation(
    pipeline: SemanticPipeline,
    event: ConversationEvent,
    deterministic: EvaluationDecision,
) -> SemanticResult:
    """Never let a pipeline defect escape as an implicit ALLOW."""

    try:
        return pipeline.evaluate(event, deterministic)
    except Exception as exc:
        logger.exception("semantic pipeline failed for event %s", event.event_id)
        return SemanticResult.failed(
            evaluator_name=pipeline.evaluator_name,
            reason=f"{type(exc).__name__}: {exc}",
        )


def _verify_rollback(invariants: InvariantEngine, event_id: UUID) -> None:
    """Best-effort INV-09 check after a failed transaction; never re-raises."""

    try:
        invariants.check_no_partial_state(event_id)
    except InvariantViolationError:
        logger.exception("rollback invariant INV-09 violated for event %s", event_id)
        ERRORS.labels(stage="rollback").inc()
    except Exception:
        # A database that is still unavailable cannot answer the check; the
        # original failure (and its durable record) is authoritative.
        logger.exception("could not verify rollback state for event %s", event_id)
        ERRORS.labels(stage="rollback").inc()


def record_failure(
    repository: Repository,
    *,
    stage: FailureStage,
    error: BaseException,
    event_id: UUID | None,
    trace_id: UUID | None,
    payload: dict[str, object] | None = None,
) -> FailureRecord | None:
    """Best-effort durable failure write; never masks the original error."""

    message = (str(error) or type(error).__name__)[:MAX_ERROR_MESSAGE_CHARS]
    try:
        failure = FailureRecord(
            trace_id=trace_id or uuid4(),
            event_id=event_id,
            stage=stage,
            error_type=type(error).__name__,
            error_message=message,
            payload=payload or {},
        )
        repository.record_failure(failure)
    except Exception:  # pragma: no cover - last-resort logging path
        logger.exception("failed to persist durable failure record")
        return None
    return failure
