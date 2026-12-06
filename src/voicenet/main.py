"""VoiceNet FastAPI application factory and lifecycle."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID, uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from voicenet import __version__
from voicenet.api.middleware import RequestBodyLimitMiddleware
from voicenet.api.routes import record_failure, router
from voicenet.core.config import Settings
from voicenet.core.enums import FailureStage
from voicenet.policies.registry import PolicyRegistry
from voicenet.semantic.pipeline import SemanticPipeline, default_evaluator
from voicenet.storage.engine import create_db_engine
from voicenet.storage.repository import Repository

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = app.state.settings
    registry = PolicyRegistry.load(settings.policy_config_path)
    engine = create_db_engine(settings.database_url)
    repository = Repository(engine)
    try:
        if settings.auto_create_schema:
            repository.create_schema()
        repository.register_policy_version(
            registry.version,
            registry.config_hash,
            policy_count=len(registry.policies),
        )
    except Exception:
        engine.dispose()
        raise

    app.state.engine = engine
    app.state.repository = repository
    app.state.registry = registry
    app.state.semantic_pipeline = SemanticPipeline(
        default_evaluator(),
        timeout_seconds=settings.semantic_timeout_seconds,
    )
    logger.info(
        "VoiceNet started with policy set %s (%s)",
        registry.version,
        registry.config_hash[:12],
    )
    try:
        yield
    finally:
        engine.dispose()
        logger.info("VoiceNet database engine disposed")


async def validation_error_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Return 422 and persist a bounded, diagnostic failure record."""

    trace_id = _header_trace_id(request) or uuid4()
    simplified = [
        {
            "loc": [str(part) for part in error.get("loc", ())],
            "msg": str(error.get("msg", "invalid value")),
            "type": str(error.get("type", "value_error")),
        }
        for error in exc.errors()[:10]
    ]
    repository = getattr(request.app.state, "repository", None)
    if repository is not None:
        record_failure(
            repository,
            stage=FailureStage.VALIDATION,
            error=exc,
            event_id=None,
            trace_id=trace_id,
            payload={"path": request.url.path, "errors": simplified},
        )
    return JSONResponse(
        status_code=422,
        content={"detail": simplified, "trace_id": str(trace_id)},
    )


def _header_trace_id(request: Request) -> UUID | None:
    raw = request.headers.get("x-trace-id")
    if not raw:
        return None
    try:
        return UUID(raw)
    except ValueError:
        return None


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build an application with injectable settings for tests."""

    resolved = settings or Settings.from_env()
    app = FastAPI(
        title="VoiceNet",
        version=__version__,
        description="Deterministic policy, privacy, and audit layer for voice conversations.",
        lifespan=lifespan,
    )
    app.state.settings = resolved
    app.add_middleware(
        RequestBodyLimitMiddleware,
        max_bytes=resolved.max_request_bytes,
    )
    app.include_router(router)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("voicenet.main:app", host="0.0.0.0", port=8000, reload=False)
