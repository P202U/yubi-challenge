"""Uvicorn entrypoint used by the benchmark to inject fault scenarios.

Not collected by pytest. The benchmark launches one server process group per
mode so semantic-timeout and database-failure behavior is measured through the
real HTTP stack without adding test hooks to production code.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Any

from voicenet.core.config import Settings
from voicenet.core.enums import SemanticRiskLevel
from voicenet.core.errors import PersistenceError
from voicenet.main import create_app
from voicenet.semantic.models import SemanticResult
from voicenet.semantic.pipeline import SemanticPipeline

MODE = os.environ.get("VOICENET_BENCH_MODE", "normal")


class _SlowTimeoutEvaluator:
    name = "benchmark-timeout"

    def evaluate(self, event: Any, *, deterministic: Any = None) -> SemanticResult:
        time.sleep(0.05)
        return SemanticResult.completed(
            evaluator_name=self.name,
            risk_level=SemanticRiskLevel.SAFE,
            confidence=0.9,
            uncertainty=0.1,
        )


app = create_app(Settings.from_env())
_original_lifespan = app.router.lifespan_context


@asynccontextmanager
async def _benchmark_lifespan(application):
    async with _original_lifespan(application):
        if MODE == "semantic_timeout":
            application.state.semantic_pipeline = SemanticPipeline(
                _SlowTimeoutEvaluator(),
                timeout_seconds=0.005,
            )
        elif MODE == "db_failure":
            repository = application.state.repository

            def failing_ingest(*_args: Any, **_kwargs: Any) -> Any:
                raise PersistenceError("simulated benchmark database outage")

            repository.ingest_event = failing_ingest  # type: ignore[method-assign]
            # Expected failures are the scenario; avoid thousands of tracebacks.
            logging.getLogger("voicenet.api.routes").setLevel(logging.CRITICAL)
        yield


app.router.lifespan_context = _benchmark_lifespan
