"""Prometheus metrics and optional offline evaluation helpers."""

from voicenet.monitoring.evaluation import ClassificationMetrics, evaluate_classification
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

__all__ = [
    "DUPLICATE_EVENTS",
    "ERRORS",
    "EVALUATIONS_IN_FLIGHT",
    "EVALUATION_LATENCY",
    "EVENTS_PROCESSED",
    "INGESTION_BACKLOG",
    "SEMANTIC_EVALUATOR_FAILURES",
    "VIOLATIONS",
    "ClassificationMetrics",
    "evaluate_classification",
]
