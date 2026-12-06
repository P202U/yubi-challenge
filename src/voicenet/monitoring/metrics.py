"""Prometheus metrics for ingestion, evaluation, and semantic health.

Metric objects are created once at import time so repeated ``create_app`` calls
share a single default registry, which is what ``GET /metrics`` serves.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

EVALUATION_LATENCY = Histogram(
    "voicenet_evaluation_latency_seconds",
    "Time spent evaluating and committing one conversation event.",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

EVENTS_PROCESSED = Counter(
    "voicenet_events_processed_total",
    "Conversation events fully processed by the ingestion pipeline.",
    labelnames=("action",),
)

ERRORS = Counter(
    "voicenet_errors_total",
    "Pipeline errors by stage.",
    labelnames=("stage",),
)

VIOLATIONS = Counter(
    "voicenet_violations_total",
    "Deterministic policy violations by category and severity.",
    labelnames=("category", "severity"),
)

DUPLICATE_EVENTS = Counter(
    "voicenet_duplicate_events_total",
    "Ingestion attempts rejected because the event_id already existed.",
)

SEMANTIC_EVALUATOR_FAILURES = Counter(
    "voicenet_semantic_evaluator_failures_total",
    "Semantic evaluator outcomes that were not COMPLETED.",
    labelnames=("status",),
)

EVALUATIONS_IN_FLIGHT = Gauge(
    "voicenet_evaluations_in_flight",
    "Evaluation requests currently being processed.",
)

INGESTION_BACKLOG = Gauge(
    "voicenet_ingestion_backlog",
    "Requests accepted but not yet committed.",
)
