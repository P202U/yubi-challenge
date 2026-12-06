"""Pluggable, fail-closed semantic evaluation."""

from voicenet.semantic.evaluator import LocalSemanticEvaluator, SemanticEvaluator
from voicenet.semantic.llm import ExternalLLMAdapter
from voicenet.semantic.models import ContextualRisk, HeuristicSignal, SemanticResult
from voicenet.semantic.pipeline import (
    DEFAULT_SEMANTIC_TIMEOUT_SECONDS,
    SemanticPipeline,
    combine_with_deterministic,
    default_evaluator,
    evaluate_with_timeout,
)

__all__ = [
    "DEFAULT_SEMANTIC_TIMEOUT_SECONDS",
    "ContextualRisk",
    "ExternalLLMAdapter",
    "HeuristicSignal",
    "LocalSemanticEvaluator",
    "SemanticEvaluator",
    "SemanticPipeline",
    "SemanticResult",
    "combine_with_deterministic",
    "default_evaluator",
    "evaluate_with_timeout",
]
