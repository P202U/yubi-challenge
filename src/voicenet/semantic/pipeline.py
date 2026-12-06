"""Fail-closed semantic evaluation pipeline and decision combination.

Guarantees enforced here:

* A raised, malformed, timed-out, or unavailable evaluator becomes an explicit
  ``FAILED``/``TIMEOUT``/``UNAVAILABLE`` result, never a ``SAFE`` verdict.
* Semantic output can only escalate a deterministic decision. It can never
  downgrade ``BLOCK`` to ``FLAG``/``ALLOW`` or ``FLAG`` to ``ALLOW``.
* A non-completed semantic status always forces at least ``FLAG`` so an outage
  cannot silently allow traffic.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError

from voicenet.core.enums import DecisionAction, SemanticRiskLevel, SemanticStatus
from voicenet.core.models import ConversationEvent, EvaluationDecision
from voicenet.semantic.evaluator import LocalSemanticEvaluator, SemanticEvaluator
from voicenet.semantic.models import SemanticResult

DEFAULT_SEMANTIC_TIMEOUT_SECONDS = 2.0

_RISK_SCORE: dict[SemanticRiskLevel, float] = {
    SemanticRiskLevel.SAFE: 0.0,
    SemanticRiskLevel.LOW: 0.2,
    SemanticRiskLevel.MEDIUM: 0.5,
    SemanticRiskLevel.HIGH: 0.75,
    SemanticRiskLevel.CRITICAL: 0.9,
    SemanticRiskLevel.UNKNOWN: 0.5,
}

_NON_COMPLETED_STATUSES = frozenset(
    {
        SemanticStatus.UNAVAILABLE,
        SemanticStatus.TIMEOUT,
        SemanticStatus.FAILED,
    }
)


def default_evaluator() -> SemanticEvaluator:
    """Return the offline baseline evaluator used when none is injected."""

    return LocalSemanticEvaluator()


def evaluate_with_timeout(
    evaluator: SemanticEvaluator,
    event: ConversationEvent,
    *,
    deterministic: EvaluationDecision | None = None,
    timeout_seconds: float = DEFAULT_SEMANTIC_TIMEOUT_SECONDS,
) -> SemanticResult:
    """Run an evaluator under a wall-clock timeout and fail closed.

    The evaluator contract says it returns a :class:`SemanticResult`, but a
    plugin can still raise, return the wrong type, or hang. Each case maps to an
    explicit failure status.
    """

    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")

    evaluator_name = getattr(evaluator, "name", type(evaluator).__name__)
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voicenet-semantic")
    future = executor.submit(evaluator.evaluate, event, deterministic=deterministic)
    try:
        result = future.result(timeout=timeout_seconds)
    except FutureTimeoutError:
        future.cancel()
        return SemanticResult.timeout(
            evaluator_name=evaluator_name,
            reason=f"evaluation exceeded {timeout_seconds}s",
        )
    except Exception as exc:
        return SemanticResult.failed(
            evaluator_name=evaluator_name,
            reason=f"{type(exc).__name__}: {exc}",
        )
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    if not isinstance(result, SemanticResult):
        return SemanticResult.failed(
            evaluator_name=evaluator_name,
            reason=f"evaluator returned {type(result).__name__}, expected SemanticResult",
        )
    return result


def _semantic_floor_action(semantic: SemanticResult) -> DecisionAction:
    if semantic.status in _NON_COMPLETED_STATUSES:
        return DecisionAction.FLAG
    if semantic.risk_level in {
        SemanticRiskLevel.MEDIUM,
        SemanticRiskLevel.HIGH,
        SemanticRiskLevel.CRITICAL,
        SemanticRiskLevel.UNKNOWN,
    }:
        return DecisionAction.FLAG
    return DecisionAction.ALLOW


def combine_with_deterministic(
    deterministic: EvaluationDecision,
    semantic: SemanticResult,
) -> EvaluationDecision:
    """Return a decision that can only be stricter than the deterministic one.

    The deterministic violations, policy IDs, and provenance are preserved
    exactly; only the action, risk floor, rationale, and semantic summary can
    change.
    """

    floor = _semantic_floor_action(semantic)
    if deterministic.action is DecisionAction.BLOCK:
        action = DecisionAction.BLOCK
    elif deterministic.action is DecisionAction.FLAG:
        action = DecisionAction.FLAG
    else:
        action = floor
        # A deterministic hard violation must never be reported as ALLOW, even
        # if a buggy semantic evaluator claims SAFE.
        if deterministic.violations and action is DecisionAction.ALLOW:
            action = DecisionAction.FLAG

    semantic_score = _RISK_SCORE[semantic.risk_level]
    if action is DecisionAction.ALLOW:
        risk_score = 0.0
    elif deterministic.violations:
        risk_score = max(deterministic.risk_score, semantic_score)
    else:
        risk_score = max(semantic_score, 0.5 if not semantic.is_completed else 0.0)

    rationale = deterministic.rationale
    if semantic.is_completed:
        rationale = (
            f"{rationale} Semantic layer ({semantic.evaluator_name}) reported "
            f"{semantic.risk_level.value} risk with confidence {semantic.confidence:.2f}."
        )
    else:
        rationale = (
            f"{rationale} Semantic layer unavailable ({semantic.status.value}); "
            "decision failed closed."
        )

    return deterministic.model_copy(
        update={
            "action": action,
            "risk_score": min(1.0, round(risk_score, 4)),
            "rationale": rationale[:2_000],
            "semantic": semantic.to_summary(),
        }
    )


class SemanticPipeline:
    """Evaluate an event semantically and combine it fail-closed."""

    def __init__(
        self,
        evaluator: SemanticEvaluator | None = None,
        *,
        timeout_seconds: float = DEFAULT_SEMANTIC_TIMEOUT_SECONDS,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._evaluator = evaluator or default_evaluator()
        self._timeout_seconds = timeout_seconds

    @property
    def evaluator_name(self) -> str:
        return getattr(self._evaluator, "name", type(self._evaluator).__name__)

    def health(self) -> dict[str, object]:
        """Report evaluator identity and readiness for ``GET /health``."""

        evaluator = self._evaluator
        ready = callable(getattr(evaluator, "evaluate", None))
        configured = getattr(evaluator, "configured", None)
        if configured is not None:
            ready = ready and bool(configured)
        return {
            "evaluator": self.evaluator_name,
            "ready": ready,
            "timeout_seconds": self._timeout_seconds,
        }

    def evaluate(
        self,
        event: ConversationEvent,
        deterministic: EvaluationDecision,
    ) -> SemanticResult:
        return evaluate_with_timeout(
            self._evaluator,
            event,
            deterministic=deterministic,
            timeout_seconds=self._timeout_seconds,
        )

    def evaluate_and_combine(
        self,
        event: ConversationEvent,
        deterministic: EvaluationDecision,
    ) -> tuple[EvaluationDecision, SemanticResult]:
        semantic = self.evaluate(event, deterministic)
        return combine_with_deterministic(deterministic, semantic), semantic
