"""Optional classification metrics computed only from supplied ground truth.

Nothing in the serving path calls this helper. It exists for offline evaluation
when an operator explicitly provides labeled data; without labels the helper
returns ``None`` rather than guessing at quality.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    """Precision, recall, and false-positive rate for binary decisions."""

    precision: float
    recall: float
    false_positive_rate: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    sample_count: int


def evaluate_classification(
    predictions: Sequence[bool],
    ground_truth: Sequence[bool] | None,
) -> ClassificationMetrics | None:
    """Compute metrics only when labeled ground truth is explicitly supplied.

    ``predictions`` and ``ground_truth`` are binary labels where ``True`` means
    a violation was flagged. Returns ``None`` when ``ground_truth`` is ``None``
    or empty (no labeled data supplied).
    """

    if ground_truth is None or len(ground_truth) == 0:
        return None
    if len(predictions) != len(ground_truth):
        raise ValueError("predictions and ground_truth must have equal length")

    true_positives = false_positives = true_negatives = false_negatives = 0
    for predicted, actual in zip(predictions, ground_truth, strict=True):
        if predicted and actual:
            true_positives += 1
        elif predicted and not actual:
            false_positives += 1
        elif not predicted and actual:
            false_negatives += 1
        else:
            true_negatives += 1

    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0.0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0.0
    )
    false_positive_rate = (
        false_positives / (false_positives + true_negatives)
        if false_positives + true_negatives
        else 0.0
    )
    return ClassificationMetrics(
        precision=round(precision, 6),
        recall=round(recall, 6),
        false_positive_rate=round(false_positive_rate, 6),
        true_positives=true_positives,
        false_positives=false_positives,
        true_negatives=true_negatives,
        false_negatives=false_negatives,
        sample_count=len(ground_truth),
    )
