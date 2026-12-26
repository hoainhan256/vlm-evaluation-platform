"""Standard-library ranking, calibration, and threshold metrics for HallusionBench."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any


def _validate_inputs(
    labels: Sequence[int],
    scores: Sequence[float],
    *,
    probabilities: bool = False,
) -> tuple[list[int], list[float]]:
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length")
    clean_labels: list[int] = []
    clean_scores: list[float] = []
    for index, (label, score) in enumerate(zip(labels, scores)):
        if isinstance(label, bool) or not isinstance(label, int) or label not in {0, 1}:
            raise ValueError(f"label at index {index} must be binary 0 or 1")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ValueError(f"score at index {index} must be a finite number")
        numeric = float(score)
        if not math.isfinite(numeric):
            raise ValueError(f"score at index {index} must be a finite number")
        if probabilities and not 0.0 <= numeric <= 1.0:
            raise ValueError(f"probability at index {index} must be within [0, 1]")
        clean_labels.append(label)
        clean_scores.append(numeric)
    return clean_labels, clean_scores


def _class_state(labels: Sequence[int]) -> str:
    if not labels:
        return "empty"
    positives = sum(labels)
    if positives == 0 or positives == len(labels):
        return "single_class"
    return "defined"


def compute_roc_curve(labels: Sequence[int], scores: Sequence[float]) -> list[dict[str, float | None]]:
    """Return ROC points using score >= threshold, processing tied scores together."""
    clean_labels, clean_scores = _validate_inputs(labels, scores)
    points: list[dict[str, float | None]] = [{"threshold": None, "fpr": 0.0, "tpr": 0.0}]
    if not clean_labels:
        return points
    positives = sum(clean_labels)
    negatives = len(clean_labels) - positives
    for threshold in sorted(set(clean_scores), reverse=True):
        tp = fp = 0
        for label, score in zip(clean_labels, clean_scores):
            if score >= threshold:
                if label == 1:
                    tp += 1
                else:
                    fp += 1
        points.append(
            {
                "threshold": threshold,
                "fpr": fp / negatives if negatives else 0.0,
                "tpr": tp / positives if positives else 0.0,
            }
        )
    return points


def compute_roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Compute trapezoidal ROC AUC; return None for empty or one-class inputs."""
    clean_labels, clean_scores = _validate_inputs(labels, scores)
    if _class_state(clean_labels) != "defined":
        return None
    points = compute_roc_curve(clean_labels, clean_scores)
    area = 0.0
    for left, right in zip(points, points[1:]):
        area += (right["fpr"] - left["fpr"]) * (right["tpr"] + left["tpr"]) / 2.0
    return area


def compute_auprc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Compute step-wise average precision, grouping tied scores."""
    clean_labels, clean_scores = _validate_inputs(labels, scores)
    if _class_state(clean_labels) != "defined":
        return None
    positives = sum(clean_labels)
    tp = fp = 0
    previous_recall = 0.0
    average_precision = 0.0
    for threshold in sorted(set(clean_scores), reverse=True):
        for label, score in zip(clean_labels, clean_scores):
            if score == threshold:
                if label == 1:
                    tp += 1
                else:
                    fp += 1
        recall = tp / positives
        precision = tp / (tp + fp)
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall
    return average_precision


def compute_brier_score(labels: Sequence[int], probabilities: Sequence[float]) -> float | None:
    """Mean squared error between binary labels and calibrated probabilities."""
    clean_labels, clean_probs = _validate_inputs(labels, probabilities, probabilities=True)
    if not clean_labels:
        return None
    return sum((prob - label) ** 2 for label, prob in zip(clean_labels, clean_probs)) / len(clean_labels)


def compute_ece(
    labels: Sequence[int],
    probabilities: Sequence[float],
    *,
    bins: int = 10,
) -> float | None:
    """Expected Calibration Error with equal-width bins; probability 1.0 joins the last bin."""
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise ValueError("bins must be a positive integer")
    clean_labels, clean_probs = _validate_inputs(labels, probabilities, probabilities=True)
    if not clean_labels:
        return None
    totals = [0] * bins
    confidence_sums = [0.0] * bins
    correct_sums = [0] * bins
    for label, probability in zip(clean_labels, clean_probs):
        index = min(int(probability * bins), bins - 1)
        totals[index] += 1
        confidence_sums[index] += probability
        correct_sums[index] += label
    total = len(clean_labels)
    return sum(
        (count / total)
        * abs((confidence_sums[index] / count) - (correct_sums[index] / count))
        for index, count in enumerate(totals)
        if count
    )


def find_youden_threshold(labels: Sequence[int], scores: Sequence[float]) -> dict[str, Any]:
    """Choose the highest score threshold maximizing TPR-FPR on a labeled development set."""
    clean_labels, clean_scores = _validate_inputs(labels, scores)
    state = _class_state(clean_labels)
    if state != "defined":
        return {"threshold": None, "tpr": None, "fpr": None, "youden_j": None, "reason": state}
    best: dict[str, Any] | None = None
    for point in compute_roc_curve(clean_labels, clean_scores)[1:]:
        youden_j = point["tpr"] - point["fpr"]
        if best is None or youden_j > best["youden_j"]:
            best = {**point, "youden_j": youden_j, "reason": None}
    assert best is not None
    return best


def find_recall_threshold(
    labels: Sequence[int],
    scores: Sequence[float],
    *,
    minimum_recall: float = 0.90,
) -> dict[str, Any]:
    """Choose the highest threshold that still reaches the requested positive recall."""
    if not 0.0 <= minimum_recall <= 1.0:
        raise ValueError("minimum_recall must be within [0, 1]")
    clean_labels, clean_scores = _validate_inputs(labels, scores)
    state = _class_state(clean_labels)
    if state != "defined":
        return {"threshold": None, "recall": None, "reason": state}
    best: dict[str, Any] | None = None
    for point in compute_roc_curve(clean_labels, clean_scores)[1:]:
        if point["tpr"] + 1e-12 < minimum_recall:
            continue
        if best is None or point["threshold"] > best["threshold"]:
            best = {
                "threshold": point["threshold"],
                "recall": point["tpr"],
                "reason": None,
            }
    if best is None:
        return {"threshold": None, "recall": None, "reason": "minimum_recall_unreachable"}
    return best


def evaluate_binary_scores(labels: Sequence[int], probabilities: Sequence[float]) -> dict[str, Any]:
    """Return ranking and calibration metrics with explicit undefined-metric reasons."""
    clean_labels, clean_probs = _validate_inputs(labels, probabilities, probabilities=True)
    state = _class_state(clean_labels)
    ranking_reason = None if state == "defined" else state
    return {
        "counts": {"total": len(clean_labels), "positive": sum(clean_labels)},
        "auroc": compute_roc_auc(clean_labels, clean_probs),
        "auroc_reason": ranking_reason,
        "auprc": compute_auprc(clean_labels, clean_probs),
        "auprc_reason": ranking_reason,
        "brier": compute_brier_score(clean_labels, clean_probs),
        "brier_reason": "empty" if not clean_labels else None,
        "ece": compute_ece(clean_labels, clean_probs),
        "ece_reason": "empty" if not clean_labels else None,
    }
