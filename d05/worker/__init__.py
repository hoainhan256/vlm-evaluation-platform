"""D05 - Detector evaluation and experimentation package."""

from .evaluator import EvaluationConfig, evaluate_detector
from .experiments import compare_experiments
from .loader import load_ground_truth, load_predictions
from .schema import (
    D05_SCHEMA_VERSION,
    GT_LABELS,
    VERDICT_TO_LABEL,
    aggregate_findings,
)

__all__ = [
    "D05_SCHEMA_VERSION",
    "GT_LABELS",
    "VERDICT_TO_LABEL",
    "EvaluationConfig",
    "aggregate_findings",
    "compare_experiments",
    "evaluate_detector",
    "load_ground_truth",
    "load_predictions",
]
