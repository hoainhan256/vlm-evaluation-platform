"""Shared evaluation and score-verification utilities (B06)."""

from .core import (
    EvaluationError,
    EvaluationRecord,
    join_worker_outputs,
    evaluate_records,
)
from .mmhal import MMHalAudit, audit_mmhal_bundle, build_mmhal_score_bundle, score_mmhal_saved_rows
from .pope import build_pope_bundle, score_pope_records, score_pope_rows
from .hallusionbench import build_hallusionbench_bundle, parse_yes_no, score_hallusionbench_records, score_hallusionbench_rows
from .bundles import update_run_bundle_evaluations
from .historical import evaluate_historical_bundle

__all__ = [
    "EvaluationError",
    "EvaluationRecord",
    "join_worker_outputs",
    "evaluate_records",
    "MMHalAudit",
    "audit_mmhal_bundle",
    "build_mmhal_score_bundle",
    "score_mmhal_saved_rows",
    "build_pope_bundle",
    "score_pope_records",
    "score_pope_rows",
    "build_hallusionbench_bundle",
    "parse_yes_no",
    "score_hallusionbench_records",
    "score_hallusionbench_rows",
    "update_run_bundle_evaluations",
    "evaluate_historical_bundle",
]
