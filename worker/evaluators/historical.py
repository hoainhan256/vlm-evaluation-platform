"""Re-score a historical Run Bundle and return an evaluated copy."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .bundles import update_run_bundle_evaluations
from .core import EvaluationError
from .hallusionbench import HB_PROTOCOL, hallusion_bundle_metrics, score_hallusionbench_rows
from .mmhal import MMHAL_SCORE_PROTOCOL, audit_mmhal_bundle, mmhal_bundle_metrics
from .pope import POPE_PROTOCOL, pope_bundle_metrics, score_pope_rows


def evaluate_historical_bundle(bundle: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Re-evaluate POPE/HallusionBench responses; audit saved MMHal scores without re-judging."""
    dataset = bundle.get("dataset")
    if not isinstance(dataset, Mapping) or not isinstance(dataset.get("id"), str):
        raise EvaluationError("Run Bundle has no valid dataset.id")
    samples = bundle.get("samples")
    if not isinstance(samples, list):
        raise EvaluationError("Run Bundle samples must be a list")
    dataset_id = dataset["id"].strip().lower()

    if dataset_id == "pope":
        rows = [{
            "sample_id": sample.get("sample_id"),
            "question": sample.get("question"),
            "reference": sample.get("reference"),
            "prediction": sample.get("response"),
            "strategy": sample.get("metadata", {}).get("strategy", sample.get("metadata", {}).get("category")),
            "status": sample.get("status"),
            "error": sample.get("error"),
            "image_ref": sample.get("image_ref"),
        } for sample in samples]
        scored_samples, summary = score_pope_rows(rows)
        return update_run_bundle_evaluations(
            bundle, scored_samples, protocol=POPE_PROTOCOL,
            metrics=pope_bundle_metrics(summary), evaluated_samples=summary["overall"]["n"],
        ), summary

    if dataset_id == "hallusionbench":
        rows = [{
            "sample_id": sample.get("sample_id"),
            "question": sample.get("question"),
            "gt_answer": sample.get("reference"),
            "model_answer": sample.get("response"),
            "inference_status": sample.get("status"),
            "error": sample.get("error"),
            "image_ref": sample.get("image_ref"),
            **(sample.get("metadata") if isinstance(sample.get("metadata"), Mapping) else {}),
        } for sample in samples]
        scored_samples, summary = score_hallusionbench_rows(rows)
        return update_run_bundle_evaluations(
            bundle, scored_samples, protocol=HB_PROTOCOL,
            metrics=hallusion_bundle_metrics(summary),
            evaluated_samples=summary["summary_counts"]["scored_questions"],
        ), summary

    if dataset_id == "mmhal":
        audit = audit_mmhal_bundle(bundle, check_benchmark=False)
        if not audit.ok:
            raise EvaluationError(f"MMHal saved-score audit failed: {list(audit.issues)}")
        summary = {
            "count": audit.scored_count,
            "score_total": audit.score_total,
            "average_score": audit.average_score,
            "below_threshold_count": audit.below_threshold_count,
            "hallucination_rate": audit.below_threshold_count / audit.scored_count if audit.scored_count else 0.0,
        }
        preserved = [{"sample_id": sample["sample_id"], "evaluation": sample["evaluation"]} for sample in samples]
        return update_run_bundle_evaluations(
            bundle, preserved,
            protocol=(bundle.get("benchmark") or {}).get("protocol", MMHAL_SCORE_PROTOCOL),
            metrics=mmhal_bundle_metrics(summary), evaluated_samples=audit.scored_count,
        ), summary

    raise EvaluationError(f"No B06 evaluator registered for dataset.id={dataset_id!r}")
