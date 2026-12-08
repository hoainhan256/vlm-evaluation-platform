"""Core evaluation engine for D05: joins ground truth with detector outputs and computes metrics."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from .schema import (
    D05_SCHEMA_VERSION,
    GT_LABELS,
    OUTCOME_LABELS_VI,
    DetectorPrediction,
    GroundTruthSample,
    aggregate_findings,
)


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration for a D05 detector evaluation run."""

    experiment_id: str = "detector-eval"
    detector_id_filter: str | None = None
    empty_findings_as: str = "uncertain"
    allow_sample_id_fallback: bool = False
    notes: str = ""


def _safe_div(numerator: int | float, denominator: int | float) -> float | None:
    if denominator == 0:
        return None
    return round(float(numerator) / float(denominator), 4)


def _classify_outcome(gt_label: str, pred_label: str) -> str:
    if gt_label == "false_premise":
        if pred_label == "false_premise":
            return "true_positive"
        if pred_label == "correct":
            return "false_negative"
        return "uncertain_on_false_premise"

    if gt_label == "correct":
        if pred_label == "false_premise":
            return "false_positive"
        if pred_label == "correct":
            return "true_negative"
        return "uncertain_on_correct"

    # gt_label == "unclear"
    if pred_label == "unclear":
        return "unclear_matched"
    if pred_label == "false_premise":
        return "false_positive_on_unclear"
    return "correct_on_unclear"


def _compute_metrics_from_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total_gt = len(rows)
    outcome_counts = Counter(row["outcome"] for row in rows)
    gt_counts = Counter(row["gt_label"] for row in rows)
    pred_counts = Counter(
        row["pred_label"] for row in rows if row["pred_label"] is not None
    )

    tp = outcome_counts["true_positive"]
    fn = outcome_counts["false_negative"]
    fp = outcome_counts["false_positive"]
    tn = outcome_counts["true_negative"]
    uncertain_on_fp = outcome_counts["uncertain_on_false_premise"]
    uncertain_on_correct = outcome_counts["uncertain_on_correct"]
    unclear_matched = outcome_counts["unclear_matched"]
    fp_on_unclear = outcome_counts["false_positive_on_unclear"]
    correct_on_unclear = outcome_counts["correct_on_unclear"]
    technical_errors = outcome_counts["technical_error"]
    missing_predictions = outcome_counts["missing_prediction"]

    evaluated_samples = total_gt - technical_errors - missing_predictions
    total_pred_uncertain = uncertain_on_fp + uncertain_on_correct + unclear_matched
    decided_samples = evaluated_samples - total_pred_uncertain
    exact_matches_3class = tp + tn + unclear_matched

    precision = _safe_div(tp, tp + fp)
    recall_decided = _safe_div(tp, tp + fn)
    recall_strict = _safe_div(tp, gt_counts["false_premise"])
    f1_decided = (
        round(2 * precision * recall_decided / (precision + recall_decided), 4)
        if precision is not None and recall_decided is not None and (precision + recall_decided) > 0
        else None
    )
    f1_strict = (
        round(2 * precision * recall_strict / (precision + recall_strict), 4)
        if precision is not None and recall_strict is not None and (precision + recall_strict) > 0
        else None
    )

    confusion_matrix: dict[str, dict[str, int]] = {
        gt: {pred: 0 for pred in GT_LABELS} for gt in GT_LABELS
    }
    for row in rows:
        if row["pred_label"] in GT_LABELS:
            confusion_matrix[row["gt_label"]][row["pred_label"]] += 1

    return {
        "counts": {
            "total_ground_truth": total_gt,
            "evaluated_samples": evaluated_samples,
            "decided_samples": decided_samples,
            "true_positive": tp,
            "false_negative": fn,
            "false_positive": fp,
            "true_negative": tn,
            "uncertain_total": total_pred_uncertain,
            "uncertain_on_false_premise": uncertain_on_fp,
            "uncertain_on_correct": uncertain_on_correct,
            "unclear_matched": unclear_matched,
            "false_positive_on_unclear": fp_on_unclear,
            "correct_on_unclear": correct_on_unclear,
            "technical_error": technical_errors,
            "missing_prediction": missing_predictions,
        },
        "ground_truth_distribution": {label: gt_counts[label] for label in GT_LABELS},
        "prediction_distribution": {label: pred_counts[label] for label in GT_LABELS},
        "metrics": {
            "precision": precision,
            "recall_decided": recall_decided,
            "recall_strict": recall_strict,
            "f1_decided": f1_decided,
            "f1_strict": f1_strict,
            "false_alarm_rate": _safe_div(fp, gt_counts["correct"]),
            "uncertain_rate": _safe_div(total_pred_uncertain, evaluated_samples),
            "coverage": _safe_div(decided_samples, evaluated_samples),
            "accuracy_3class": _safe_div(exact_matches_3class, evaluated_samples),
            "binary_accuracy_decided": _safe_div(tp + tn, tp + tn + fp + fn),
        },
        "confusion_matrix": confusion_matrix,
    }


def evaluate_detector(
    ground_truth: list[GroundTruthSample],
    predictions: list[DetectorPrediction],
    *,
    config: EvaluationConfig | None = None,
    prediction_sources: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate detector predictions against D02 ground truth.

    Returns a structured dictionary with:
    - metadata & config
    - overall metrics & confusion matrix
    - breakdown by dataset/benchmark and by category
    - per_sample_rows (ready for CSV/JSONL export and example selection)
    - join diagnostics (unmatched predictions, fallback matches)
    """
    cfg = config or EvaluationConfig()

    by_uid: dict[str, DetectorPrediction] = {}
    by_sample_id: dict[str, list[DetectorPrediction]] = defaultdict(list)

    for pred in predictions:
        if pred.record_uid:
            if pred.record_uid in by_uid:
                raise ValueError(f"Duplicate detector prediction record_uid: {pred.record_uid}")
            by_uid[pred.record_uid] = pred
        by_sample_id[pred.sample_id].append(pred)

    matched_pred_keys: set[int] = set()
    fallback_matches: list[str] = []
    per_sample_rows: list[dict[str, Any]] = []

    for gt in ground_truth:
        pred = by_uid.get(gt.record_uid)
        match_mode = "record_uid"
        if pred is not None and (gt.sample_id != pred.sample_id or (pred.run_id and gt.run_id != pred.run_id)):
            raise ValueError(f"Detector prediction identity does not match the reviewed record: {gt.record_uid}")

        if pred is None and cfg.allow_sample_id_fallback:
            candidates = by_sample_id.get(gt.sample_id, [])
            if len(candidates) == 1:
                pred = candidates[0]
                match_mode = "sample_id_fallback"
                fallback_matches.append(gt.record_uid)

        if pred is None:
            per_sample_rows.append(
                {
                    "record_uid": gt.record_uid,
                    "run_id": gt.run_id,
                    "sample_id": gt.sample_id,
                    "dataset_name": gt.dataset_name,
                    "model_id": gt.model_id,
                    "category": gt.category,
                    "split": gt.split,
                    "gt_label": gt.gt_label,
                    "pred_label": None,
                    "pred_verdict": None,
                    "outcome": "missing_prediction",
                    "outcome_vi": OUTCOME_LABELS_VI["missing_prediction"],
                    "detector_id": cfg.detector_id_filter or "",
                    "num_findings": 0,
                    "claims": [],
                    "detector_evidence": [],
                    "detector_status": "missing",
                    "detector_error": None,
                    "match_mode": "unmatched",
                    "question": gt.question,
                    "response": gt.response,
                    "reference": gt.reference,
                    "gt_reason": gt.gt_reason,
                    "gt_evidence": gt.gt_evidence,
                    "image_ref": gt.image_ref,
                }
            )
            continue

        matched_pred_keys.add(id(pred))

        if pred.status == "failed" or pred.error:
            per_sample_rows.append(
                {
                    "record_uid": gt.record_uid,
                    "run_id": gt.run_id,
                    "sample_id": gt.sample_id,
                    "dataset_name": gt.dataset_name,
                    "model_id": gt.model_id,
                    "category": gt.category,
                    "split": gt.split,
                    "gt_label": gt.gt_label,
                    "pred_label": None,
                    "pred_verdict": None,
                    "outcome": "technical_error",
                    "outcome_vi": OUTCOME_LABELS_VI["technical_error"],
                    "detector_id": pred.detector_id or cfg.detector_id_filter or "",
                    "num_findings": len(pred.findings),
                    "claims": [f.claim for f in pred.findings if f.claim],
                    "detector_evidence": [f.evidence for f in pred.findings if f.evidence],
                    "detector_status": pred.status,
                    "detector_error": pred.error or "Detector status failed",
                    "match_mode": match_mode,
                    "question": gt.question,
                    "response": gt.response,
                    "reference": gt.reference,
                    "gt_reason": gt.gt_reason,
                    "gt_evidence": gt.gt_evidence,
                    "image_ref": gt.image_ref,
                }
            )
            continue

        pred_verdict, pred_label, used_findings = aggregate_findings(
            pred.findings,
            detector_id_filter=cfg.detector_id_filter,
            empty_findings_as=cfg.empty_findings_as,
        )
        outcome = _classify_outcome(gt.gt_label, pred_label)
        detector_ids = sorted({f.detector_id for f in used_findings if f.detector_id})
        detector_id_str = (
            ", ".join(detector_ids)
            if detector_ids
            else (pred.detector_id or cfg.detector_id_filter or "")
        )

        per_sample_rows.append(
            {
                "record_uid": gt.record_uid,
                "run_id": gt.run_id,
                "sample_id": gt.sample_id,
                "dataset_name": gt.dataset_name,
                "model_id": gt.model_id,
                "category": gt.category,
                "split": gt.split,
                "gt_label": gt.gt_label,
                "pred_label": pred_label,
                "pred_verdict": pred_verdict,
                "outcome": outcome,
                "outcome_vi": OUTCOME_LABELS_VI[outcome],
                "detector_id": detector_id_str,
                "num_findings": len(used_findings),
                "claims": [f.claim for f in used_findings if f.claim],
                "detector_evidence": [f.evidence for f in used_findings if f.evidence],
                "detector_status": pred.status,
                "detector_error": None,
                "match_mode": match_mode,
                "question": gt.question,
                "response": gt.response,
                "reference": gt.reference,
                "gt_reason": gt.gt_reason,
                "gt_evidence": gt.gt_evidence,
                "image_ref": gt.image_ref,
            }
        )

    unmatched_predictions = [
        pred.record_uid or pred.sample_id
        for pred in predictions
        if id(pred) not in matched_pred_keys
    ]

    overall = _compute_metrics_from_rows(per_sample_rows)

    by_dataset: dict[str, Any] = {}
    grouped_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_sample_rows:
        grouped_dataset[row["dataset_name"]].append(row)
    for ds_name in sorted(grouped_dataset):
        by_dataset[ds_name] = _compute_metrics_from_rows(grouped_dataset[ds_name])

    by_category: dict[str, Any] = {}
    grouped_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_sample_rows:
        grouped_category[row["category"]].append(row)
    for cat_name in sorted(grouped_category):
        by_category[cat_name] = _compute_metrics_from_rows(grouped_category[cat_name])

    return {
        "d05_schema_version": D05_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "experiment": {
            "experiment_id": cfg.experiment_id,
            "detector_id_filter": cfg.detector_id_filter,
            "empty_findings_as": cfg.empty_findings_as,
            "notes": cfg.notes,
            "prediction_sources": prediction_sources or [],
        },
        "overall": overall,
        "by_dataset": by_dataset,
        "by_category": by_category,
        "diagnostics": {
            "total_predictions_loaded": len(predictions),
            "matched_predictions": len(matched_pred_keys),
            "unmatched_predictions_count": len(unmatched_predictions),
            "unmatched_predictions_sample": unmatched_predictions[:20],
            "fallback_sample_id_matches_count": len(fallback_matches),
            "duplicate_prediction_uids": [],
        },
        "per_sample_rows": per_sample_rows,
    }
