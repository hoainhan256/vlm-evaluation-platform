"""POPE deterministic binary scoring, preserving the project's normalized-label protocol."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .bundles import build_evaluated_bundle, count_metric, make_sample, ratio_metric
from .core import EvaluationError, EvaluationRecord

POPE_STRATEGIES = ("random", "popular", "adversarial")
POPE_PROTOCOL = "pope-deterministic-binary-v1"


def _binary_label(value: Any, field: str, sample_id: str) -> str:
    if not isinstance(value, str) or value.strip().lower() not in {"yes", "no"}:
        raise EvaluationError(f"{field} for {sample_id} must already be normalized to 'yes' or 'no'")
    return value.strip().lower()


def _metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, int | float]:
    tp = sum(row["prediction"] == "yes" and row["reference"] == "yes" for row in rows)
    tn = sum(row["prediction"] == "no" and row["reference"] == "no" for row in rows)
    fp = sum(row["prediction"] == "yes" and row["reference"] == "no" for row in rows)
    fn = sum(row["prediction"] == "no" and row["reference"] == "yes" for row in rows)
    n = len(rows)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": (tp + tn) / n if n else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "yes_ratio": sum(row["prediction"] == "yes" for row in rows) / n if n else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "fnr": fn / (fn + tp) if fn + tp else 0.0,
        "positive_labels": tp + fn,
        "negative_labels": tn + fp,
    }


def score_pope_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Score records with normalized prediction and label fields; malformed labels fail loudly."""
    seen: set[str] = set()
    scored: list[dict[str, Any]] = []
    output_samples: list[dict[str, Any]] = []
    for index, source in enumerate(rows):
        sid = source.get("sample_id")
        if not isinstance(sid, str) or not sid.strip():
            raise EvaluationError(f"POPE row {index} has no sample_id")
        if sid in seen:
            raise EvaluationError(f"Duplicate sample_id in POPE rows: {sid}")
        seen.add(sid)
        raw_status = str(source.get("status", "completed")).strip().lower()
        status_map = {
            "completed": "completed", "success": "completed", "succeeded": "completed",
            "ok": "completed", "done": "completed", "failed": "failed", "fail": "failed",
            "error": "failed", "running": "running", "queued": "queued", "pending": "queued",
        }
        status = status_map.get(raw_status)
        if status not in {"completed", "failed", "running", "queued"}:
            raise EvaluationError(f"Unsupported POPE status {raw_status!r} for {sid}")
        question = source.get("question")
        if not isinstance(question, str) or not question.strip():
            raise EvaluationError(f"Missing POPE question for {sid}")
        reference = source.get("reference", source.get("label"))
        prediction = source.get("prediction")
        strategy = str(source.get("strategy", source.get("category", ""))).strip().lower()
        if strategy not in POPE_STRATEGIES:
            raise EvaluationError(f"Invalid POPE strategy {strategy!r} for {sid}")
        response = prediction if isinstance(prediction, str) else source.get("raw_output")
        evaluation = None
        error = source.get("error")
        if status == "completed":
            reference = _binary_label(reference, "reference", sid)
            prediction = _binary_label(prediction, "prediction", sid)
            result = {
                "reference": reference,
                "prediction": prediction,
                "is_correct": prediction == reference,
                "strategy": strategy,
            }
            scored.append({"sample_id": sid, "reference": reference, "prediction": prediction, "strategy": strategy})
            evaluation = {"protocol": POPE_PROTOCOL, "result": result}
        else:
            response = None
        output_samples.append(make_sample(
            sample_id=sid,
            question=question.strip(),
            image_ref=source.get("image_ref"),
            reference=reference if status == "completed" else (str(reference) if reference is not None else None),
            metadata={k: v for k, v in source.items() if k in {"id", "question_id", "strategy", "category", "image_source", "sample_key", "row_index"}},
            response=response,
            status=status,
            evaluation=evaluation,
            error=str(error) if error else None,
        ))

    by_strategy = {strategy: _metrics([row for row in scored if row["strategy"] == strategy]) for strategy in POPE_STRATEGIES}
    summary = {"overall": _metrics(scored), "by_strategy": by_strategy}
    return output_samples, summary


def pope_bundle_metrics(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    fields = (
        ("accuracy", "Accuracy", "ratio"),
        ("precision", "Precision", "ratio"),
        ("recall", "Recall", "ratio"),
        ("f1", "F1", "ratio"),
        ("yes_ratio", "Yes ratio", "ratio"),
        ("fpr", "False positive rate", "ratio"),
        ("fnr", "False negative rate", "ratio"),
        ("tp", "TP", "count"), ("tn", "TN", "count"),
        ("fp", "FP", "count"), ("fn", "FN", "count"),
    )
    for scope, data in [("overall", summary["overall"]), *summary["by_strategy"].items()]:
        for key, label, unit in fields:
            metrics.append({
                "key": f"{scope}_{key}",
                "label": f"{scope}: {label}",
                "value": data[key],
                "unit": unit,
            })
    return metrics


def build_pope_bundle(*, run_id: str, model_id: str, model_label: str, model_revision: str | None, rows: Sequence[Mapping[str, Any]], dataset_revision: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    samples, summary = score_pope_rows(rows)
    completed = sum(sample["status"] == "completed" for sample in samples)
    bundle = build_evaluated_bundle(
        run_id=run_id, model_id=model_id, model_label=model_label, model_revision=model_revision,
        dataset_id="pope", dataset_label="POPE", dataset_revision=dataset_revision,
        protocol=POPE_PROTOCOL, samples=samples, metrics=pope_bundle_metrics(summary), evaluated_samples=completed,
    )
    return bundle, summary


def score_pope_records(records: Sequence[EvaluationRecord]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Dataset scorer entry point for shared direct-Worker joins."""
    rows = [{
        "sample_id": record.sample_id,
        "question": record.question,
        "reference": record.reference,
        "prediction": record.response,
        "status": record.status,
        "strategy": record.metadata.get("strategy"),
        "error": record.error,
    } for record in records]
    return score_pope_rows(rows)
