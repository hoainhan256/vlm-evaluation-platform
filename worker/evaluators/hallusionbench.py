from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import re
from typing import Any

from .bundles import build_evaluated_bundle, count_metric, make_sample, ratio_metric
from .core import EvaluationError, EvaluationRecord

HB_PROTOCOL = "unverified_draft_rule_based/alternative_evaluation_rule_based"
# Protocol schema requires the literal string "None" (not JSON null) for error-free predictions.
ERROR_TYPE_NONE = "None"


def parse_yes_no(raw_text: Any) -> str | None:
    if raw_text is None:
        return None
    text = str(raw_text).strip().lower()
    # Reject explicit hedges before matching leading ^(yes|no) so "Yes or No, ..." counts as a format violation.
    if not text or re.search(r"\b(yes\s*(and|or|/)\s*no|no\s*(and|or|/)\s*yes)\b", text):
        return None
    match = re.match(r"^(yes|no)\b", text)
    if match:
        return match.group(1)
    has_yes = bool(re.search(r"\byes\b", text))
    has_no = bool(re.search(r"\bno\b", text))
    if has_yes != has_no:
        return "yes" if has_yes else "no"
    return None


def _ref_label(value: Any, sid: str) -> str:
    if value is None:
        raise EvaluationError(f"HallusionBench reference is missing for {sid}")
    raw = str(value).strip().lower()
    if raw in {"1", "yes"}:
        return "yes"
    if raw in {"0", "no"}:
        return "no"
    raise EvaluationError(f"Invalid HallusionBench reference {value!r} for {sid}")


def hallusion_group_metrics(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    # Shared with worker.hallusion.decision_tree; keep reverse imports in this module function-local to avoid cycles.
    total = len(items)
    accuracy = sum(bool(row["is_correct"]) for row in items) / total if total else 0.0
    figures: dict[str, list[bool]] = defaultdict(list)
    pairs: dict[str, list[bool]] = defaultdict(list)
    for row in items:
        if row.get("figure_key") is not None:
            figures[str(row["figure_key"])].append(bool(row["is_correct"]))
        if row.get("pair_key") is not None:
            pairs[str(row["pair_key"])].append(bool(row["is_correct"]))
    complete_pairs = [outcomes for outcomes in pairs.values() if len(outcomes) >= 2]
    return {
        "aAcc": round(accuracy, 6),
        "fAcc": round(sum(all(outcomes) for outcomes in figures.values()) / len(figures), 6) if figures else 0.0,
        "qAcc": round(sum(all(outcomes) for outcomes in complete_pairs) / len(complete_pairs), 6) if complete_pairs else 0.0,
        "counts": {
            "scored_questions": total,
            "scored_figures": len(figures),
            "scored_complete_pairs": len(complete_pairs),
            "incomplete_pairs_skipped": len(pairs) - len(complete_pairs),
        },
    }


def score_hallusionbench_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    seen: set[str] = set()
    evaluated: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for index, source in enumerate(rows):
        sid = source.get("sample_id")
        if not isinstance(sid, str) or not sid.strip():
            raise EvaluationError(f"HallusionBench row {index} has no sample_id")
        if sid in seen:
            raise EvaluationError(f"Duplicate sample_id in HallusionBench rows: {sid}")
        seen.add(sid)
        question = source.get("question")
        if not isinstance(question, str) or not question.strip():
            raise EvaluationError(f"Missing HallusionBench question for {sid}")
        raw_status = str(source.get("inference_status", source.get("status", "COMPLETED"))).strip().upper()
        completed = raw_status in {"COMPLETED", "SUCCESS", "SUCCEEDED", "OK"}
        model_answer = source.get("model_answer", source.get("prediction"))
        if model_answer is not None and not isinstance(model_answer, str):
            raise EvaluationError(f"HallusionBench response for {sid} must be string or null")
        reference = source.get("gt_answer", source.get("reference_answer", source.get("reference")))
        status = "completed" if completed else ("failed" if raw_status in {"FAILED", "ERROR", "FAIL"} else "running")
        evaluation = None
        if completed:
            gt = _ref_label(reference, sid)
            parsed = parse_yes_no(model_answer)
            correct = parsed == gt
            error_type = "format_violation" if parsed is None else (ERROR_TYPE_NONE if correct else "incorrect_prediction")
            item = {
                "sample_id": sid,
                "is_correct": correct,
                "parsed_pred": parsed,
                "gt_answer": gt,
                "category": str(source.get("category", "")).strip().upper() or None,
                "subcategory": str(source.get("subcategory", "")).strip() or None,
                "difficulty": str(source.get("difficulty", "")).strip().lower() or None,
                "visual_input_raw": str(source.get("visual_input_raw", source.get("visual_input", ""))).strip() or None,
                "figure_key": source.get("figure_key"),
                "pair_key": source.get("pair_key"),
            }
            evaluated.append(item)
            evaluation = {
                "protocol": HB_PROTOCOL,
                "result": {"parsed_prediction": parsed, "reference_answer": gt, "is_correct": correct, "error_type": error_type},
            }
            if parsed is None:
                errors.append({"sample_id": sid, "error_type": "format_violation"})
        else:
            errors.append({"sample_id": sid, "error_type": "technical_error", "status": raw_status})
        metadata = {
            key: source.get(key)
            for key in ("category", "subcategory", "difficulty", "visual_input_raw", "set_id", "figure_id", "question_id", "group_id", "figure_key", "pair_key", "data_quality_flag")
            if source.get(key) is not None
        }
        samples.append(make_sample(
            sample_id=sid,
            question=question.strip(),
            image_ref=source.get("image_ref", source.get("filename")),
            reference=str(reference).strip() if reference is not None else None,
            metadata=metadata,
            response=model_answer if completed else None,
            status=status,
            evaluation=evaluation,
            error=str(source.get("error") or raw_status) if not completed else None,
        ))

    overall = hallusion_group_metrics(evaluated)
    def breakdown(field: str) -> dict[str, Any]:
        keys = sorted({row[field] for row in evaluated if row.get(field) is not None})
        return {key: hallusion_group_metrics([row for row in evaluated if row.get(field) == key]) for key in keys}

    # Keep lazy to avoid circular import with worker.hallusion.decision_tree.
    from worker.hallusion.decision_tree import summarize_rows_diagnostic

    try:
        diag_result = summarize_rows_diagnostic(rows)
    except ValueError as exc:
        raise EvaluationError(str(exc)) from exc
    diagnostic_summary = diag_result[1] if diag_result is not None else None

    metrics = {
        "benchmark": "hallusionbench",
        "protocol_version": "unverified_draft_rule_based",
        "evaluation_mode": "alternative_evaluation_rule_based",
        "summary_counts": {
            "total_predictions_received": len(rows),
            "scored_questions": overall["counts"]["scored_questions"],
            "scored_figures": overall["counts"]["scored_figures"],
            "scored_complete_pairs": overall["counts"]["scored_complete_pairs"],
            "incomplete_pairs_skipped": overall["counts"]["incomplete_pairs_skipped"],
            "error_records": len(errors),
        },
        "metrics": {key: overall[key] for key in ("aAcc", "fAcc", "qAcc")},
        "by_category": breakdown("category"),
        "by_subcategory": breakdown("subcategory"),
        "by_difficulty": breakdown("difficulty"),
        "by_visual_input": breakdown("visual_input_raw"),
        "errors": errors,
        "diagnostic": diagnostic_summary,
    }
    return samples, metrics


def hallusion_bundle_metrics(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    metrics = [ratio_metric(key, label, value) for key, label, value in (
        ("aAcc", "Accuracy per question", summary["metrics"]["aAcc"]),
        ("fAcc", "Accuracy per figure", summary["metrics"]["fAcc"]),
        ("qAcc", "Accuracy per complete pair", summary["metrics"]["qAcc"]),
    )]
    counts = summary["summary_counts"]
    for key in ("scored_questions", "scored_figures", "scored_complete_pairs", "incomplete_pairs_skipped", "error_records"):
        metrics.append(count_metric(key, key.replace("_", " "), counts[key]))
    return metrics


def build_hallusionbench_bundle(*, run_id: str, model_id: str, model_label: str, model_revision: str | None, rows: Sequence[Mapping[str, Any]], dataset_revision: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    samples, summary = score_hallusionbench_rows(rows)
    bundle = build_evaluated_bundle(
        run_id=run_id, model_id=model_id, model_label=model_label, model_revision=model_revision,
        dataset_id="hallusionbench", dataset_label="HallusionBench", dataset_revision=dataset_revision,
        protocol=HB_PROTOCOL, samples=samples, metrics=hallusion_bundle_metrics(summary),
        evaluated_samples=summary["summary_counts"]["scored_questions"],
    )
    return bundle, summary


def score_hallusionbench_records(records: Sequence[EvaluationRecord]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = [{
        "sample_id": record.sample_id,
        "question": record.question,
        "reference": record.reference,
        "model_answer": record.response,
        "inference_status": record.status,
        **dict(record.metadata),
    } for record in records]
    return score_hallusionbench_rows(rows)


def score_hallusionbench_diagnostic(
    rows: Sequence[Mapping[str, Any]],
    *,
    split_assignment: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # Keep lazy to avoid circular import with worker.hallusion.decision_tree.
    from worker.hallusion.decision_tree import summarize_rows_diagnostic
    from worker.hallusion.schemas import validate_contract_c_record

    try:
        result = summarize_rows_diagnostic(rows, split_assignment=split_assignment)
        if result is None:
            raise EvaluationError(
                "HallusionBench diagnostic scoring requires category, visual_input, and valid ground-truth labels"
            )
        cause_records, summary = result
        validated = [validate_contract_c_record(rec) for rec in cause_records]
    except ValueError as exc:
        raise EvaluationError(str(exc)) from exc
    return validated, summary
