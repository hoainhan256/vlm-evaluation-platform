"""Manual review pack export, reviewer agreement, gold scoring, and model comparison."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
from typing import Any

from .schemas import (
    HallusionSchemaError,
    atomic_write_json,
    atomic_write_text,
    guard_distinct_paths,
    read_jsonl,
    validate_contract_a_record,
    validate_contract_e_record,
    write_jsonl,
)
from .splits import SplitAssignment, canonical_group_id, load_splits_json

REVIEW_COLUMNS = (
    "annotation_id",
    "sample_id",
    "run_id",
    "dataset_id",
    "model_id",
    "image_ref",
    "question",
    "response",
    "label",
    "reason",
    "evidence",
    "annotator_id",
    "annotation_status",
    "review_status",
)
VALID_REVIEW_LABELS = frozenset({"correct", "false_premise", "unclear"})
VERDICT_TO_LABEL = {
    "supported": "correct",
    "contradicted": "false_premise",
    "uncertain": "unclear",
}
REVIEW_SUBCATEGORIES = ("ocr", "table")
SELECTION_REPORT_NAME = "manual_review_selection.json"
AGREEMENT_REPORT_NAME = "reviewer_agreement.json"
DISAGREEMENTS_NAME = "disagreements.csv"
SCORE_REPORT_NAME = "review_score.json"
EXAMPLES_JSON_NAME = "review_examples.json"
EXAMPLES_MD_NAME = "review_examples.md"
COMPARISON_SCHEMA_VERSION = "1.0"
COMPARISON_REQUIRED_FILES = (
    "decision_tree_summary.json",
    "d1_eval.json",
    "d2_eval.json",
    "prob_eval_single_sample.json",
    "prob_eval_paired_audit.json",
    "vcd_report.json",
)
COMPARISON_COLUMNS = (
    "Model",
    "aAcc",
    "fAcc",
    "qAcc",
    "LH",
    "VI",
    "Mix",
    "D1 F1",
    "D2 AUROC (LH vs non-LH)",
    "D2 AUROC (LH vs VI)",
    "p_hallucination AUROC (single_sample)",
    "p_hallucination AUPRC (single_sample)",
    "p_hallucination Brier (single_sample)",
    "p_hallucination ECE (single_sample)",
    "p_hallucination AUROC (paired_audit)",
    "p_hallucination AUPRC (paired_audit)",
    "p_hallucination Brier (paired_audit)",
    "p_hallucination ECE (paired_audit)",
    "VCD ΔqAcc",
)
MITIGATION_SUMMARY_SCHEMA_VERSION = "1.0"
MITIGATION_SUMMARY_JSON_NAME = "manual_mitigation_summary.json"
MITIGATION_SUMMARY_MD_NAME = "manual_mitigation_summary.md"
U5_SUMMARY_SCHEMA_VERSION = "1.0"
U5_SUMMARY_JSON_NAME = "u5_risk_zone_summary.json"
U5_SUMMARY_MD_NAME = "u5_risk_zone_summary.md"
U5_ZONE_ORDER = (
    "GREEN_VERIFIED",
    "GREEN_AUTO_ACCEPT",
    "YELLOW_MITIGATE",
    "RED_NEEDS_REVIEW",
    "GUARD_UNTOUCHED",
)
_U5_CHART_FORBIDDEN_ACTION_SOURCES = frozenset(
    {
        "ocr_u4_structural",
        "ocr_u4_positive_evidence",
        "ocr_override",
        "warning_only",
        "pa2_ocr_grounded",
        "pa2_ocr_grounded_prompt",
    }
)
MITIGATION_REVIEW_REQUIRED_COLUMNS = (
    "sample_id",
    "model_id",
    "bucket",
    "category",
    "subcategory",
    "visual_input",
    "image_ref",
    "question",
    "baseline_pred",
    "vcd_pred",
    "stage1_pred",
    "stage1_action",
    "p_hallucination",
    "data_quality_flag",
    "human_verdict_after",
    "evidence_note",
    "fallback_suggestion",
)
VALID_MITIGATION_VERDICTS = (
    "real_fix",
    "prevented_regression",
    "still_hallucinated",
    "new_regression",
    "unclear",
)
VALID_MITIGATION_ACTIONS = (
    "baseline",
    "vcd",
    "ocr_override",
    "warning_only",
    "pa2_ocr_grounded",
)
VALID_MITIGATION_CATEGORIES = ("VD", "VS")
VALID_MITIGATION_SUBCATEGORIES = (
    "chart",
    "figure",
    "illusion",
    "map",
    "math",
    "ocr",
    "table",
    "video",
)
_MITIGATION_REVIEWER_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _review_file_names(target: int) -> tuple[str, str, str]:
    """Return the review export filenames so they always match the requested target."""
    return (
        f"manual_review_{target}.csv",
        f"manual_review_{target}.jsonl",
        SELECTION_REPORT_NAME,
    )


def _stable_key(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def _is_flagged(prediction: Mapping[str, Any]) -> bool:
    """Flag only rows where a detector reported a conflict, never confirming evidence."""
    signals = prediction.get("signals", {})
    if signals.get("d1_invariant_flag") == 1:
        return True
    if signals.get("ocr_conflict_signal") == 1:
        return True
    return any(
        str(finding.get("detector_id", "")).startswith(("hb-d1", "hb-ocr"))
        and str(finding.get("verdict", "")) == "contradicted"
        for finding in prediction.get("findings", [])
    )


def _group_summary(group_id: str, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    risk_counts = Counter(row["prediction"]["risk_band"] for row in rows)
    visual_counts = Counter(str(row["record"]["visual_input"]) for row in rows)
    flagged_rows = sum(1 for row in rows if _is_flagged(row["prediction"]))
    subcategories = {row["record"]["subcategory"] for row in rows}
    if len(subcategories) != 1:
        raise ValueError(f"Review group {group_id} spans multiple subcategories: {subcategories}")
    return {
        "group_id": group_id,
        "subcategory": next(iter(subcategories)),
        "rows": list(rows),
        "size": len(rows),
        "risk_counts": dict(risk_counts),
        "visual_counts": dict(visual_counts),
        "flagged_rows": flagged_rows,
    }


def _selection_score(
    group: Mapping[str, Any],
    *,
    current_risk: Counter[str],
    current_visual: Counter[str],
    current_flagged: int,
    current_size: int,
    quota: int,
    seed: int,
) -> tuple[float, str]:
    risk_target = quota / 3.0
    visual_target = quota / 2.0
    flagged_target = quota / 3.0
    score = 0.0
    for band, count in group["risk_counts"].items():
        deficit = max(0.0, risk_target - current_risk[band])
        score += 3.0 * deficit * count / max(risk_target, 1.0)
    for visual_input, count in group["visual_counts"].items():
        deficit = max(0.0, visual_target - current_visual[visual_input])
        score += 2.0 * deficit * count / max(visual_target, 1.0)
    flagged_deficit = max(0.0, flagged_target - current_flagged)
    score += flagged_deficit * group["flagged_rows"] / max(flagged_target, 1.0)
    score -= 5.0 * max(0, current_size + group["size"] - quota)
    return score, _stable_key(seed, group["group_id"])


def _select_groups(
    groups: Sequence[dict[str, Any]],
    *,
    target: int,
    minimum: int,
    maximum: int,
    seed: int,
) -> list[dict[str, Any]]:
    remaining = {group["group_id"]: group for group in groups}
    selected: dict[str, dict[str, Any]] = {}
    quota_per_subcategory = target // len(REVIEW_SUBCATEGORIES)

    def total() -> int:
        return sum(group["size"] for group in selected.values())

    def subcategory_counts() -> Counter[str]:
        return Counter(item["subcategory"] for item in selected.values())

    def over_quota_subcategory() -> str | None:
        counts = subcategory_counts()
        over = [
            name for name in REVIEW_SUBCATEGORIES if counts.get(name, 0) > quota_per_subcategory
        ]
        if not over:
            return None
        return max(over, key=lambda name: (counts[name], name))

    for subcategory_index, subcategory in enumerate(REVIEW_SUBCATEGORIES):
        quota = quota_per_subcategory
        if subcategory_index < target % len(REVIEW_SUBCATEGORIES):
            quota += 1
        current_risk: Counter[str] = Counter()
        current_visual: Counter[str] = Counter()
        current_flagged = 0
        current_size = 0
        while current_size < quota:
            selected_total = total()
            candidates = [
                group
                for group in remaining.values()
                if group["subcategory"] == subcategory
                # The cap applies to the combined selection, not one subcategory.
                and selected_total + group["size"] <= maximum
            ]
            if not candidates:
                break
            group = max(
                candidates,
                key=lambda item: _selection_score(
                    item,
                    current_risk=current_risk,
                    current_visual=current_visual,
                    current_flagged=current_flagged,
                    current_size=current_size,
                    quota=quota,
                    seed=seed,
                ),
            )
            selected[group["group_id"]] = group
            remaining.pop(group["group_id"])
            current_risk.update(group["risk_counts"])
            current_visual.update(group["visual_counts"])
            current_flagged += group["flagged_rows"]
            current_size += group["size"]

    while total() > maximum:
        over = over_quota_subcategory()
        removable = sorted(
            selected.values(),
            key=lambda group: (
                0 if over is not None and group["subcategory"] == over else 1,
                -group["size"],
                _stable_key(seed, group["group_id"]),
            ),
        )
        selected.pop(removable[0]["group_id"])

    while total() > target:
        current_total = total()
        over = over_quota_subcategory()
        candidates = [
            group
            for group in selected.values()
            if current_total - group["size"] >= minimum
            and abs(current_total - group["size"] - target) < abs(current_total - target)
        ]
        if not candidates:
            break
        group = min(
            candidates,
            key=lambda item: (
                0 if over is not None and item["subcategory"] == over else 1,
                abs(current_total - item["size"] - target),
                _stable_key(seed, item["group_id"]),
            ),
        )
        selected.pop(group["group_id"])

    while total() < minimum:
        current_total = total()
        candidates = [
            group
            for group in remaining.values()
            if current_total + group["size"] <= maximum
        ]
        if not candidates:
            break
        group = max(
            candidates,
            key=lambda item: (
                -abs(current_total + item["size"] - target),
                _stable_key(seed, item["group_id"]),
            ),
        )
        selected[group["group_id"]] = group
        remaining.pop(group["group_id"])

    while total() < target:
        current_total = total()
        candidates = [
            group
            for group in remaining.values()
            if current_total + group["size"] <= maximum
            and abs(current_total + group["size"] - target) < abs(current_total - target)
        ]
        if not candidates:
            break
        group = min(
            candidates,
            key=lambda item: (
                abs(current_total + item["size"] - target),
                _stable_key(seed, item["group_id"]),
            ),
        )
        selected[group["group_id"]] = group
        remaining.pop(group["group_id"])

    return sorted(selected.values(), key=lambda group: group["group_id"])


def _review_row(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "annotation_id": f"ann::{record['run_id']}::{record['sample_id']}",
        "sample_id": record["sample_id"],
        "run_id": record["run_id"],
        "dataset_id": "hallusionbench",
        "model_id": record["model_id"],
        "image_ref": record["image_ref"] or "",
        "question": record["question"],
        "response": record["raw_response"] or "",
        "label": "",
        "reason": "",
        "evidence": "",
        "annotator_id": "",
        "annotation_status": "UNLABELED",
        "review_status": "PENDING",
    }


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> Path:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(fieldnames), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return atomic_write_text(path, "\ufeff" + buffer.getvalue())


def build_review_pack(
    records_a: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    output_dir: Path,
    *,
    target: int = 70,
    minimum: int = 50,
    maximum: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    """Export a blinded Test-only review pack selected by whole canonical group IDs."""
    if not 0 < minimum <= target <= maximum:
        raise ValueError("Review bounds must satisfy 0 < minimum <= target <= maximum")
    output_dir = Path(output_dir)
    prediction_by_sample: dict[str, dict[str, Any]] = {}
    for prediction in predictions:
        validated = validate_contract_e_record(prediction)
        if validated["sample_id"] in prediction_by_sample:
            raise ValueError(f"Duplicate prediction sample_id: {validated['sample_id']}")
        prediction_by_sample[validated["sample_id"]] = validated

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped: Counter[str] = Counter()
    seen: set[str] = set()
    for record in records_a:
        validated = validate_contract_a_record(record)
        sample_id = validated["sample_id"]
        if sample_id in seen:
            raise ValueError(f"Duplicate Contract A sample_id in review pack: {sample_id}")
        seen.add(sample_id)
        prediction = prediction_by_sample.get(sample_id)
        if prediction is None:
            skipped["missing_prediction"] += 1
            continue
        prediction_run_id = str(prediction.get("run_id") or "")
        if prediction_run_id != validated["run_id"]:
            raise ValueError(
                f"Prediction run_id {prediction_run_id!r} does not match Contract A "
                f"run_id {validated['run_id']!r} for sample_id {sample_id}"
            )
        if prediction["split"] != "test":
            skipped["not_test"] += 1
            continue
        if validated["subcategory"] not in REVIEW_SUBCATEGORIES:
            skipped["subcategory_out_of_scope"] += 1
            continue
        if validated["visual_input"] not in {1, 2}:
            skipped["visual_input_out_of_scope"] += 1
            continue
        if prediction["risk_band"] == "excluded":
            skipped["excluded_prediction"] += 1
            continue
        grouped[canonical_group_id(validated)].append(
            {"record": validated, "prediction": prediction}
        )

    groups = [_group_summary(group_id, rows) for group_id, rows in sorted(grouped.items())]
    selected_groups = _select_groups(
        groups,
        target=target,
        minimum=minimum,
        maximum=maximum,
        seed=seed,
    )
    selected_rows = [
        row
        for group in selected_groups
        for row in sorted(group["rows"], key=lambda item: item["record"]["sample_id"])
    ]
    selected_rows.sort(
        key=lambda row: (canonical_group_id(row["record"]), row["record"]["sample_id"])
    )
    reviewer_rows = [_review_row(row["record"]) for row in selected_rows]

    by_subcategory = Counter(row["record"]["subcategory"] for row in selected_rows)
    by_visual = Counter(str(row["record"]["visual_input"]) for row in selected_rows)
    by_risk = Counter(row["prediction"]["risk_band"] for row in selected_rows)
    flagged = sum(1 for row in selected_rows if _is_flagged(row["prediction"]))
    quota = target // len(REVIEW_SUBCATEGORIES)
    report = {
        "schema_version": "1.0",
        "seed": seed,
        "bounds": {"target": target, "minimum": minimum, "maximum": maximum},
        "counts": {
            "total": len(selected_rows),
            "groups": len(selected_groups),
            "by_subcategory": {name: by_subcategory.get(name, 0) for name in REVIEW_SUBCATEGORIES},
            "by_visual_input": dict(sorted(by_visual.items())),
            "by_risk_band": dict(sorted(by_risk.items())),
            "flagged_rows": flagged,
        },
        "deviations": {
            "exact_target": len(selected_rows) == target,
            "below_minimum": len(selected_rows) < minimum,
            "above_maximum": len(selected_rows) > maximum,
            "subcategory_quota": {
                name: by_subcategory.get(name, 0) - quota for name in REVIEW_SUBCATEGORIES
            },
        },
        "skipped": dict(sorted(skipped.items())),
        "selected_group_ids": [group["group_id"] for group in selected_groups],
        "selected_sample_ids": [row["record"]["sample_id"] for row in selected_rows],
        "selection_strata": [
            {
                "group_id": group["group_id"],
                "subcategory": group["subcategory"],
                "size": group["size"],
                "risk_counts": group["risk_counts"],
                "visual_counts": group["visual_counts"],
                "flagged_rows": group["flagged_rows"],
            }
            for group in selected_groups
        ],
    }

    csv_name, jsonl_name, report_name = _review_file_names(target)
    csv_path = _write_csv(output_dir / csv_name, REVIEW_COLUMNS, reviewer_rows)
    jsonl_rows = [
        {
            "record_uid": f"{row['run_id']}::{row['sample_id']}",
            **row,
        }
        for row in reviewer_rows
    ]
    jsonl_path = write_jsonl(output_dir / jsonl_name, jsonl_rows)
    report_path = atomic_write_json(output_dir / report_name, report)
    return {
        "csv": csv_path,
        "jsonl": jsonl_path,
        "selection_report": report_path,
        "selected_sample_ids": report["selected_sample_ids"],
        "report": report,
    }


def _read_review_csv(path: Path) -> dict[str, dict[str, str]]:
    required = {"sample_id", "label", "reason", "evidence", "annotator_id"}
    rows: dict[str, dict[str, str]] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required <= set(reader.fieldnames):
            raise ValueError(f"Review CSV {path} is missing required columns: {sorted(required)}")
        for row in reader:
            sample_id = (row.get("sample_id") or "").strip()
            if not sample_id:
                raise ValueError(f"Review CSV {path} contains a blank sample_id")
            if sample_id in rows:
                raise ValueError(f"Review CSV {path} contains duplicate sample_id {sample_id}")
            label = (row.get("label") or "").strip().lower()
            if label and label not in VALID_REVIEW_LABELS:
                raise ValueError(f"Review CSV {path} has invalid label {label!r} for {sample_id}")
            # Store trimmed values so spreadsheet padding cannot change the outcome.
            cleaned = {key: (value or "").strip() for key, value in row.items()}
            cleaned["label"] = label
            rows[sample_id] = cleaned
    return rows


def _cohen_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> tuple[float | None, str | None]:
    if not labels_a:
        return None, "no_shared_labels"
    total = len(labels_a)
    observed = sum(left == right for left, right in zip(labels_a, labels_b)) / total
    categories = sorted(set(labels_a) | set(labels_b))
    expected = sum(
        (labels_a.count(category) / total) * (labels_b.count(category) / total)
        for category in categories
    )
    if expected == 1.0:
        return None, "no_expected_disagreement"
    return (observed - expected) / (1.0 - expected), None


def compare_reviewers(
    review_a: Path,
    review_b: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Compare two independent reviews without overwriting either reviewer file."""
    rows_a = _read_review_csv(review_a)
    rows_b = _read_review_csv(review_b)
    shared_ids = sorted(
        sample_id
        for sample_id in set(rows_a) & set(rows_b)
        if rows_a[sample_id]["label"] and rows_b[sample_id]["label"]
    )
    disagreements = [
        {
            "sample_id": sample_id,
            "reviewer_a_label": rows_a[sample_id]["label"],
            "reviewer_b_label": rows_b[sample_id]["label"],
            "reviewer_a_reason": rows_a[sample_id]["reason"],
            "reviewer_b_reason": rows_b[sample_id]["reason"],
            "reviewer_a_evidence": rows_a[sample_id]["evidence"],
            "reviewer_b_evidence": rows_b[sample_id]["evidence"],
        }
        for sample_id in shared_ids
        if rows_a[sample_id]["label"] != rows_b[sample_id]["label"]
    ]
    kappa, reason = _cohen_kappa(
        [rows_a[sample_id]["label"] for sample_id in shared_ids],
        [rows_b[sample_id]["label"] for sample_id in shared_ids],
    )
    report = {
        "schema_version": "1.0",
        "reviewer_a": str(review_a),
        "reviewer_b": str(review_b),
        "samples_a": len(rows_a),
        "samples_b": len(rows_b),
        "shared_samples": len(shared_ids),
        "only_in_a": sorted(set(rows_a) - set(rows_b)),
        "only_in_b": sorted(set(rows_b) - set(rows_a)),
        "missing_labels": {
            "reviewer_a": sum(1 for row in rows_a.values() if not row["label"]),
            "reviewer_b": sum(1 for row in rows_b.values() if not row["label"]),
        },
        "disagreement_count": len(disagreements),
        "cohen_kappa": kappa,
        "cohen_kappa_reason": reason,
    }
    output_dir = Path(output_dir)
    report_path = atomic_write_json(output_dir / AGREEMENT_REPORT_NAME, report)
    disagreements_path = _write_csv(
        output_dir / DISAGREEMENTS_NAME,
        (
            "sample_id",
            "reviewer_a_label",
            "reviewer_b_label",
            "reviewer_a_reason",
            "reviewer_b_reason",
            "reviewer_a_evidence",
            "reviewer_b_evidence",
        ),
        disagreements,
    )
    return {"report": report, "report_path": report_path, "disagreements": disagreements_path}


_OUTCOME_TABLE = {
    "false_premise": {
        "false_premise": "true_positive",
        "correct": "false_negative",
        "unclear": "uncertain_on_false_premise",
    },
    "correct": {
        "false_premise": "false_positive",
        "correct": "true_negative",
        "unclear": "uncertain_on_correct",
    },
    "unclear": {
        "false_premise": "false_positive_on_unclear",
        "correct": "correct_on_unclear",
        "unclear": "unclear_matched",
    },
}


def _outcome(gold_label: str, detector_label: str) -> str:
    row = _OUTCOME_TABLE.get(gold_label)
    if row is None:
        raise ValueError(f"Unsupported gold label: {gold_label!r}")
    outcome = row.get(detector_label)
    if outcome is None:
        raise ValueError(f"Unsupported detector label: {detector_label!r}")
    return outcome


def _metrics(outcomes: Counter[str]) -> dict[str, float | None]:
    tp = outcomes["true_positive"]
    fp = outcomes["false_positive"]
    false_premise_total = (
        tp
        + outcomes["false_negative"]
        + outcomes["uncertain_on_false_premise"]
    )
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / false_premise_total if false_premise_total else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def score_against_gold(
    final_review: Path,
    predictions: Sequence[Mapping[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    """Score frozen Test predictions against adjudicated review labels; never refits a model."""
    review_rows = _read_review_csv(final_review)
    prediction_by_sample: dict[str, dict[str, Any]] = {}
    for prediction in predictions:
        validated = validate_contract_e_record(prediction)
        if validated["split"] != "test":
            continue
        if validated["sample_id"] in prediction_by_sample:
            raise ValueError(f"Duplicate prediction sample_id: {validated['sample_id']}")
        prediction_by_sample[validated["sample_id"]] = validated

    outcomes: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    examples_by_outcome: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample_id in sorted(review_rows):
        review = review_rows[sample_id]
        if not review["label"]:
            counts["missing_gold_label"] += 1
            continue
        prediction = prediction_by_sample.get(sample_id)
        if prediction is None:
            counts["missing_prediction"] += 1
            continue
        review_run_id = review.get("run_id", "")
        prediction_run_id = str(prediction.get("run_id") or "")
        if review_run_id and prediction_run_id and review_run_id != prediction_run_id:
            counts["missing_prediction"] += 1
            continue
        findings = list(prediction["findings"])
        finding = next(
            (
                item
                for item in findings
                if str(item.get("detector_id", "")).startswith("hb-prob")
            ),
            findings[0] if findings else None,
        )
        if prediction["is_technical_error"]:
            outcome = "technical_error"
            counts["technical_error"] += 1
        elif prediction["is_format_violation"]:
            outcome = "format_violation"
            counts["format_violation"] += 1
        elif prediction["data_quality_flag"] is not None:
            outcome = "dataset_issue"
            counts["dataset_issue"] += 1
        elif prediction["risk_band"] == "excluded":
            outcome = "excluded_missing_evidence"
            counts["excluded_missing_evidence"] += 1
        else:
            detector_label = VERDICT_TO_LABEL[prediction["verdict"]]
            outcome = _outcome(review["label"], detector_label)
            outcomes[outcome] += 1
        if review["reason"] and review["evidence"] and finding is not None:
            examples_by_outcome[outcome].append(
                {
                    "sample_id": sample_id,
                    "gold_label": review["label"],
                    "reason": review["reason"],
                    "evidence": review["evidence"],
                    "detector_verdict": prediction["verdict"],
                    "detector_claim": finding["claim"],
                    "detector_evidence": finding["evidence"],
                    "outcome": outcome,
                }
            )

    selected_examples: list[dict[str, Any]] = []
    outcome_names = sorted(examples_by_outcome)
    index = 0
    while len(selected_examples) < 8:
        added = False
        for outcome in outcome_names:
            if index < len(examples_by_outcome[outcome]):
                selected_examples.append(examples_by_outcome[outcome][index])
                added = True
                if len(selected_examples) == 8:
                    break
        if not added:
            break
        index += 1

    report = {
        "schema_version": "1.0",
        "split": "test",
        "counts": {
            "reviewed": len(review_rows),
            "scored": sum(outcomes.values()),
            "technical_error": counts["technical_error"],
            "format_violation": counts["format_violation"],
            "dataset_issue": counts["dataset_issue"],
            "excluded_missing_evidence": counts["excluded_missing_evidence"],
            "missing_gold_label": counts["missing_gold_label"],
            "missing_prediction": counts["missing_prediction"],
        },
        "outcomes": dict(sorted(outcomes.items())),
        "metrics": _metrics(outcomes),
        "examples": {
            "selected": len(selected_examples),
            "requested_minimum": 6,
            "shortfall": max(0, 6 - len(selected_examples)),
        },
    }
    output_dir = Path(output_dir)
    report_path = atomic_write_json(output_dir / SCORE_REPORT_NAME, report)
    examples_path = atomic_write_json(output_dir / EXAMPLES_JSON_NAME, selected_examples)
    markdown_lines = ["# HallusionBench review examples", ""]
    for example in selected_examples:
        markdown_lines.extend(
            [
                f"## {example['sample_id']} — {example['outcome']}",
                "",
                f"- Gold label: `{example['gold_label']}`",
                f"- Reason: {example['reason']}",
                f"- Evidence: {example['evidence']}",
                f"- Detector verdict: `{example['detector_verdict']}`",
                f"- Detector evidence: {example['detector_evidence']}",
                "",
            ]
        )
    markdown_path = atomic_write_text(
        output_dir / EXAMPLES_MD_NAME,
        "\n".join(markdown_lines),
    )
    return {
        "report": report,
        "report_path": report_path,
        "examples": examples_path,
        "examples_markdown": markdown_path,
    }


def _load_comparison_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"Missing required input file: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return payload


def _require_finite_number(
    payload: Mapping[str, Any],
    keys: Sequence[str],
    source: Path,
) -> float:
    value: Any = payload
    dotted = ".".join(keys)
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            raise ValueError(f"Missing field {dotted} in {source}")
        value = value[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Field {dotted} in {source} must be a finite number (got {value!r})")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Field {dotted} in {source} must be finite (got {value!r})")
    return number


def _probability_metrics(payload: Mapping[str, Any], source: Path) -> dict[str, float]:
    split = payload.get("split")
    if split != "test":
        raise ValueError(f"Expected test split in {source} (got split={split!r})")
    return {
        metric: _require_finite_number(payload, ("p_hallucination", metric), source)
        for metric in ("auroc", "auprc", "brier", "ece")
    }


def summarize_model_results(label: str, model_dir: Path) -> dict[str, Any]:
    """Extract one comparison row from a completed HallusionBench result directory."""
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise ValueError(f"Missing model result directory: {model_dir}")
    missing = [
        str(model_dir / filename)
        for filename in COMPARISON_REQUIRED_FILES
        if not (model_dir / filename).is_file()
    ]
    if missing:
        raise ValueError(
            f"Model {label!r} is missing required input file(s): {', '.join(missing)}"
        )
    payloads = {
        filename: _load_comparison_json(model_dir / filename)
        for filename in COMPARISON_REQUIRED_FILES
    }
    decision_tree = payloads["decision_tree_summary.json"]
    decision_tree_path = model_dir / "decision_tree_summary.json"
    d1 = payloads["d1_eval.json"]
    d1_path = model_dir / "d1_eval.json"
    d2 = payloads["d2_eval.json"]
    d2_path = model_dir / "d2_eval.json"
    single_path = model_dir / "prob_eval_single_sample.json"
    paired_path = model_dir / "prob_eval_paired_audit.json"
    vcd_path = model_dir / "vcd_report.json"

    return {
        "label": label,
        "model_dir": str(model_dir),
        "metrics": {
            metric: _require_finite_number(
                decision_tree, ("metrics", metric), decision_tree_path
            )
            for metric in ("aAcc", "fAcc", "qAcc")
        },
        "causes": {
            cause: _require_finite_number(
                decision_tree, ("cause_rates_clean", cause), decision_tree_path
            )
            for cause in ("LH", "VI", "Mix")
        },
        "d1": {
            "f1": _require_finite_number(d1, ("groups", "overall", "f1"), d1_path),
        },
        "d2": {
            "lh_vs_non_lh_auroc": _require_finite_number(
                d2,
                (
                    "cuts",
                    "lh_vs_non_lh",
                    "strict",
                    "test",
                    "scores",
                    "score_comb",
                    "auroc",
                ),
                d2_path,
            ),
            "lh_vs_vi_auroc": _require_finite_number(
                d2,
                ("cuts", "lh_vs_vi", "strict", "test", "scores", "score_comb", "auroc"),
                d2_path,
            ),
        },
        "p_hallucination": {
            "single_sample": _probability_metrics(
                payloads["prob_eval_single_sample.json"], single_path
            ),
            "paired_audit": _probability_metrics(
                payloads["prob_eval_paired_audit.json"], paired_path
            ),
        },
        "vcd": {
            "delta_qAcc": _require_finite_number(
                payloads["vcd_report.json"], ("overall", "delta", "qAcc"), vcd_path
            ),
        },
    }


def _format_percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def _format_metric(value: float) -> str:
    return f"{value:.4f}"


def _render_comparison_markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "# HallusionBench Multi-Model Comparison",
        "",
        "| " + " | ".join(COMPARISON_COLUMNS) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(COMPARISON_COLUMNS) - 1)) + " |",
    ]
    for row in rows:
        metrics = row["metrics"]
        causes = row["causes"]
        single = row["p_hallucination"]["single_sample"]
        paired = row["p_hallucination"]["paired_audit"]
        values = [
            str(row["label"]).replace("|", "\\|"),
            _format_percent(metrics["aAcc"]),
            _format_percent(metrics["fAcc"]),
            _format_percent(metrics["qAcc"]),
            _format_percent(causes["LH"]),
            _format_percent(causes["VI"]),
            _format_percent(causes["Mix"]),
            _format_metric(row["d1"]["f1"]),
            _format_metric(row["d2"]["lh_vs_non_lh_auroc"]),
            _format_metric(row["d2"]["lh_vs_vi_auroc"]),
            _format_metric(single["auroc"]),
            _format_metric(single["auprc"]),
            _format_metric(single["brier"]),
            _format_metric(single["ece"]),
            _format_metric(paired["auroc"]),
            _format_metric(paired["auprc"]),
            _format_metric(paired["brier"]),
            _format_metric(paired["ece"]),
            f"{row['vcd']['delta_qAcc'] * 100:+.2f} pp",
        ]
        lines.append("| " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "Notes:",
            "- Accuracy metrics come from `decision_tree_summary.json` (`metrics`); "
            "`LH`/`VI`/`Mix` are clean-denominator cause rates (`cause_rates_clean`).",
            "- `D1 F1` is `d1_eval.json` `groups.overall.f1`.",
            "- D2 AUROC uses the strict cut, test split, and `score_comb`.",
            "- `p_hallucination` metrics are evaluated on the test split.",
            "- `VCD ΔqAcc` is `overall.delta.qAcc` from `vcd_report.json` "
            "(positive means improvement).",
            "",
        ]
    )
    return "\n".join(lines)


def export_model_comparison(
    model_dirs: Sequence[tuple[str, Path]],
    output_json: Path,
    output_markdown: Path,
) -> dict[str, Any]:
    """Export a JSON and Markdown comparison table across HallusionBench models."""
    if not model_dirs:
        raise ValueError("At least one --model-dir is required")
    labels: set[str] = set()
    input_files: list[Path] = []
    for label, model_dir in model_dirs:
        if not str(label).strip():
            raise ValueError("Model label must be non-empty")
        if label in labels:
            raise ValueError(f"Duplicate model label: {label}")
        labels.add(label)
        input_files.extend(Path(model_dir) / name for name in COMPARISON_REQUIRED_FILES)
    guard_distinct_paths(input_files, [output_json, output_markdown])

    rows = [summarize_model_results(label, model_dir) for label, model_dir in model_dirs]
    payload = {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "columns": list(COMPARISON_COLUMNS),
        "models": rows,
    }
    json_path = atomic_write_json(output_json, payload)
    markdown_path = atomic_write_text(
        output_markdown,
        _render_comparison_markdown(rows),
    )
    return {"payload": payload, "json": json_path, "markdown": markdown_path}


def _read_mitigation_review(path: Path) -> list[dict[str, Any]]:
    """Read one completed manual mitigation CSV and reject incomplete human review."""
    target = Path(path)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    try:
        with target.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"Mitigation review CSV {target} has no header")
            if len(reader.fieldnames) != len(set(reader.fieldnames)):
                raise ValueError(f"Mitigation review CSV {target} contains duplicate columns")
            missing = sorted(set(MITIGATION_REVIEW_REQUIRED_COLUMNS) - set(reader.fieldnames))
            if missing:
                raise ValueError(
                    f"Mitigation review CSV {target} is missing required columns: {missing}"
                )

            for raw_row in reader:
                line_number = reader.line_num
                if None in raw_row:
                    raise ValueError(
                        f"Mitigation review CSV {target} line {line_number} has extra fields"
                    )
                if any(value is None for value in raw_row.values()):
                    raise ValueError(
                        f"Mitigation review CSV {target} line {line_number} is missing fields"
                    )
                row = {key: str(value).strip() for key, value in raw_row.items()}
                sample_id = row["sample_id"]
                if not sample_id:
                    raise ValueError(
                        f"Mitigation review CSV {target} line {line_number} has a blank sample_id"
                    )
                if sample_id in seen:
                    raise ValueError(
                        f"Mitigation review CSV {target} contains duplicate sample_id {sample_id}"
                    )
                seen.add(sample_id)

                verdict = row["human_verdict_after"].lower()
                if not verdict:
                    raise ValueError(
                        f"Mitigation review CSV {target} sample {sample_id} is missing "
                        "human_verdict_after"
                    )
                if verdict not in VALID_MITIGATION_VERDICTS:
                    raise ValueError(
                        f"Mitigation review CSV {target} sample {sample_id} has invalid "
                        f"human_verdict_after {verdict!r}"
                    )
                if not row["evidence_note"]:
                    raise ValueError(
                        f"Mitigation review CSV {target} sample {sample_id} is missing evidence_note"
                    )
                if verdict in {"still_hallucinated", "new_regression"} and not row[
                    "fallback_suggestion"
                ]:
                    raise ValueError(
                        f"Mitigation review CSV {target} sample {sample_id} is missing "
                        f"fallback_suggestion for {verdict}"
                    )

                action = row["stage1_action"].lower()
                if action not in VALID_MITIGATION_ACTIONS:
                    raise ValueError(
                        f"Mitigation review CSV {target} sample {sample_id} has invalid "
                        f"stage1_action {action!r}"
                    )
                try:
                    visual_input = int(row["visual_input"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Mitigation review CSV {target} sample {sample_id} has invalid "
                        f"visual_input {row['visual_input']!r}"
                    ) from exc
                if visual_input not in {0, 1, 2}:
                    raise ValueError(
                        f"Mitigation review CSV {target} sample {sample_id} has unsupported "
                        f"visual_input {visual_input}"
                    )

                category = row["category"].upper()
                if category not in VALID_MITIGATION_CATEGORIES:
                    raise ValueError(
                        f"Mitigation review CSV {target} sample {sample_id} has invalid "
                        f"category {row['category']!r}"
                    )
                subcategory = row["subcategory"].lower()
                if subcategory not in VALID_MITIGATION_SUBCATEGORIES and not (
                    visual_input == 0 and subcategory == ""
                ):
                    raise ValueError(
                        f"Mitigation review CSV {target} sample {sample_id} has invalid "
                        f"subcategory {row['subcategory']!r}"
                    )

                normalized = {column: row[column] for column in MITIGATION_REVIEW_REQUIRED_COLUMNS}
                normalized["bucket"] = row["bucket"].lower()
                normalized["category"] = category
                normalized["subcategory"] = subcategory
                normalized["visual_input"] = visual_input
                normalized["stage1_action"] = action
                normalized["human_verdict_after"] = verdict
                rows.append(normalized)
    except OSError as exc:
        raise ValueError(f"Cannot read mitigation review CSV {target}: {exc}") from exc
    except csv.Error as exc:
        raise ValueError(f"Malformed mitigation review CSV {target}: {exc}") from exc

    if not rows:
        raise ValueError(f"Mitigation review CSV {target} contains no reviewed rows")
    return rows


def _ordered_counts(values: Counter[str], keys: Sequence[str]) -> dict[str, int]:
    return {key: int(values.get(key, 0)) for key in keys}


def _mitigation_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    verdict_counts = Counter(str(row["human_verdict_after"]) for row in rows)
    bucket_counts = Counter(str(row["bucket"]) for row in rows)
    action_counts = Counter(str(row["stage1_action"]) for row in rows)
    category_counts = Counter(str(row["category"]) for row in rows)
    subcategory_counts = Counter(str(row["subcategory"]) for row in rows)
    ocr_rows = [row for row in rows if row["stage1_action"] == "ocr_override"]
    ocr_by_subcategory: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in ocr_rows:
        ocr_by_subcategory[str(row["subcategory"])].append(row)

    positive_effect = verdict_counts["real_fix"] + verdict_counts["prevented_regression"]
    negative_effect = verdict_counts["new_regression"]
    return {
        "rows": len(rows),
        "model_ids": sorted({str(row["model_id"]) for row in rows}),
        "verdict_counts": _ordered_counts(verdict_counts, VALID_MITIGATION_VERDICTS),
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "action_counts": dict(sorted(action_counts.items())),
        "category_counts": dict(sorted(category_counts.items())),
        "subcategory_counts": dict(sorted(subcategory_counts.items())),
        "positive_effect": int(positive_effect),
        "negative_effect": int(negative_effect),
        "net_positive": int(positive_effect - negative_effect),
        "ocr_override": {
            "rows": len(ocr_rows),
            "verdict_counts": _ordered_counts(
                Counter(str(row["human_verdict_after"]) for row in ocr_rows),
                VALID_MITIGATION_VERDICTS,
            ),
            "by_subcategory": {
                subcategory: {
                    "rows": len(subcategory_rows),
                    "verdict_counts": _ordered_counts(
                        Counter(str(row["human_verdict_after"]) for row in subcategory_rows),
                        VALID_MITIGATION_VERDICTS,
                    ),
                }
                for subcategory, subcategory_rows in sorted(ocr_by_subcategory.items())
            },
        },
    }


def _render_mitigation_summary_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# Manual mitigation check summary",
        "",
        f"- Reviewed rows: **{report['overall']['rows']}**",
        f"- Positive effect (`real_fix + prevented_regression`): **{report['overall']['positive_effect']}**",
        f"- Negative effect (`new_regression`): **{report['overall']['negative_effect']}**",
        f"- Net positive: **{report['overall']['net_positive']}**",
        f"- Distinct reviews: **{report['overall']['distinct_reviews']}**",
        f"- Overlap reviews: **{len(report['overall']['overlap_review_keys'])}**",
        "",
        "## Reviewer results",
        "",
        "| Reviewer | Rows | real_fix | prevented_regression | still_hallucinated | new_regression | unclear | Positive | Negative | Net |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for reviewer, summary in report["reviewers"].items():
        counts = summary["verdict_counts"]
        lines.append(
            "| {reviewer} | {rows} | {real_fix} | {prevented} | {still} | {new} | {unclear} | "
            "{positive} | {negative} | {net} |".format(
                reviewer=reviewer,
                rows=summary["rows"],
                real_fix=counts["real_fix"],
                prevented=counts["prevented_regression"],
                still=counts["still_hallucinated"],
                new=counts["new_regression"],
                unclear=counts["unclear"],
                positive=summary["positive_effect"],
                negative=summary["negative_effect"],
                net=summary["net_positive"],
            )
        )
    overall = report["overall"]
    overall_counts = overall["verdict_counts"]
    lines.extend(
        [
            "| **overall** | {rows} | {real_fix} | {prevented} | {still} | {new} | {unclear} | "
            "{positive} | {negative} | {net} |".format(
                rows=overall["rows"],
                real_fix=overall_counts["real_fix"],
                prevented=overall_counts["prevented_regression"],
                still=overall_counts["still_hallucinated"],
                new=overall_counts["new_regression"],
                unclear=overall_counts["unclear"],
                positive=overall["positive_effect"],
                negative=overall["negative_effect"],
                net=overall["net_positive"],
            ),
            "",
            "## Safety checks",
            "",
            "| Check | Rows | Violations |",
            "|---|---:|---:|",
            "| `v=0` must keep Baseline | {rows} | {violations} |".format(
                rows=report["safety"]["v0_rows"],
                violations=report["safety"]["v0_violations"],
            ),
            "| `chart` must never use an OCR action | {rows} | {violations} |".format(
                rows=report["safety"]["chart_rows"],
                violations=report["safety"]["chart_ocr_action_violations"],
            ),
            "",
            "## OCR override by reviewer and subcategory",
            "",
            "| Reviewer | Subcategory | Rows | real_fix | prevented_regression | still_hallucinated | new_regression | unclear |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for reviewer, summary in report["reviewers"].items():
        for subcategory, subcategory_summary in summary["ocr_override"]["by_subcategory"].items():
            counts = subcategory_summary["verdict_counts"]
            lines.append(
                "| {reviewer} | {subcategory} | {rows} | {real_fix} | {prevented} | {still} | "
                "{new} | {unclear} |".format(
                    reviewer=reviewer,
                    subcategory=subcategory,
                    rows=subcategory_summary["rows"],
                    real_fix=counts["real_fix"],
                    prevented=counts["prevented_regression"],
                    still=counts["still_hallucinated"],
                    new=counts["new_regression"],
                    unclear=counts["unclear"],
                )
            )
    for subcategory, subcategory_summary in report["overall"]["ocr_override"][
        "by_subcategory"
    ].items():
        counts = subcategory_summary["verdict_counts"]
        lines.append(
            "| **overall** | {subcategory} | {rows} | {real_fix} | {prevented} | {still} | "
            "{new} | {unclear} |".format(
                subcategory=subcategory,
                rows=subcategory_summary["rows"],
                real_fix=counts["real_fix"],
                prevented=counts["prevented_regression"],
                still=counts["still_hallucinated"],
                new=counts["new_regression"],
                unclear=counts["unclear"],
            )
        )
    lines.extend(
        [
            "",
            "## Acceptance criteria",
            "",
            "- Positive effect exceeds negative effect: **{}**".format(
                "yes" if report["criteria"]["positive_exceeds_negative"] else "no"
            ),
            "- Safety checks passed: **{}**".format(
                "yes" if report["criteria"]["safety_passed"] else "no"
            ),
            "- Duplicate reviewer/sample overlap absent: **{}**".format(
                "no" if report["criteria"]["overlap_detected"] else "yes"
            ),
            "- Overall criteria passed: **{}**".format(
                "yes" if report["criteria"]["passed"] else "no"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def summarize_mitigation_checks(
    reviews: Sequence[tuple[str, Path]],
    output_dir: Path,
) -> dict[str, Any]:
    """Aggregate completed manual mitigation reviews and write JSON/Markdown reports."""
    if not reviews:
        raise ValueError("At least one mitigation review CSV is required")
    output_dir = Path(output_dir)
    json_path = output_dir / MITIGATION_SUMMARY_JSON_NAME
    markdown_path = output_dir / MITIGATION_SUMMARY_MD_NAME
    repo_root = Path(__file__).resolve().parents[2]
    artifacts_root = repo_root / "artifacts"
    resolved_output_dir = output_dir.resolve()
    if resolved_output_dir.is_relative_to(repo_root) and not resolved_output_dir.is_relative_to(
        artifacts_root
    ):
        raise ValueError(
            "Mitigation summary output must be outside Git or under artifacts/"
        )

    normalized_reviews: list[tuple[str, Path]] = []
    seen_labels: set[str] = set()
    seen_paths: set[str] = set()
    for label, path in reviews:
        normalized_label = str(label).strip()
        if not normalized_label:
            raise ValueError("Mitigation reviewer label must not be blank")
        if _MITIGATION_REVIEWER_LABEL_RE.fullmatch(normalized_label) is None:
            raise ValueError(f"Invalid mitigation reviewer label: {normalized_label!r}")
        label_key = normalized_label.casefold()
        if label_key in seen_labels:
            raise ValueError(f"Duplicate mitigation reviewer label: {normalized_label}")
        seen_labels.add(label_key)

        normalized_path = Path(path)
        path_key = os.path.normcase(str(normalized_path.resolve()))
        if path_key in seen_paths:
            raise ValueError(f"Duplicate input path for mitigation reviews: {normalized_path}")
        seen_paths.add(path_key)
        normalized_reviews.append((normalized_label, normalized_path))
    guard_distinct_paths(
        [path for _label, path in normalized_reviews],
        [json_path, markdown_path],
    )

    combined_rows: list[dict[str, Any]] = []
    reviewer_summaries: dict[str, Any] = {}
    for label, path in normalized_reviews:
        rows = _read_mitigation_review(path)
        reviewer_rows = [{**row, "reviewer": label} for row in rows]
        combined_rows.extend(reviewer_rows)
        reviewer_summaries[label] = _mitigation_summary(reviewer_rows)

    overall = _mitigation_summary(combined_rows)
    review_key_counts = Counter(
        f"{row['model_id']}::{row['sample_id']}" for row in combined_rows
    )
    overall["distinct_reviews"] = len(review_key_counts)
    overall["overlap_review_keys"] = sorted(
        review_key for review_key, count in review_key_counts.items() if count > 1
    )

    v0_rows = [row for row in combined_rows if int(row["visual_input"]) == 0]
    v0_violations = [row for row in v0_rows if row["stage1_action"] != "baseline"]
    chart_rows = [row for row in combined_rows if row["subcategory"] == "chart"]
    chart_overrides = [row for row in chart_rows if row["stage1_action"] == "ocr_override"]
    chart_warnings = [row for row in chart_rows if row["stage1_action"] == "warning_only"]
    chart_pa2 = [row for row in chart_rows if row["stage1_action"] == "pa2_ocr_grounded"]
    chart_ocr_actions = [*chart_overrides, *chart_warnings, *chart_pa2]
    safety = {
        "v0_rows": len(v0_rows),
        "v0_violations": len(v0_violations),
        "v0_violation_samples": [
            {"reviewer": row["reviewer"], "sample_id": row["sample_id"]}
            for row in v0_violations
        ],
        "chart_rows": len(chart_rows),
        "chart_ocr_override_violations": len(chart_overrides),
        "chart_ocr_warning_only_violations": len(chart_warnings),
        "chart_pa2_ocr_grounded_violations": len(chart_pa2),
        "chart_ocr_action_violations": len(chart_ocr_actions),
        "chart_ocr_action_samples": [
            {
                "reviewer": row["reviewer"],
                "sample_id": row["sample_id"],
                "stage1_action": row["stage1_action"],
            }
            for row in chart_ocr_actions
        ],
    }
    safety["passed"] = not v0_violations and not chart_ocr_actions
    positive_exceeds_negative = overall["positive_effect"] > overall["negative_effect"]
    overlap_detected = bool(overall["overlap_review_keys"])
    report = {
        "schema_version": MITIGATION_SUMMARY_SCHEMA_VERSION,
        "metric_definitions": {
            "positive_effect": "real_fix + prevented_regression",
            "negative_effect": "new_regression",
            "net_positive": "positive_effect - negative_effect",
            "neutral_verdicts": ["still_hallucinated", "unclear"],
        },
        "reviewers": reviewer_summaries,
        "overall": overall,
        "reviewed_samples": [
            {
                "reviewer": row["reviewer"],
                "model_id": row["model_id"],
                "sample_id": row["sample_id"],
            }
            for row in combined_rows
        ],
        "safety": safety,
        "criteria": {
            "positive_exceeds_negative": positive_exceeds_negative,
            "safety_passed": safety["passed"],
            "overlap_detected": overlap_detected,
            "passed": positive_exceeds_negative and safety["passed"] and not overlap_detected,
        },
    }
    markdown = _render_mitigation_summary_markdown(report)
    return {
        "report": report,
        "json": atomic_write_json(json_path, report),
        "markdown": atomic_write_text(markdown_path, markdown),
    }


def _u5_normalize_binary(value: Any) -> str | None:
    """Normalize a yes/no answer from a routed record or evaluation map."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"yes", "1", "true"}:
        return "yes"
    if text in {"no", "0", "false"}:
        return "no"
    return None


def _u5_ground_truth(eval_map: Mapping[str, Any], sample_id: str) -> str:
    if sample_id not in eval_map:
        raise ValueError(f"Missing ground truth for routed sample {sample_id}")
    value: Any = eval_map[sample_id]
    if hasattr(value, "reference"):
        value = getattr(value, "reference")
    elif isinstance(value, Mapping):
        matched: Any = None
        for key in ("gt_answer", "reference", "reference_answer", "ground_truth", "label"):
            candidate = value.get(key)
            if candidate is not None and not isinstance(candidate, bool) and str(candidate).strip():
                matched = candidate
                break
        value = matched
    normalized = _u5_normalize_binary(value)
    if normalized is None:
        raise ValueError(
            f"Invalid HallusionBench ground truth {value!r} for routed sample {sample_id}"
        )
    return normalized


def _u5_visual_input(record: Mapping[str, Any], sample_id: str) -> int:
    raw = record.get("visual_input")
    if isinstance(raw, bool):
        raise ValueError(f"Invalid visual_input {raw!r} for routed sample {sample_id}")
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid visual_input {raw!r} for routed sample {sample_id}"
        ) from exc
    if value not in {0, 1, 2}:
        raise ValueError(f"Unsupported visual_input {value} for routed sample {sample_id}")
    return value


def summarize_u5_risk_zones(
    routed_records: Sequence[Mapping[str, Any]],
    *,
    eval_map: Mapping[str, Any] | None = None,
    splits: SplitAssignment | None = None,
) -> dict[str, Any]:
    """Summarize Stage 2 U5 risk zones, guard safety, and optional per-zone accuracy."""
    items: list[dict[str, Any]] = []
    for index, record in enumerate(routed_records):
        if not isinstance(record, Mapping):
            raise ValueError(f"Routed record at index {index} must be an object")
        raw_sample_id = record.get("sample_id")
        if raw_sample_id is None or isinstance(raw_sample_id, bool) or not str(raw_sample_id).strip():
            raise ValueError(f"Routed record at index {index} is missing sample_id")
        sample_id = str(raw_sample_id).strip()
        routing = record.get("stage2_routing")
        if not isinstance(routing, Mapping):
            raise ValueError(f"Routed record {sample_id} is missing stage2_routing")
        zone = str(routing.get("risk_zone") or "").strip()
        if zone not in U5_ZONE_ORDER:
            raise ValueError(f"Routed record {sample_id} has invalid risk_zone {zone!r}")
        visual_input = _u5_visual_input(record, sample_id)
        items.append(
            {
                "record": record,
                "sample_id": sample_id,
                "zone": zone,
                "visual_input": visual_input,
                "subcategory": str(record.get("subcategory") or "").strip().lower(),
                "data_quality_flag": str(record.get("data_quality_flag") or "").strip(),
                "routing": routing,
            }
        )

    zone_counter = Counter(item["zone"] for item in items)
    zone_counts = {zone: int(zone_counter.get(zone, 0)) for zone in U5_ZONE_ORDER}

    v0_violations: list[str] = []
    chart_violations: list[str] = []
    for item in items:
        routing = item["routing"]
        action_source = str(routing.get("action_source") or "").strip()
        vcd_invoked = bool(routing.get("vcd_invoked"))
        pa2_invoked = bool(routing.get("pa2_invoked"))
        if item["visual_input"] == 0 and (
            item["zone"] != "GUARD_UNTOUCHED"
            or vcd_invoked
            or pa2_invoked
            or (action_source and action_source != "guard_passthrough")
        ):
            v0_violations.append(item["sample_id"])
        if item["subcategory"] == "chart":
            tier = str(routing.get("ocr_evidence_tier") or "").strip()
            if (
                pa2_invoked
                or action_source in _U5_CHART_FORBIDDEN_ACTION_SOURCES
                or tier in {"structural_positive", "entity_positive"}
            ):
                chart_violations.append(item["sample_id"])

    safety = {
        "v0_rows": sum(1 for item in items if item["visual_input"] == 0),
        "v0_non_guard_violations": len(v0_violations),
        "v0_violation_samples": v0_violations,
        "chart_rows": sum(1 for item in items if item["subcategory"] == "chart"),
        "chart_ocr_or_pa2_violations": len(chart_violations),
        "chart_violation_samples": chart_violations,
    }
    safety["passed"] = not v0_violations and not chart_violations

    mode = "detection_only" if eval_map is None else "evaluation"
    accuracy: dict[str, Any] | None = None
    is_monotonic: bool | None = None
    excluded_counts: dict[str, int] | None = None

    if eval_map is not None:
        scopes = ["overall"]
        if splits is not None:
            scopes.extend(["dev", "test"])
        counters: dict[str, dict[str, dict[str, int]]] = {
            scope: {
                zone: {"count": 0, "scored": 0, "correct": 0}
                for zone in U5_ZONE_ORDER
            }
            for scope in scopes
        }
        excluded: Counter[str] = Counter()

        for item in items:
            record = item["record"]
            record_scopes = ["overall"]
            if splits is not None:
                split_name = splits.split_for_sample(item["sample_id"])
                if split_name is None:
                    for group_key in ("group_id", "pair_key", "figure_key"):
                        group_value = record.get(group_key)
                        if (
                            group_value is not None
                            and not isinstance(group_value, bool)
                            and str(group_value).strip()
                        ):
                            split_name = splits.split_for_group(str(group_value).strip())
                            if split_name is not None:
                                break
                if split_name in {"dev", "test"}:
                    record_scopes.append(split_name)

            if item["visual_input"] in {1, 2}:
                for scope in record_scopes:
                    counters[scope][item["zone"]]["count"] += 1

            eligible = True
            if item["visual_input"] == 0:
                excluded["v0"] += 1
                eligible = False
            if item["data_quality_flag"] == "source_label_conflict":
                excluded["source_label_conflict"] += 1
                eligible = False
            status = str(record.get("status") or "").strip()
            if status != "completed":
                excluded["technical_or_format_error"] += 1
                eligible = False
            decision = _u5_normalize_binary(item["routing"].get("verified_decision"))
            if decision not in {"yes", "no"}:
                excluded["unparsed_decision"] += 1
                eligible = False
            if not eligible:
                continue
            ground_truth = _u5_ground_truth(eval_map, item["sample_id"])
            correct = decision == ground_truth
            for scope in record_scopes:
                cell = counters[scope][item["zone"]]
                cell["scored"] += 1
                if correct:
                    cell["correct"] += 1

        accuracy = {}
        for scope in scopes:
            scope_accuracy: dict[str, dict[str, Any]] = {}
            for zone in U5_ZONE_ORDER:
                cell = counters[scope][zone]
                scope_accuracy[zone] = {
                    "count": cell["count"],
                    "scored": cell["scored"],
                    "correct": cell["correct"],
                    "accuracy": (
                        cell["correct"] / cell["scored"] if cell["scored"] else None
                    ),
                }
            accuracy[scope] = scope_accuracy

        overall = accuracy["overall"]
        green_values = [
            overall[zone]["accuracy"]
            for zone in ("GREEN_VERIFIED", "GREEN_AUTO_ACCEPT")
            if overall[zone]["accuracy"] is not None
        ]
        yellow = overall["YELLOW_MITIGATE"]["accuracy"]
        red = overall["RED_NEEDS_REVIEW"]["accuracy"]
        if green_values and yellow is not None and red is not None:
            is_monotonic = min(green_values) >= yellow >= red
        excluded_counts = dict(sorted(excluded.items()))

    return {
        "schema_version": U5_SUMMARY_SCHEMA_VERSION,
        "mode": mode,
        "total_records": len(items),
        "zone_order": list(U5_ZONE_ORDER),
        "zone_counts": zone_counts,
        "safety": safety,
        "accuracy": accuracy,
        "excluded_record_counts": excluded_counts,
        "is_monotonic_green_ge_yellow_ge_red": is_monotonic,
    }


def _format_u5_accuracy(value: float | None, correct: int, scored: int) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}% ({correct}/{scored})"


def _render_u5_risk_zone_summary_markdown(report: Mapping[str, Any]) -> str:
    mode_label = (
        "detection_only (0% ground truth)"
        if report["mode"] == "detection_only"
        else "evaluation (ground truth provided)"
    )
    lines = [
        "# U5 Risk Zone Summary",
        "",
        f"- Mode: **{mode_label}**",
        f"- Total routed records: **{report['total_records']}**",
        "",
        "## Zone distribution",
        "",
        "| Risk zone | Records |",
        "|---|---:|",
    ]
    for zone in U5_ZONE_ORDER:
        lines.append(f"| `{zone}` | {report['zone_counts'][zone]} |")

    safety = report["safety"]
    lines.extend(
        [
            "",
            "## Safety checks",
            "",
            "| Check | Rows | Violations |",
            "|---|---:|---:|",
            "| `v=0` must stay `GUARD_UNTOUCHED` | "
            f"{safety['v0_rows']} | {safety['v0_non_guard_violations']} |",
            "| `chart` must not use OCR/PA-2 | "
            f"{safety['chart_rows']} | {safety['chart_ocr_or_pa2_violations']} |",
            "",
            "- Safety checks passed: **{}**".format(
                "yes" if safety["passed"] else "no"
            ),
        ]
    )

    accuracy = report.get("accuracy")
    if accuracy is None:
        lines.extend(
            [
                "",
                "Accuracy is not computed in detection-only mode (0% ground truth).",
            ]
        )
    else:
        scopes = ["overall"] + [name for name in ("dev", "test") if name in accuracy]
        lines.extend(
            [
                "",
                "## Per-zone visual accuracy (excluding `source_label_conflict`)",
                "",
                "| Risk zone | " + " | ".join(scopes) + " |",
                "|---|" + "---|" * len(scopes),
            ]
        )
        for zone in U5_ZONE_ORDER:
            cells = []
            for scope in scopes:
                cell = accuracy[scope][zone]
                cells.append(
                    _format_u5_accuracy(
                        cell["accuracy"], cell["correct"], cell["scored"]
                    )
                )
            lines.append(f"| `{zone}` | " + " | ".join(cells) + " |")
        monotonic = report.get("is_monotonic_green_ge_yellow_ge_red")
        lines.extend(
            [
                "",
                "- Monotonicity (`GREEN >= YELLOW >= RED`): **{}**".format(
                    "not enough data"
                    if monotonic is None
                    else ("yes" if monotonic else "no")
                ),
            ]
        )
        excluded = report.get("excluded_record_counts") or {}
        if excluded:
            lines.append(
                "- Excluded from accuracy: "
                + ", ".join(f"`{key}`={value}" for key, value in excluded.items())
            )
    lines.append("")
    return "\n".join(lines)


def export_u5_risk_zone_summary(
    routed_path: Path,
    output_dir: Path,
    *,
    dataset_path: Path | None = None,
    splits_path: Path | None = None,
) -> dict[str, Any]:
    """Read routed Stage 2 JSONL and write U5 risk-zone JSON/Markdown summaries."""
    if splits_path is not None and dataset_path is None:
        raise ValueError("--splits requires --dataset")
    output_dir = Path(output_dir)
    json_path = output_dir / U5_SUMMARY_JSON_NAME
    markdown_path = output_dir / U5_SUMMARY_MD_NAME
    repo_root = Path(__file__).resolve().parents[2]
    artifacts_root = repo_root / "artifacts"
    resolved_output_dir = output_dir.resolve()
    if resolved_output_dir.is_relative_to(repo_root) and not resolved_output_dir.is_relative_to(
        artifacts_root
    ):
        raise ValueError("U5 summary output must be outside Git or under artifacts/")

    input_paths = [Path(routed_path)]
    eval_map: Mapping[str, Any] | None = None
    splits: SplitAssignment | None = None
    if dataset_path is not None:
        from worker.datasets.hallusionbench import HallusionBenchDatasetAdapter

        input_paths.append(Path(dataset_path))
        eval_map = HallusionBenchDatasetAdapter().load_evaluation_map(Path(dataset_path))
    if splits_path is not None:
        input_paths.append(Path(splits_path))
        splits = load_splits_json(Path(splits_path))
    guard_distinct_paths(input_paths, [json_path, markdown_path])

    records = read_jsonl(Path(routed_path))
    report = summarize_u5_risk_zones(records, eval_map=eval_map, splits=splits)
    markdown = _render_u5_risk_zone_summary_markdown(report)
    return {
        "report": report,
        "json": atomic_write_json(json_path, report),
        "markdown": atomic_write_text(markdown_path, markdown),
    }


def _parse_mitigation_review_spec(spec: str) -> tuple[str, Path]:
    """Parse LABEL=PATH or infer the reviewer from manual_mitigation_check_<label>.csv."""
    raw = spec.strip()
    if not raw:
        raise ValueError("--review must not be empty")
    path = Path(raw)
    if "=" in raw:
        label, _, raw_path = raw.partition("=")
        label = label.strip()
        raw_path = raw_path.strip()
        if _MITIGATION_REVIEWER_LABEL_RE.fullmatch(label) is not None:
            if not raw_path:
                raise ValueError(
                    "--review must be LABEL=PATH or manual_mitigation_check_<label>.csv"
                )
            return label, Path(raw_path)

    prefix = "manual_mitigation_check_"
    stem = path.stem
    label = stem[len(prefix) :] if stem.startswith(prefix) else stem
    if not label or label == "manual_mitigation_check" or (
        _MITIGATION_REVIEWER_LABEL_RE.fullmatch(label) is None
    ):
        raise ValueError(
            f"Cannot infer reviewer label from --review path {path}; "
            "use --review LABEL=PATH or manual_mitigation_check_<label>.csv"
        )
    return label, path


def _parse_model_dir_spec(spec: str) -> tuple[str, Path]:
    raw = spec.strip()
    if not raw:
        raise ValueError("--model-dir must not be empty")
    if "=" in raw:
        label, _, raw_path = raw.partition("=")
        label = label.strip()
        raw_path = raw_path.strip()
        if not label or not raw_path:
            raise ValueError(
                f"--model-dir must be LABEL=PATH with non-empty label and path: {spec!r}"
            )
        return label, Path(raw_path)
    path = Path(raw)
    return (path.resolve().name or path.name), path


def main(argv: Sequence[str] | None = None) -> None:
    """Export/review/score packs, summarize mitigation checks, or compare models."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    export_parser = subparsers.add_parser("export")
    export_parser.add_argument("--baseline", type=Path, required=True)
    export_parser.add_argument("--predictions", type=Path, required=True)
    export_parser.add_argument("--output-dir", type=Path, required=True)
    export_parser.add_argument("--target", type=int, default=70)
    export_parser.add_argument("--minimum", type=int, default=50)
    export_parser.add_argument("--maximum", type=int, default=80)
    export_parser.add_argument("--seed", type=int, default=42)

    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--review-a", type=Path, required=True)
    compare_parser.add_argument("--review-b", type=Path, required=True)
    compare_parser.add_argument("--output-dir", type=Path, required=True)

    score_parser = subparsers.add_parser("score")
    score_parser.add_argument("--final-review", type=Path, required=True)
    score_parser.add_argument("--predictions", type=Path, required=True)
    score_parser.add_argument("--output-dir", type=Path, required=True)

    comparison_parser = subparsers.add_parser("compare-models")
    comparison_parser.add_argument(
        "--model-dir",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Model result directory; repeat for each model (label defaults to directory name).",
    )
    comparison_parser.add_argument("--output-json", type=Path, required=True)
    comparison_parser.add_argument("--output-md", type=Path, required=True)

    mitigation_parser = subparsers.add_parser("summarize-mitigation-check")
    mitigation_parser.add_argument(
        "--review",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Completed manual mitigation CSV; repeat once per reviewer.",
    )
    mitigation_parser.add_argument("--output-dir", type=Path, required=True)

    u5_parser = subparsers.add_parser("summarize-u5-risk-zones")
    u5_parser.add_argument("--routed", type=Path, required=True)
    u5_parser.add_argument("--output-dir", type=Path, required=True)
    u5_parser.add_argument("--dataset", type=Path, default=None)
    u5_parser.add_argument("--splits", type=Path, default=None)

    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            csv_name, jsonl_name, report_name = _review_file_names(args.target)
            guard_distinct_paths(
                [args.baseline, args.predictions],
                [
                    args.output_dir / csv_name,
                    args.output_dir / jsonl_name,
                    args.output_dir / report_name,
                ],
            )
            build_review_pack(
                read_jsonl(args.baseline),
                read_jsonl(args.predictions),
                args.output_dir,
                target=args.target,
                minimum=args.minimum,
                maximum=args.maximum,
                seed=args.seed,
            )
        elif args.command == "compare":
            if Path(args.review_a).resolve() == Path(args.review_b).resolve():
                raise ValueError("--review-a and --review-b must be different files")
            guard_distinct_paths(
                [args.review_a, args.review_b],
                [
                    args.output_dir / AGREEMENT_REPORT_NAME,
                    args.output_dir / DISAGREEMENTS_NAME,
                ],
            )
            compare_reviewers(args.review_a, args.review_b, args.output_dir)
        elif args.command == "score":
            guard_distinct_paths(
                [args.final_review, args.predictions],
                [
                    args.output_dir / SCORE_REPORT_NAME,
                    args.output_dir / EXAMPLES_JSON_NAME,
                    args.output_dir / EXAMPLES_MD_NAME,
                ],
            )
            score_against_gold(
                args.final_review,
                read_jsonl(args.predictions),
                args.output_dir,
            )
        elif args.command == "summarize-mitigation-check":
            reviews = [_parse_mitigation_review_spec(spec) for spec in args.review]
            summarize_mitigation_checks(reviews, args.output_dir)
        elif args.command == "summarize-u5-risk-zones":
            export_u5_risk_zone_summary(
                args.routed,
                args.output_dir,
                dataset_path=args.dataset,
                splits_path=args.splits,
            )
        else:
            model_dirs = [_parse_model_dir_spec(spec) for spec in args.model_dir]
            export_model_comparison(model_dirs, args.output_json, args.output_md)
    except (HallusionSchemaError, OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
