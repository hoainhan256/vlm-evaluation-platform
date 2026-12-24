"""Detector D2: visual-sensitivity signals from original, gray, and swapped-image P(Yes)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import argparse
from pathlib import Path
from typing import Any

from .auroc import evaluate_binary_scores, find_youden_threshold
from .schemas import (
    HallusionSchemaError,
    atomic_write_json,
    guard_distinct_paths,
    read_jsonl,
    validate_contract_a_record,
    validate_contract_b_record,
    validate_contract_c_record,
    write_jsonl,
)
from .splits import SplitAssignment, load_splits_json
from .tier1 import analyze_record

SCORE_NAMES = (
    "score_gray",
    "score_swap",
    "score_comb",
    "score_conf_weighted",
)
_SIGNAL_FIELDS = (
    "conf_orig",
    "delta_p_gray",
    "delta_p_swap",
    "delta_margin_gray",
    "delta_margin_swap",
    *SCORE_NAMES,
)


def _empty_result(record: Mapping[str, Any], reasons: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "run_id": record["run_id"],
        "sample_id": record["sample_id"],
        "visual_input": record["visual_input"],
        "available": False,
        "unavailable_reasons": reasons,
    }
    for field in _SIGNAL_FIELDS:
        result[field] = None
    return result


def compute_d2_signals(
    record_a: Mapping[str, Any],
    record_b: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Compute D2 features without ground truth; unavailable controls yield null signals."""
    baseline = validate_contract_a_record(record_a)
    reasons: list[str] = []
    tier1 = analyze_record(baseline)
    if not tier1["eligible"]:
        reasons.append("baseline_excluded")

    perturb: dict[str, Any] | None = None
    if record_b is None:
        reasons.append("missing_perturb_record")
    else:
        perturb = validate_contract_b_record(record_b)
        if perturb["run_id"] != baseline["run_id"]:
            reasons.append("run_id_mismatch")
        elif perturb["status"] != "completed":
            reasons.append("perturb_failed")

    if reasons:
        return _empty_result(baseline, reasons)

    assert perturb is not None
    original_probs = baseline["yes_no_probs"]
    if original_probs is None:
        return _empty_result(baseline, ["missing_yes_no_probs"])
    gray = perturb["gray"]
    swap = perturb["swap"]
    try:
        p_orig = float(original_probs["p_yes"])
        p_gray = float(gray["p_yes"])
        p_swap = float(swap["p_yes"])
        margin_orig = float(original_probs["margin"])
        margin_gray = float(gray["margin"])
        margin_swap = float(swap["margin"])
    except (KeyError, TypeError, ValueError):
        return _empty_result(baseline, ["missing_perturb_probabilities"])

    delta_p_gray = abs(p_orig - p_gray)
    delta_p_swap = abs(p_orig - p_swap)
    delta_margin_gray = abs(margin_orig - margin_gray)
    delta_margin_swap = abs(margin_orig - margin_swap)
    mean_delta = (delta_p_gray + delta_p_swap) / 2.0
    conf_orig = max(p_orig, 1.0 - p_orig)

    return {
        "run_id": baseline["run_id"],
        "sample_id": baseline["sample_id"],
        "visual_input": baseline["visual_input"],
        "available": True,
        "unavailable_reasons": [],
        "conf_orig": round(conf_orig, 6),
        "delta_p_gray": round(delta_p_gray, 6),
        "delta_p_swap": round(delta_p_swap, 6),
        "delta_margin_gray": round(delta_margin_gray, 6),
        "delta_margin_swap": round(delta_margin_swap, 6),
        "score_gray": round(1.0 - delta_p_gray, 6),
        "score_swap": round(1.0 - delta_p_swap, 6),
        "score_comb": round(1.0 - mean_delta, 6),
        "score_conf_weighted": round(conf_orig * (1.0 - mean_delta), 6),
    }


def detect_d2(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build D2 signals for every visual (v=1/v=2) Contract A row in input order."""
    perturb_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for record in records_b:
        validated = validate_contract_b_record(record)
        key = (validated["run_id"], validated["sample_id"])
        if key in perturb_by_key:
            raise ValueError(f"Duplicate Contract B sample in D2 input: {key}")
        perturb_by_key[key] = validated

    results: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for record in records_a:
        validated = validate_contract_a_record(record)
        key = (validated["run_id"], validated["sample_id"])
        if key in seen:
            raise ValueError(f"Duplicate Contract A sample in D2 input: {key}")
        seen.add(key)
        if validated["visual_input"] not in {1, 2}:
            continue
        results.append(compute_d2_signals(validated, perturb_by_key.get(key)))
    return results


def _metric_block(rows: Sequence[Mapping[str, Any]], label_key: str) -> dict[str, Any]:
    labels = [int(row[label_key]) for row in rows]
    counts = {"total": len(labels), "positive": sum(labels)}
    scores = {
        name: evaluate_binary_scores(labels, [float(row[name]) for row in rows])
        for name in SCORE_NAMES
    }
    return {"counts": counts, "scores": scores}


def _cut_report(
    rows: Sequence[Mapping[str, Any]],
    *,
    label_key: str,
) -> dict[str, Any]:
    by_split = {
        "dev": [row for row in rows if row["split"] == "dev"],
        "test": [row for row in rows if row["split"] == "test"],
        "overall": list(rows),
    }
    report = {name: _metric_block(partition, label_key) for name, partition in by_split.items()}
    dev_labels = [int(row[label_key]) for row in by_split["dev"]]
    report["thresholds"] = {
        name: find_youden_threshold(dev_labels, [float(row[name]) for row in by_split["dev"]])
        for name in SCORE_NAMES
    }
    return report


def evaluate_d2(
    signals: Sequence[Mapping[str, Any]],
    records_c: Sequence[Mapping[str, Any]],
    split_assignment: SplitAssignment,
) -> dict[str, Any]:
    """Evaluate D2 against Contract C while keeping ground truth out of detect_d2."""
    causes: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records_c:
        validated = validate_contract_c_record(record)
        key = (validated["run_id"], validated["sample_id"])
        if key in causes:
            raise ValueError(f"Duplicate Contract C sample in D2 evaluation: {key}")
        causes[key] = validated

    excluded_counts = {
        "technical_error": 0,
        "format_violation": 0,
        "dataset_issue": 0,
        "incomplete_control_pair": 0,
        "missing_cause_label": 0,
        "unavailable_signal": 0,
    }
    eligible: list[dict[str, Any]] = []
    for signal in signals:
        key = (signal["run_id"], signal["sample_id"])
        cause = causes.get(key)
        if cause is None:
            excluded_counts["missing_cause_label"] += 1
            continue
        excluded = False
        if cause["is_technical_error"]:
            excluded_counts["technical_error"] += 1
            excluded = True
        if cause["is_format_violation"]:
            excluded_counts["format_violation"] += 1
            excluded = True
        if cause["data_quality_flag"] is not None:
            excluded_counts["dataset_issue"] += 1
            excluded = True
        if cause["incomplete_control_pair"]:
            excluded_counts["incomplete_control_pair"] += 1
            excluded = True
        if excluded:
            continue
        if not signal["available"]:
            excluded_counts["unavailable_signal"] += 1
            continue
        split = split_assignment.split_for_sample(signal["sample_id"])
        if split is None:
            raise ValueError(f"Missing split assignment for sample_id {signal['sample_id']}")
        eligible.append({**signal, **cause, "split": split})

    all_strict = [{**row, "label": int(row["is_lh_strict"])} for row in eligible]
    all_inclusive = [{**row, "label": int(row["is_lh_inclusive"])} for row in eligible]
    wrong = [row for row in eligible if row["is_correct"] is False]
    wrong_strict = [
        {**row, "label": int(row["cause"] == "LH")}
        for row in wrong
        if row["cause"] in {"LH", "VI"}
    ]
    wrong_inclusive = [
        {**row, "label": int(row["cause"] in {"LH", "Mix"})}
        for row in wrong
        if row["cause"] in {"LH", "VI", "Mix"}
    ]

    return {
        "excluded_counts": excluded_counts,
        "cuts": {
            "lh_vs_non_lh": {
                "strict": _cut_report(all_strict, label_key="label"),
                "inclusive": _cut_report(all_inclusive, label_key="label"),
            },
            "lh_vs_vi": {
                "strict": _cut_report(wrong_strict, label_key="label"),
                "inclusive": _cut_report(wrong_inclusive, label_key="label"),
            },
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Run D2 detection and optionally evaluate it against Contract C and locked splits."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--perturb", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--causes", type=Path)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--evaluation-output", type=Path)
    args = parser.parse_args(argv)
    evaluation_args = (args.causes, args.splits, args.evaluation_output)
    if any(value is None for value in evaluation_args) and not all(
        value is None for value in evaluation_args
    ):
        parser.error("--causes, --splits, and --evaluation-output must be provided together")
    try:
        guard_distinct_paths(
            [args.baseline, args.perturb, args.causes, args.splits],
            [args.output, args.evaluation_output],
        )
        records_a = read_jsonl(args.baseline, validator=validate_contract_a_record)
        records_b = read_jsonl(args.perturb, validator=validate_contract_b_record)
        signals = detect_d2(records_a, records_b)
        write_jsonl(args.output, signals)
        if args.causes is not None:
            records_c = read_jsonl(args.causes, validator=validate_contract_c_record)
            atomic_write_json(
                args.evaluation_output,
                evaluate_d2(signals, records_c, load_splits_json(args.splits)),
            )
    except (HallusionSchemaError, OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
