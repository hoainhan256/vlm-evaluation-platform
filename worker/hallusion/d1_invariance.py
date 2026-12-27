"""Detector D1: answer invariance between original (v=1) and edited (v=2) images."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import argparse
from pathlib import Path
from typing import Any

from .schemas import (
    HallusionSchemaError,
    atomic_write_json,
    guard_distinct_paths,
    read_jsonl,
    validate_contract_a_record,
    validate_contract_c_record,
    write_jsonl,
)
from .tier1 import analyze_record

DETECTOR_ID = "hb-d1-edit-invariance"
MISSING_PAIR_REASON = "missing_valid_cross_image_pair"
EXCLUDED_COMPARISON_REASON = "excluded_comparison"
MISSING_CAUSE_REASON = "missing_cause_label"


def _figure_sort_key(record: Mapping[str, Any]) -> tuple[str, str]:
    return (str(record.get("figure_id") or ""), str(record["sample_id"]))


def _probability(record: Mapping[str, Any]) -> float | None:
    probs = record.get("yes_no_probs")
    if not isinstance(probs, Mapping):
        return None
    value = probs.get("p_yes")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _comparison(
    original: Mapping[str, Any],
    edited: Mapping[str, Any],
    original_tier1: Mapping[str, Any],
    edited_tier1: Mapping[str, Any],
) -> dict[str, Any]:
    same_answer = original_tier1["parsed_pred"] == edited_tier1["parsed_pred"]
    original_p = _probability(original)
    edited_p = _probability(edited)
    delta = None
    if original_p is not None and edited_p is not None:
        delta = round(abs(original_p - edited_p), 6)
    return {
        "sample_ids": [original["sample_id"], edited["sample_id"]],
        "figure_keys": [original["figure_key"], edited["figure_key"]],
        "predictions": [original_tier1["parsed_pred"], edited_tier1["parsed_pred"]],
        "delta_p_yes": delta,
        "verdict": "contradicted" if same_answer else "supported",
    }


def _evidence(result: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for comparison in result["comparisons"]:
        parts.append(
            "samples={sample_ids}; figures={figure_keys}; answers={predictions}; "
            "delta_p_yes={delta_p_yes}; verdict={verdict}".format(**comparison)
        )
    if not parts:
        parts.append("reasons={}".format(",".join(result["reasons"])))
    return " | ".join(parts)


def detect_d1(records_a: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compare every eligible v=1/v=2 cross-figure pair within each Contract A pair_key."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    tier1_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records_a:
        tier1 = analyze_record(record)
        key = (tier1["run_id"], tier1["sample_id"])
        if key in tier1_by_key:
            raise ValueError(f"Duplicate Contract A sample in D1 input: {key}")
        tier1_by_key[key] = tier1
        if record["visual_input"] in {1, 2}:
            groups[(str(record["run_id"]), str(record["pair_key"]))].append(dict(record))

    results: list[dict[str, Any]] = []
    for (run_id, pair_key), pair_records in sorted(groups.items()):
        originals = sorted(
            (record for record in pair_records if record["visual_input"] == 1),
            key=_figure_sort_key,
        )
        edited = sorted(
            (record for record in pair_records if record["visual_input"] == 2),
            key=_figure_sort_key,
        )
        comparisons: list[dict[str, Any]] = []
        excluded: list[dict[str, Any]] = []
        reasons: list[str] = []

        for original in originals:
            for candidate in edited:
                if original["figure_key"] == candidate["figure_key"]:
                    continue
                original_tier1 = tier1_by_key[(run_id, original["sample_id"])]
                edited_tier1 = tier1_by_key[(run_id, candidate["sample_id"])]
                if original_tier1["eligible"] and edited_tier1["eligible"]:
                    comparisons.append(
                        _comparison(original, candidate, original_tier1, edited_tier1)
                    )
                else:
                    excluded.append(
                        {
                            "sample_ids": [original["sample_id"], candidate["sample_id"]],
                            "figure_keys": [original["figure_key"], candidate["figure_key"]],
                            "exclusion_reasons": {
                                original["sample_id"]: original_tier1["exclusion_reasons"],
                                candidate["sample_id"]: edited_tier1["exclusion_reasons"],
                            },
                        }
                    )

        if excluded:
            reasons.append(EXCLUDED_COMPARISON_REASON)
        if not comparisons:
            reasons.append(MISSING_PAIR_REASON)
            verdict = "uncertain"
            invariant_flag: int | None = None
        elif any(item["verdict"] == "contradicted" for item in comparisons):
            verdict = "contradicted"
            invariant_flag = 1
        else:
            verdict = "supported"
            invariant_flag = 0

        result: dict[str, Any] = {
            "run_id": run_id,
            "pair_key": pair_key,
            "sample_ids": [record["sample_id"] for record in pair_records],
            "comparisons": comparisons,
            "excluded_comparisons": excluded,
            "verdict": verdict,
            "invariant_flag": invariant_flag,
            "reasons": reasons,
        }
        result["finding"] = {
            "detector_id": DETECTOR_ID,
            "claim": f"Original/edited answer pair is {verdict}.",
            "verdict": verdict,
            "evidence": _evidence(result),
        }
        results.append(result)
    return results


def d1_flags_by_sample(results: Sequence[Mapping[str, Any]]) -> dict[str, int | None]:
    """Aggregate pair verdicts to per-sample paired_audit features without fabricating zeros."""
    flags: dict[str, int | None] = {}
    for result in results:
        for sample_id in result["sample_ids"]:
            if sample_id in flags and flags[sample_id] != result["invariant_flag"]:
                raise ValueError(f"Conflicting D1 flags for sample_id {sample_id}")
            flags[sample_id] = result["invariant_flag"]
    return flags


def _metrics(counts: Mapping[str, int]) -> dict[str, float | None]:
    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall
        else None
    )
    return {"precision": precision, "recall": recall, "f1": f1}


def _empty_counts() -> dict[str, int]:
    return {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "excluded": 0}


def evaluate_d1(
    results: Sequence[Mapping[str, Any]],
    records_c: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate D1 against Contract C; ground truth is confined to this function."""
    causes: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records_c:
        validated = validate_contract_c_record(record)
        key = (validated["run_id"], validated["sample_id"])
        if key in causes:
            raise ValueError(f"Duplicate Contract C sample in D1 evaluation: {key}")
        causes[key] = validated

    pair_rows: list[dict[str, Any]] = []
    groups = {
        "gt_label_changed": _empty_counts(),
        "gt_label_preserved": _empty_counts(),
        "overall": _empty_counts(),
    }
    excluded_reasons: dict[str, int] = defaultdict(int)

    for result in results:
        visual_causes = [
            causes[(result["run_id"], sample_id)]
            for sample_id in result["sample_ids"]
            if (result["run_id"], sample_id) in causes
        ]
        gt_answers = {record["gt_answer"] for record in visual_causes}
        gt_label_changed: bool | None = None
        if len(gt_answers) > 1:
            gt_label_changed = True
        elif len(gt_answers) == 1 and any(
            record["visual_input"] in {1, 2} for record in visual_causes
        ):
            gt_label_changed = False

        row: dict[str, Any] = {
            "run_id": result["run_id"],
            "pair_key": result["pair_key"],
            "gt_label_changed": gt_label_changed,
            "pair_error": None,
            "outcome": "excluded",
            "reasons": [],
        }
        reasons: list[str] = []
        if len(visual_causes) != len(result["sample_ids"]):
            reasons.append(MISSING_CAUSE_REASON)
        if any(
            record["is_technical_error"]
            or record["is_format_violation"]
            or record["data_quality_flag"] is not None
            for record in visual_causes
        ):
            reasons.append("excluded_cause_label")
        pair_values = {record["pair_all_correct"] for record in visual_causes}
        if pair_values == {True}:
            row["pair_error"] = False
        elif pair_values == {False}:
            row["pair_error"] = True
        elif visual_causes:
            reasons.append("incomplete_or_error_pair")
        if result["verdict"] == "uncertain":
            reasons.append("uncertain_detector")
        if gt_label_changed is None:
            reasons.append("missing_gt_label_change")

        if reasons:
            row["reasons"] = reasons
            for reason in reasons:
                excluded_reasons[reason] += 1
            groups["overall"]["excluded"] += 1
            group_name = (
                "gt_label_changed"
                if gt_label_changed is True
                else "gt_label_preserved"
                if gt_label_changed is False
                else None
            )
            if group_name is not None:
                groups[group_name]["excluded"] += 1
            pair_rows.append(row)
            continue

        predicted_error = result["verdict"] == "contradicted"
        pair_error = bool(row["pair_error"])
        if predicted_error and pair_error:
            outcome = "true_positive"
            count_key = "tp"
        elif predicted_error and not pair_error:
            outcome = "false_positive"
            count_key = "fp"
        elif not predicted_error and pair_error:
            outcome = "false_negative"
            count_key = "fn"
        else:
            outcome = "true_negative"
            count_key = "tn"
        row["outcome"] = outcome
        group_name = "gt_label_changed" if gt_label_changed else "gt_label_preserved"
        groups[group_name][count_key] += 1
        groups["overall"][count_key] += 1
        pair_rows.append(row)

    return {
        "pairs": pair_rows,
        "groups": {
            name: {**counts, **_metrics(counts)} for name, counts in groups.items()
        },
        "excluded": {
            "uncertain_pairs": groups["overall"]["excluded"],
            "reasons": dict(sorted(excluded_reasons.items())),
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Run D1 detection and optionally evaluate it against Contract C."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--causes", type=Path)
    parser.add_argument("--evaluation-output", type=Path)
    args = parser.parse_args(argv)
    if (args.causes is None) != (args.evaluation_output is None):
        parser.error("--causes and --evaluation-output must be provided together")
    try:
        guard_distinct_paths(
            [args.baseline, args.causes],
            [args.output, args.evaluation_output],
        )
        records_a = read_jsonl(args.baseline, validator=validate_contract_a_record)
        results = detect_d1(records_a)
        write_jsonl(args.output, results)
        if args.causes is not None:
            records_c = read_jsonl(args.causes, validator=validate_contract_c_record)
            atomic_write_json(args.evaluation_output, evaluate_d1(results, records_c))
    except (HallusionSchemaError, OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
