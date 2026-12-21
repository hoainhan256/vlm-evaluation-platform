"""Official HallusionBench Figure 3 decision tree (get_eval_all + get_eval_pair_all) -> Contract C."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from worker.datasets.hallusionbench import HallusionBenchDatasetAdapter, KUROSHIO_CONFLICT_FLAG
from .schemas import (
    HallusionSchemaError,
    read_jsonl,
    validate_contract_a_record,
    validate_contract_c_record,
    validate_contract_d_record,
    write_jsonl,
)
from .splits import SplitAssignment, canonical_group_id, load_splits_json

_VALID_CAUSE_LABELS = ("Correct", "LH", "VI", "Mix")


def parse_yes_no(raw_text: Any) -> str | None:
    """Deterministic Yes/No parser matching worker.evaluators.hallusionbench.parse_yes_no."""
    if raw_text is None:
        return None
    text = str(raw_text).strip().lower()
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


def _normalize_gt(val: Any, sample_id: str) -> str:
    if hasattr(val, "reference"):
        val = getattr(val, "reference")
    elif isinstance(val, Mapping):
        matched: Any = None
        for key in ("gt_answer", "reference", "reference_answer", "ground_truth", "label"):
            candidate = val.get(key)
            if candidate is not None and not isinstance(candidate, bool) and str(candidate).strip():
                matched = candidate
                break
        val = matched
    if val is None or isinstance(val, bool):
        raise ValueError(f"Missing ground-truth answer for sample {sample_id}")
    text = str(val).strip().lower()
    if text in {"1", "yes"}:
        return "yes"
    if text in {"0", "no"}:
        return "no"
    raise ValueError(f"Invalid HallusionBench ground-truth {val!r} for sample {sample_id}")


def _extract_figure_id(record: Mapping[str, Any]) -> str | None:
    raw = record.get("figure_id")
    if raw is not None and not isinstance(raw, bool) and str(raw).strip():
        return str(raw).strip()
    fig_key = record.get("figure_key")
    if isinstance(fig_key, str) and "-" in fig_key:
        return fig_key.rsplit("-", 1)[-1].strip() or None
    return None


def _eval_all_cause(category: str, visual_input: int | None, figure_id: str | None, is_correct: bool) -> str:
    if is_correct:
        return "Correct"
    if category == "VD":
        if visual_input == 1:
            return "VI"
        if visual_input == 2:
            return "Mix"
        return "VI" if figure_id == "0" else "Mix"
    # VS
    if visual_input == 0:
        return "LH"
    return "Mix"


def _control_sort_key(item: dict[str, Any]) -> tuple[int, str, str]:
    fig = item["figure_id"]
    rank = 0 if fig == "0" else (1 if fig is not None else 2)
    return (rank, fig or "", item["sample_id"])


def _select_control(pair_items: Sequence[dict[str, Any]], category: str) -> dict[str, Any] | None:
    if category == "VS":
        v0 = [item for item in pair_items if item["visual_input"] == 0]
        if not v0:
            return None
        v0.sort(key=_control_sort_key)
        return v0[0]
    # VD: control is visual_input == 1, prioritizing figure_id == "0", then lexicographically smallest figure_id
    v1 = [item for item in pair_items if item["visual_input"] == 1]
    if not v1:
        return None
    v1.sort(key=_control_sort_key)
    return v1[0]


def _group_acc_metrics(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(items)
    acc = sum(bool(row["is_correct"]) for row in items) / total if total else 0.0
    figures: dict[str, list[bool]] = defaultdict(list)
    pairs: dict[str, list[bool]] = defaultdict(list)
    for row in items:
        if row.get("figure_key") is not None:
            figures[str(row["figure_key"])].append(bool(row["is_correct"]))
        if row.get("pair_key") is not None:
            pairs[str(row["pair_key"])].append(bool(row["is_correct"]))
    complete_pairs = [outcomes for outcomes in pairs.values() if len(outcomes) >= 2]
    return {
        "aAcc": round(acc, 6),
        "fAcc": round(sum(all(o) for o in figures.values()) / len(figures), 6) if figures else 0.0,
        "qAcc": round(sum(all(o) for o in complete_pairs) / len(complete_pairs), 6) if complete_pairs else 0.0,
        "counts": {
            "scored_questions": total,
            "scored_figures": len(figures),
            "scored_complete_pairs": len(complete_pairs),
            "incomplete_pairs_skipped": len(pairs) - len(complete_pairs),
        },
    }


def _count_and_rate(records: Sequence[Mapping[str, Any]], key: str) -> tuple[dict[str, int], dict[str, float]]:
    counts = {label: 0 for label in _VALID_CAUSE_LABELS}
    for row in records:
        val = row.get(key)
        if val in counts:
            counts[val] += 1
    denom = sum(counts.values())
    rates = {label: round(counts[label] / denom, 6) if denom else 0.0 for label in _VALID_CAUSE_LABELS}
    return counts, rates


def _slice_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    completed = [r for r in records if not r["is_technical_error"]]
    clean_metric_rows = [
        r for r in completed
        if not r["is_format_violation"] and r.get("data_quality_flag") != KUROSHIO_CONFLICT_FLAG
    ]
    valid_format = [r for r in completed if not r["is_format_violation"]]
    clean_cause_rows = [
        r for r in valid_format
        if r.get("data_quality_flag") != KUROSHIO_CONFLICT_FLAG and not r["incomplete_control_pair"]
    ]
    cause_counts_all, cause_rates_all = _count_and_rate(valid_format, "cause")
    cause_counts_clean, cause_rates_clean = _count_and_rate(clean_cause_rows, "cause")
    eval_all_counts, eval_all_rates = _count_and_rate(valid_format, "eval_all_cause")

    seen_pairs: dict[str, str] = {}
    for r in records:
        pk = r.get("pair_key")
        if pk is not None and pk not in seen_pairs:
            seen_pairs[str(pk)] = str(r["pair_cause"])
    pair_level_counts = {
        label: sum(v == label for v in seen_pairs.values())
        for label in ("Correct", "LH", "VI", "Mix", "incomplete", "error")
    }

    return {
        "total_records": len(records),
        "metrics": _group_acc_metrics(completed),
        "clean_metrics": _group_acc_metrics(clean_metric_rows),
        "cause_counts_all": cause_counts_all,
        "cause_rates_all": cause_rates_all,
        "cause_counts_clean": cause_counts_clean,
        "cause_rates_clean": cause_rates_clean,
        "eval_all_counts": eval_all_counts,
        "eval_all_rates": eval_all_rates,
        "pair_level_counts": pair_level_counts,
        "excluded_counts": {
            "technical_error": sum(bool(r["is_technical_error"]) for r in records),
            "format_violation": sum(bool(r["is_format_violation"]) for r in records),
            "incomplete_control_pair": sum(bool(r["incomplete_control_pair"]) for r in records),
            "source_label_conflict": sum(
                r.get("data_quality_flag") == KUROSHIO_CONFLICT_FLAG for r in records
            ),
        },
    }


def compute_decision_tree_summary(cause_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute overall and stratified diagnostic summaries from Contract C records."""
    base = _slice_summary(cause_records)

    def breakdown(field: str, transform=str) -> dict[str, Any]:
        keys = sorted({transform(r[field]) for r in cause_records if r.get(field) is not None and str(r.get(field)) != ""})
        return {
            key: _slice_summary([r for r in cause_records if r.get(field) is not None and transform(r[field]) == key])
            for key in keys
        }

    base["by_category"] = breakdown("category")
    base["by_subcategory"] = breakdown("subcategory")
    base["by_visual_input"] = breakdown("visual_input")
    base["by_difficulty"] = breakdown("difficulty")
    base["by_split"] = breakdown("split")
    return base


def _classify_prepared(
    prepared: list[dict[str, Any]],
    *,
    validate_strict: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in prepared:
        by_pair[item["pair_key"]].append(item)

    # First pass: classify each sample via Figure 3 decision tree
    for pair_key, pair_items in by_pair.items():
        cats = {item["category"] for item in pair_items}
        if len(cats) != 1:
            raise ValueError(f"Mixed categories {sorted(cats)} in pair_key {pair_key!r}")
        cat = next(iter(cats))
        control = _select_control(pair_items, cat)
        control_valid = (
            control is not None
            and not control["is_technical_error"]
            and not control["is_format_violation"]
            and control["gt_answer"] is not None
        )

        for item in pair_items:
            item["control_sample_id"] = control["sample_id"] if control is not None else None
            item["control_is_correct"] = control["is_correct"] if control_valid else None
            item["incomplete_control_pair"] = False

            if item["is_technical_error"]:
                item["eval_all_cause"] = "technical_error"
                item["cause"] = "technical_error"
                continue
            if item["is_format_violation"]:
                item["eval_all_cause"] = "format_violation"
                item["cause"] = "format_violation"
                continue

            item["eval_all_cause"] = _eval_all_cause(
                item["category"], item["visual_input"], item["figure_id"], bool(item["is_correct"])
            )
            if item["is_correct"]:
                item["cause"] = "Correct"
                continue

            # Wrong valid Yes/No prediction -> Figure 3 branching
            if item["category"] == "VS":
                if item["visual_input"] == 0:
                    item["cause"] = "LH"
                elif not control_valid:
                    item["incomplete_control_pair"] = True
                    item["cause"] = "Mix"
                elif control["is_correct"]:
                    if item["gt_answer"] != control["gt_answer"]:
                        item["cause"] = "LH"
                    else:
                        item["cause"] = "VI"
                else:
                    item["cause"] = "Mix"
            else:
                # VD
                if control is not None and item["sample_id"] == control["sample_id"]:
                    item["cause"] = "VI"
                elif not control_valid:
                    item["incomplete_control_pair"] = True
                    item["cause"] = "Mix"
                elif not control["is_correct"]:
                    item["cause"] = "VI"
                else:
                    if item["gt_answer"] != control["gt_answer"]:
                        item["cause"] = "Mix"
                    else:
                        item["cause"] = "VI"

    # Second pass: pair-level aggregation (pair_cause & pair_all_correct)
    for pair_key, pair_items in by_pair.items():
        if len(pair_items) < 2:
            pair_cause = "incomplete"
            pair_all_correct: bool | None = None
        else:
            has_tech = any(x["is_technical_error"] for x in pair_items)
            has_fmt = any(x["is_format_violation"] for x in pair_items)
            if has_tech:
                pair_cause = "error"
                pair_all_correct = None
            elif has_fmt:
                pair_cause = "error"
                pair_all_correct = False
            elif all(x["cause"] == "Correct" for x in pair_items):
                pair_cause = "Correct"
                pair_all_correct = True
            else:
                error_causes = {x["cause"] for x in pair_items if x["cause"] in {"LH", "VI", "Mix"}}
                if "Mix" in error_causes or ("LH" in error_causes and "VI" in error_causes):
                    pair_cause = "Mix"
                elif "LH" in error_causes:
                    pair_cause = "LH"
                else:
                    pair_cause = "VI"
                pair_all_correct = False

        for item in pair_items:
            item["pair_cause"] = pair_cause
            item["pair_all_correct"] = pair_all_correct

    cause_records: list[dict[str, Any]] = []
    for item in prepared:
        cause = item["cause"]
        rec: dict[str, Any] = {
            "run_id": item["run_id"],
            "sample_id": item["sample_id"],
            "pair_key": item["pair_key"],
            "figure_key": item["figure_key"],
            "group_id": item["group_id"],
            "set_id": item["set_id"],
            "category": item["category"],
            "subcategory": item["subcategory"],
            "visual_input": item["visual_input"],
            "difficulty": item["difficulty"],
            "split": item["split"],
            "status": item["status"],
            "gt_answer": item["gt_answer"],
            "parsed_pred": item["parsed_pred"],
            "is_correct": item["is_correct"],
            "is_technical_error": item["is_technical_error"],
            "is_format_violation": item["is_format_violation"],
            "data_quality_flag": item["data_quality_flag"],
            "incomplete_control_pair": item["incomplete_control_pair"],
            "control_sample_id": item["control_sample_id"],
            "control_is_correct": item["control_is_correct"],
            "eval_all_cause": item["eval_all_cause"],
            "cause": cause,
            "is_hallucination": cause in {"LH", "VI", "Mix"},
            "is_lh_strict": cause == "LH",
            "is_lh_inclusive": cause in {"LH", "Mix"},
            "pair_all_correct": item["pair_all_correct"],
            "pair_cause": item["pair_cause"],
        }
        if validate_strict:
            rec = validate_contract_c_record(rec)
        cause_records.append(rec)

    summary = compute_decision_tree_summary(cause_records)
    return cause_records, summary


def classify_contract_a(
    baseline_records: Sequence[Mapping[str, Any]],
    ground_truth_map: Mapping[str, Any],
    *,
    split_assignment: SplitAssignment | None = None,
    strict_contract_a: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply the official Figure 3 decision tree to Contract A (or D) records -> Contract C + summary."""
    seen: set[str] = set()
    prepared: list[dict[str, Any]] = []
    for raw in baseline_records:
        if strict_contract_a:
            rec = (
                validate_contract_d_record(raw)
                if raw.get("mode") == "vcd"
                else validate_contract_a_record(raw)
            )
        else:
            rec = dict(raw)
        sid = str(rec["sample_id"])
        if sid in seen:
            raise HallusionSchemaError(f"Duplicate sample_id in decision_tree input: {sid}")
        seen.add(sid)
        if sid not in ground_truth_map:
            raise ValueError(f"Missing ground_truth_map entry for sample_id {sid!r}")
        gt = _normalize_gt(ground_truth_map[sid], sid)
        status = rec["status"]
        is_tech = status != "completed"
        parsed = None if is_tech else parse_yes_no(rec.get("raw_response"))
        is_fmt = (not is_tech) and (parsed is None)
        is_correct = None if is_tech else (parsed == gt)
        group_id = canonical_group_id(rec)
        split_val = split_assignment.split_for_sample(sid) if split_assignment is not None else None
        if split_val is None and split_assignment is not None:
            split_val = split_assignment.split_for_group(group_id)
        prepared.append(
            {
                "run_id": rec["run_id"],
                "sample_id": sid,
                "pair_key": rec["pair_key"],
                "figure_key": rec["figure_key"],
                "figure_id": _extract_figure_id(rec),
                "group_id": group_id,
                "set_id": str(rec["set_id"]),
                "category": str(rec["category"]).upper(),
                "subcategory": str(rec.get("subcategory") or ""),
                "visual_input": int(rec["visual_input"]),
                "difficulty": rec.get("difficulty"),
                "split": split_val,
                "status": status,
                "gt_answer": gt,
                "parsed_pred": parsed,
                "is_correct": is_correct,
                "is_technical_error": is_tech,
                "is_format_violation": is_fmt,
                "data_quality_flag": rec.get("data_quality_flag"),
            }
        )
    return _classify_prepared(prepared, validate_strict=True)


def _first_non_none(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def summarize_rows_diagnostic(
    rows: Sequence[Mapping[str, Any]],
    *,
    split_assignment: SplitAssignment | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """Lenient decision-tree path for legacy B06 rows (returns None when required fields are absent)."""
    if not rows:
        return None
    prepared: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    has_required_diagnostic_fields = False
    for idx, row in enumerate(rows):
        sid = str(row.get("sample_id") or f"row-{idx}").strip()
        if sid in seen_ids:
            raise ValueError(f"Duplicate sample_id in diagnostic rows: {sid}")
        seen_ids.add(sid)
        raw_cat = str(row.get("category") or "").strip().upper()
        raw_vis = _first_non_none(row, "visual_input", "visual_input_raw")
        vis: int | None = None
        if isinstance(raw_vis, int) and not isinstance(raw_vis, bool):
            vis = raw_vis
        elif isinstance(raw_vis, str) and raw_vis.strip().isdigit():
            vis = int(raw_vis.strip())
        if raw_cat not in {"VD", "VS"} or vis not in {0, 1, 2}:
            continue
        has_required_diagnostic_fields = True

        raw_status_val = _first_non_none(row, "inference_status", "status")
        raw_status = str(raw_status_val if raw_status_val is not None else "COMPLETED").strip().upper()
        completed = raw_status in {"COMPLETED", "SUCCESS", "SUCCEEDED", "OK"}
        status = "completed" if completed else "failed"
        is_tech = not completed
        answer = _first_non_none(row, "raw_response", "model_answer", "prediction", "response")
        parsed = None if is_tech else parse_yes_no(answer)
        is_fmt = (not is_tech) and (parsed is None)

        ref_raw = _first_non_none(row, "gt_answer", "reference_answer", "reference")
        gt: str | None = None
        if ref_raw is not None:
            try:
                gt = _normalize_gt(ref_raw, sid)
            except ValueError:
                gt = None
        if not is_tech and gt is None:
            return None
        is_correct = None if is_tech else (parsed == gt)

        sub = str(row.get("subcategory") or "").strip()
        set_id = str(row.get("set_id") or "0").strip()
        pair_key = str(row.get("pair_key") or f"{raw_cat}-{sub}-{set_id}-{sid}").strip()
        fig_key_raw = row.get("figure_key")
        figure_key = str(fig_key_raw).strip() if (vis > 0 and fig_key_raw is not None and str(fig_key_raw).strip()) else None
        group_id = str(row.get("group_id") or (f"{raw_cat}-{sub}-{set_id}" if sub else f"{raw_cat}-{set_id}")).strip()
        split_val = split_assignment.split_for_sample(sid) if split_assignment is not None else None
        if split_val is None and split_assignment is not None:
            split_val = split_assignment.split_for_group(group_id)
        diff_raw = row.get("difficulty")
        difficulty = str(diff_raw).strip().lower() if isinstance(diff_raw, str) and diff_raw.strip() else None

        prepared.append(
            {
                "run_id": str(row.get("run_id") or "b06-rows"),
                "sample_id": sid,
                "pair_key": pair_key,
                "figure_key": figure_key,
                "figure_id": _extract_figure_id(row),
                "group_id": group_id,
                "set_id": set_id,
                "category": raw_cat,
                "subcategory": sub,
                "visual_input": vis,
                "difficulty": difficulty,
                "split": split_val,
                "status": status,
                "gt_answer": gt,
                "parsed_pred": parsed,
                "is_correct": is_correct,
                "is_technical_error": is_tech,
                "is_format_violation": is_fmt,
                "data_quality_flag": row.get("data_quality_flag"),
            }
        )

    if not has_required_diagnostic_fields or len(prepared) != len(rows):
        return None
    return _classify_prepared(prepared, validate_strict=False)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Path to Contract A JSONL")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to HallusionBench.json")
    parser.add_argument("--output", type=Path, required=True, help="Output path for Contract C JSONL")
    parser.add_argument("--splits", type=Path, default=None, help="Optional splits JSON file")
    parser.add_argument("--summary-out", type=Path, default=None, help="Optional summary JSON output")
    args = parser.parse_args(argv)

    records = read_jsonl(
        args.baseline,
        validator=lambda r: validate_contract_d_record(r) if r.get("mode") == "vcd" else validate_contract_a_record(r),
    )
    eval_map = HallusionBenchDatasetAdapter().load_evaluation_map(args.dataset)
    splits = load_splits_json(args.splits) if args.splits is not None else None
    cause_records, summary = classify_contract_a(records, eval_map, split_assignment=splits)
    write_jsonl(args.output, cause_records, validator=validate_contract_c_record)

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", newline="\n", dir=args.summary_out.parent,
                prefix=f".{args.summary_out.name}.", suffix=".tmp", delete=False,
            ) as handle:
                tmp_name = handle.name
                json.dump(summary, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, args.summary_out)
            tmp_name = None
        finally:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except FileNotFoundError:
                    pass


if __name__ == "__main__":
    main()
