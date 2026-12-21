"""Baseline vs VCD comparison report (qAcc/fAcc/aAcc and LH/VI/Mix deltas) for HallusionBench."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from worker.datasets.hallusionbench import HallusionBenchDatasetAdapter
from .decision_tree import classify_contract_a
from .schemas import (
    read_jsonl,
    validate_contract_a_record,
    validate_contract_d_record,
)
from .splits import SplitAssignment, load_splits_json


def _extract_overall_metrics(summary: Mapping[str, Any]) -> dict[str, float]:
    return {
        "qAcc": float(summary["metrics"]["qAcc"]),
        "fAcc": float(summary["metrics"]["fAcc"]),
        "aAcc": float(summary["metrics"]["aAcc"]),
        "clean_qAcc": float(summary["clean_metrics"]["qAcc"]),
        "clean_fAcc": float(summary["clean_metrics"]["fAcc"]),
        "clean_aAcc": float(summary["clean_metrics"]["aAcc"]),
    }


def _diff_dict(before: Mapping[str, float | int], after: Mapping[str, float | int]) -> dict[str, float | int]:
    out: dict[str, float | int] = {}
    for key in before:
        a, b = before[key], after[key]
        if isinstance(a, int) and isinstance(b, int):
            out[key] = b - a
        else:
            out[key] = round(float(b) - float(a), 6)
    return out


def _slice_compare(
    base_map: Mapping[str, Mapping[str, Any]],
    vcd_map: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    keys = sorted(set(base_map) | set(vcd_map))
    result: dict[str, Any] = {}
    for key in keys:
        b_slice = base_map.get(key)
        v_slice = vcd_map.get(key)
        if b_slice is None or v_slice is None:
            continue
        b_m = _extract_overall_metrics(b_slice)
        v_m = _extract_overall_metrics(v_slice)
        result[key] = {
            "baseline": b_m,
            "vcd": v_m,
            "delta": _diff_dict(b_m, v_m),
            "cause_counts_clean_baseline": dict(b_slice["cause_counts_clean"]),
            "cause_counts_clean_vcd": dict(v_slice["cause_counts_clean"]),
            "cause_counts_clean_delta": _diff_dict(b_slice["cause_counts_clean"], v_slice["cause_counts_clean"]),
        }
    return result


def build_vcd_comparison_report(
    baseline_records: Sequence[Mapping[str, Any]],
    vcd_records: Sequence[Mapping[str, Any]],
    ground_truth_map: Mapping[str, Any],
    *,
    split_assignment: SplitAssignment | None = None,
) -> dict[str, Any]:
    """Compare Baseline (Contract A) against VCD (Contract D) and enforce v=0 integrity."""
    base_list = [validate_contract_a_record(r) for r in baseline_records]
    vcd_list = [validate_contract_d_record(r) for r in vcd_records]
    if not base_list:
        raise ValueError("Cannot build VCD comparison report from empty baseline_records")

    base_by_id = {r["sample_id"]: r for r in base_list}
    vcd_by_id = {r["sample_id"]: r for r in vcd_list}
    if len(base_by_id) != len(base_list):
        raise ValueError("Duplicate sample_id in baseline_records")
    if len(vcd_by_id) != len(vcd_list):
        raise ValueError("Duplicate sample_id in vcd_records")
    if set(base_by_id) != set(vcd_by_id):
        missing_in_vcd = sorted(set(base_by_id) - set(vcd_by_id))
        extra_in_vcd = sorted(set(vcd_by_id) - set(base_by_id))
        raise ValueError(
            f"sample_id mismatch between baseline and VCD: missing_in_vcd={missing_in_vcd}, extra_in_vcd={extra_in_vcd}"
        )

    model_id = base_list[0]["model_id"]
    model_revision = base_list[0]["model_revision"]
    dataset_revision = base_list[0]["dataset_revision"]
    baseline_run_id = base_list[0]["run_id"]
    vcd_run_id = vcd_list[0]["run_id"]
    for rec in base_list:
        if rec["run_id"] != baseline_run_id:
            raise ValueError("baseline_records contain inconsistent run_id")
        if rec["model_id"] != model_id or rec["model_revision"] != model_revision:
            raise ValueError("baseline_records contain inconsistent model_id or model_revision")
        if rec["dataset_revision"] != dataset_revision:
            raise ValueError("baseline_records contain inconsistent dataset_revision")
    for rec in vcd_list:
        if rec["run_id"] != vcd_run_id:
            raise ValueError("vcd_records contain inconsistent run_id")
        if rec["model_id"] != model_id or rec["model_revision"] != model_revision:
            raise ValueError(
                f"model_id/model_revision mismatch between baseline ({model_id}@{model_revision}) "
                f"and VCD ({rec['model_id']}@{rec['model_revision']})"
            )
        if rec["dataset_revision"] != dataset_revision:
            raise ValueError(
                f"dataset_revision mismatch between baseline ({dataset_revision}) "
                f"and VCD ({rec['dataset_revision']})"
            )

    applied_count = 0
    skipped_v0_count = 0
    vcd_cfgs: list[dict[str, Any]] = []
    first_cfg = vcd_list[0]["vcd_config"]
    expected_hyper = (
        first_cfg["alpha"],
        first_cfg["beta"],
        first_cfg["noise_step"],
        first_cfg["schedule"],
        first_cfg["seed"],
    )
    for sid, b_rec in base_by_id.items():
        v_rec = vcd_by_id[sid]
        cfg = v_rec["vcd_config"]
        vcd_cfgs.append(cfg)
        actual_hyper = (cfg["alpha"], cfg["beta"], cfg["noise_step"], cfg["schedule"], cfg["seed"])
        if actual_hyper != expected_hyper:
            raise ValueError(
                f"Inconsistent vcd_config hyperparameters across VCD records at {sid}: "
                f"{actual_hyper} != {expected_hyper}"
            )
        for field in ("pair_key", "visual_input", "category", "subcategory", "difficulty", "figure_key", "set_id", "data_quality_flag"):
            if b_rec[field] != v_rec[field]:
                raise ValueError(
                    f"{field} mismatch between baseline ({b_rec[field]!r}) and VCD ({v_rec[field]!r}) for {sid}"
                )
        if b_rec["visual_input"] == 0:
            if cfg["applied"]:
                raise ValueError(f"VCD must not be applied to v=0 sample {sid}")
            if v_rec["status"] != b_rec["status"] or v_rec["raw_response"] != b_rec["raw_response"]:
                raise ValueError(
                    f"v=0 sample {sid} raw_response/status differs from baseline; VCD must preserve v=0 untouched"
                )
            skipped_v0_count += 1
        elif cfg["applied"]:
            applied_count += 1

    base_causes, base_summary = classify_contract_a(
        base_list, ground_truth_map, split_assignment=split_assignment, strict_contract_a=False
    )
    vcd_causes, vcd_summary = classify_contract_a(
        vcd_list, ground_truth_map, split_assignment=split_assignment, strict_contract_a=False
    )

    base_c_by_id = {c["sample_id"]: c for c in base_causes}
    vcd_c_by_id = {c["sample_id"]: c for c in vcd_causes}

    q_trans = {"fixed_by_vcd": 0, "broken_by_vcd": 0, "both_correct": 0, "both_wrong": 0, "excluded": 0}
    for sid in base_c_by_id:
        bc, vc = base_c_by_id[sid], vcd_c_by_id[sid]
        if bc["is_technical_error"] or vc["is_technical_error"] or bc["is_format_violation"] or vc["is_format_violation"]:
            q_trans["excluded"] += 1
        elif bc["is_correct"] and vc["is_correct"]:
            q_trans["both_correct"] += 1
        elif (not bc["is_correct"]) and vc["is_correct"]:
            q_trans["fixed_by_vcd"] += 1
        elif bc["is_correct"] and (not vc["is_correct"]):
            q_trans["broken_by_vcd"] += 1
        else:
            q_trans["both_wrong"] += 1

    base_pairs: dict[str, tuple[str, bool | None]] = {}
    vcd_pairs: dict[str, tuple[str, bool | None]] = {}
    for c in base_causes:
        base_pairs.setdefault(c["pair_key"], (c["pair_cause"], c["pair_all_correct"]))
    for c in vcd_causes:
        vcd_pairs.setdefault(c["pair_key"], (c["pair_cause"], c["pair_all_correct"]))

    p_trans = {"fixed_by_vcd": 0, "broken_by_vcd": 0, "both_correct": 0, "both_wrong": 0, "incomplete_or_error": 0}
    for pk in base_pairs:
        b_cause, bp = base_pairs[pk]
        v_cause, vp = vcd_pairs[pk]
        if b_cause in {"incomplete", "error"} or v_cause in {"incomplete", "error"} or bp is None or vp is None:
            p_trans["incomplete_or_error"] += 1
        elif bp and vp:
            p_trans["both_correct"] += 1
        elif (not bp) and vp:
            p_trans["fixed_by_vcd"] += 1
        elif bp and (not vp):
            p_trans["broken_by_vcd"] += 1
        else:
            p_trans["both_wrong"] += 1

    base_overall = _extract_overall_metrics(base_summary)
    vcd_overall = _extract_overall_metrics(vcd_summary)
    sample_cfg = vcd_cfgs[0]

    base_cause_all_ext = {
        **base_summary["cause_counts_all"],
        "technical_error": base_summary["excluded_counts"]["technical_error"],
        "format_violation": base_summary["excluded_counts"]["format_violation"],
    }
    vcd_cause_all_ext = {
        **vcd_summary["cause_counts_all"],
        "technical_error": vcd_summary["excluded_counts"]["technical_error"],
        "format_violation": vcd_summary["excluded_counts"]["format_violation"],
    }

    return {
        "schema_version": "1.0",
        "model": {"id": model_id, "revision": model_revision},
        "baseline_run_id": base_list[0]["run_id"],
        "vcd_run_id": vcd_list[0]["run_id"],
        "vcd_config_summary": {
            "alpha": sample_cfg["alpha"],
            "beta": sample_cfg["beta"],
            "noise_step": sample_cfg["noise_step"],
            "schedule": sample_cfg["schedule"],
            "seed": sample_cfg["seed"],
            "applied_count": applied_count,
            "skipped_v0_count": skipped_v0_count,
        },
        "overall": {
            "baseline": base_overall,
            "vcd": vcd_overall,
            "delta": _diff_dict(base_overall, vcd_overall),
        },
        "causes": {
            "baseline_counts_all": base_cause_all_ext,
            "vcd_counts_all": vcd_cause_all_ext,
            "delta_counts_all": _diff_dict(base_cause_all_ext, vcd_cause_all_ext),
            "baseline_counts_clean": dict(base_summary["cause_counts_clean"]),
            "vcd_counts_clean": dict(vcd_summary["cause_counts_clean"]),
            "delta_counts_clean": _diff_dict(
                base_summary["cause_counts_clean"], vcd_summary["cause_counts_clean"]
            ),
            "baseline_rates_clean": dict(base_summary["cause_rates_clean"]),
            "vcd_rates_clean": dict(vcd_summary["cause_rates_clean"]),
            "delta_rates_clean": _diff_dict(
                base_summary["cause_rates_clean"], vcd_summary["cause_rates_clean"]
            ),
        },
        "transitions": {
            "question": q_trans,
            "pair": p_trans,
        },
        "by_category": _slice_compare(base_summary["by_category"], vcd_summary["by_category"]),
        "by_subcategory": _slice_compare(base_summary["by_subcategory"], vcd_summary["by_subcategory"]),
        "by_visual_input": _slice_compare(base_summary["by_visual_input"], vcd_summary["by_visual_input"]),
        "by_difficulty": _slice_compare(base_summary["by_difficulty"], vcd_summary["by_difficulty"]),
        "by_split": _slice_compare(base_summary["by_split"], vcd_summary["by_split"]),
    }


def format_vcd_report_markdown(report: Mapping[str, Any]) -> str:
    """Format a concise Vietnamese/English Markdown summary table putting qAcc first."""
    model = report["model"]
    cfg = report["vcd_config_summary"]
    ov = report["overall"]
    causes = report["causes"]
    qt = report["transitions"]["question"]
    pt = report["transitions"]["pair"]

    def pct(val: float) -> str:
        return f"{val * 100:.2f}%"

    def dpct(val: float) -> str:
        sign = "+" if val >= 0 else ""
        return f"{sign}{val * 100:.2f} pp"

    lines = [
        f"# VCD Comparison Report — {model['id']}",
        "",
        f"- **Model revision:** `{model['revision']}`",
        f"- **VCD config:** `schedule={cfg['schedule']}`, `alpha={cfg['alpha']}`, `beta={cfg['beta']}`, "
        f"`noise_step={cfg['noise_step']}`, `seed={cfg['seed']}` "
        f"(applied on `{cfg['applied_count']}` visual samples, skipped `{cfg['skipped_v0_count']}` `v=0` samples)",
        "",
        "## 1. Overall Accuracy (qAcc / fAcc / aAcc)",
        "",
        "| Metric | Baseline | VCD | Delta |",
        "|---|---:|---:|---:|",
    ]
    for metric in ("qAcc", "fAcc", "aAcc", "clean_qAcc", "clean_fAcc", "clean_aAcc"):
        lines.append(
            f"| `{metric}` | {pct(ov['baseline'][metric])} | {pct(ov['vcd'][metric])} | {dpct(ov['delta'][metric])} |"
        )

    lines.extend([
        "",
        "## 2. Diagnostic Causes (Clean Denominator)",
        "",
        "| Cause | Baseline | VCD | Delta (count) | Delta (rate) |",
        "|---|---:|---:|---:|---:|",
    ])
    for label in ("Correct", "LH", "VI", "Mix"):
        bc = causes["baseline_counts_clean"][label]
        vc = causes["vcd_counts_clean"][label]
        dc = causes["delta_counts_clean"][label]
        dr = causes["delta_rates_clean"][label]
        sign = "+" if dc >= 0 else ""
        lines.append(f"| `{label}` | {bc} | {vc} | {sign}{dc} | {dpct(dr)} |")

    lines.extend([
        "",
        "## 3. Transitions",
        "",
        f"- **Question level:** fixed={qt['fixed_by_vcd']}, broken={qt['broken_by_vcd']}, "
        f"both_correct={qt['both_correct']}, both_wrong={qt['both_wrong']}, excluded={qt['excluded']}",
        f"- **Pair level (qAcc):** fixed={pt['fixed_by_vcd']}, broken={pt['broken_by_vcd']}, "
        f"both_correct={pt['both_correct']}, both_wrong={pt['both_wrong']}, incomplete_or_error={pt['incomplete_or_error']}",
        "",
        "## 4. Breakdown by Category & Subcategory",
        "",
        "| Group | Baseline qAcc | VCD qAcc | Delta qAcc | Baseline aAcc | VCD aAcc |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    sections = [("Category", report["by_category"]), ("Subcategory", report["by_subcategory"])]
    if report.get("by_split"):
        sections.append(("Split", report["by_split"]))
    for section_name, section in sections:
        for key, item in sorted(section.items()):
            lines.append(
                f"| {section_name}: `{key}` | {pct(item['baseline']['qAcc'])} | {pct(item['vcd']['qAcc'])} | "
                f"{dpct(item['delta']['qAcc'])} | {pct(item['baseline']['aAcc'])} | {pct(item['vcd']['aAcc'])} |"
            )

    return "\n".join(lines) + "\n"


def _atomic_write_text(path: Path, text: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=target.parent,
            prefix=f".{target.name}.", suffix=".tmp", delete=False,
        ) as handle:
            tmp_name = handle.name
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
        tmp_name = None
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass
    return target


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline Contract A JSONL")
    parser.add_argument("--vcd", type=Path, required=True, help="VCD Contract D JSONL")
    parser.add_argument("--dataset", type=Path, required=True, help="HallusionBench.json")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON report path")
    parser.add_argument("--markdown-out", type=Path, default=None, help="Optional Markdown summary path")
    parser.add_argument("--splits", type=Path, default=None, help="Optional splits JSON file")
    args = parser.parse_args(argv)

    base = read_jsonl(args.baseline, validator=validate_contract_a_record)
    vcd = read_jsonl(args.vcd, validator=validate_contract_d_record)
    eval_map = HallusionBenchDatasetAdapter().load_evaluation_map(args.dataset)
    splits = load_splits_json(args.splits) if args.splits is not None else None

    report = build_vcd_comparison_report(base, vcd, eval_map, split_assignment=splits)
    _atomic_write_text(args.output, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if args.markdown_out is not None:
        _atomic_write_text(args.markdown_out, format_vcd_report_markdown(report))


if __name__ == "__main__":
    main()
