from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from copy import deepcopy
import math
from pathlib import Path
import re
import statistics
from typing import Any

from worker.datasets.base import DatasetAdapterError
from worker.datasets.hallusionbench import HallusionBenchDatasetAdapter
from worker.evaluators.hallusionbench import parse_yes_no
from .decision_tree import classify_contract_a
from .schemas import (
    FORBIDDEN_INFERENCE_KEYS,
    HallusionSchemaError,
    _assert_finite_numbers,
    _assert_no_forbidden_keys,
    atomic_write_json,
    atomic_write_text,
    guard_distinct_paths,
    read_jsonl,
    validate_pa2_record,
    write_jsonl,
)
from .splits import SplitAssignment, canonical_group_id, load_splits_json

try:
    from .ocr_check import classify_ocr_evidence_tier as _ocr_classify_tier
except ImportError:  # pragma: no cover - fallback until Task 2 is merged
    _ocr_classify_tier = None

TAU_GRID: tuple[float, ...] = tuple(round(0.10 + 0.05 * i, 2) for i in range(17))
PARETO_BUDGETS: tuple[float, ...] = (0.25, 0.40, 0.50, 0.60, 1.00)

STAGE2_PRESETS: tuple[str, ...] = (
    "P08_C0_O_pos",
    "P10_C1_O_pos",
    "P13_Esel_O_pos",
    "P13_PA2_ocr_table",
)
STAGE3_PRESETS: tuple[str, ...] = (
    "S3_C1Bal_O_pos",
    "S3_FastVCD_PA2",
)
C1_BAL_REG_LAMBDA: float = 0.005
EB_KAPPA_PA2: float = 60.0
STAGE3_VCD_MARGIN_CLAMP: float = 8.0
STAGE3_LOW_PROB_MASS_MIN: float = 0.10
BIAS_GRID: tuple[float, ...] = tuple(round(-2.5 + 0.25 * i, 2) for i in range(25))
DELTA_GRID: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
U5_DEFAULT_GREEN_MIN: float = 1.5
U5_DEFAULT_YELLOW_MIN: float = 0.5
_U5_ZONE_ORDER: tuple[str, ...] = (
    "GREEN_VERIFIED",
    "GREEN_AUTO_ACCEPT",
    "YELLOW_MITIGATE",
    "RED_NEEDS_REVIEW",
    "GUARD_UNTOUCHED",
)
_EXPLICIT_OCR_TARGET_MARKERS: tuple[str, ...] = (
    "explicit entity ",
    "explicit target ",
    "explicit numeric target ",
)
_STRUCTURAL_OCR_COMPARISON_RE = re.compile(r"\s(?:>|<|==|=)\s")

_VALID_POLICIES = frozenset(
    {
        "baseline",
        "always_vcd",
        "prob_gated_vcd",
        "subcategory_dev",
        "hybrid_ocr_selective_vcd",
    }
)
_VALID_OCR_MODES = frozenset({"override", "warning_only"})
_VALID_OCR_SCOPES = frozenset({"table_only", "ocr_and_table"})


def _strip_forbidden_keys(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {
            key: _strip_forbidden_keys(value)
            for key, value in obj.items()
            if not (isinstance(key, str) and key.strip().lower() in FORBIDDEN_INFERENCE_KEYS)
        }
    if isinstance(obj, list):
        return [_strip_forbidden_keys(item) for item in obj]
    return deepcopy(obj)


def _index_by_sample_id(records: Sequence[Mapping[str, Any]], label: str) -> dict[str, Mapping[str, Any]]:
    indexed: dict[str, Mapping[str, Any]] = {}
    for rec in records:
        sid = rec.get("sample_id")
        if not isinstance(sid, str) or not sid.strip():
            raise HallusionSchemaError(f"{label} record missing non-empty sample_id")
        if sid in indexed:
            raise HallusionSchemaError(f"Duplicate sample_id in {label}: {sid}")
        indexed[sid] = rec
    return indexed


def _build_ground_truth_map(dataset_samples: Mapping[str, Any] | Sequence[Any]) -> dict[str, Any]:
    if isinstance(dataset_samples, Mapping):
        return dict(dataset_samples)
    gt_map: dict[str, Any] = {}
    for item in dataset_samples:
        if hasattr(item, "sample_id") and hasattr(item, "reference"):
            gt_map[str(item.sample_id)] = item.reference
            continue
        if not isinstance(item, Mapping):
            raise ValueError("Unsupported dataset_samples element type")
        sid = item.get("sample_id")
        if not isinstance(sid, str) or not sid.strip():
            cat = str(item.get("category", "")).strip()
            sub = str(item.get("subcategory", "")).strip()
            set_id = str(item.get("set_id", "")).strip()
            fig_id = str(item.get("figure_id", "")).strip()
            q_id = str(item.get("question_id", "")).strip()
            vis = item.get("visual_input")
            sid = f"hb-{cat}-{sub}-{set_id}-{fig_id}-{q_id}-v{vis}"
        for key in ("gt_answer", "reference", "reference_answer", "ground_truth", "label"):
            if key in item and item[key] is not None:
                gt_map[sid] = item[key]
                break
        else:
            raise ValueError(f"Missing ground-truth answer in dataset sample {sid!r}")
    return gt_map


def _split_for_record(record: Mapping[str, Any], splits: SplitAssignment) -> str | None:
    sid = str(record["sample_id"])
    val = splits.split_for_sample(sid)
    if val is not None:
        return val
    return splits.split_for_group(canonical_group_id(record))


def _allowed_ocr_subcategories(ocr_scope: str) -> frozenset[str]:
    if ocr_scope == "table_only":
        return frozenset({"table"})
    if ocr_scope == "ocr_and_table":
        return frozenset({"ocr", "table"})
    raise ValueError(f"Unsupported ocr_scope {ocr_scope!r}; expected one of {sorted(_VALID_OCR_SCOPES)}")


def _flip_yes_no_response(raw_response: Any) -> str:
    parsed = parse_yes_no(raw_response)
    if parsed == "yes":
        return "No"
    if parsed == "no":
        return "Yes"
    raise ValueError(f"Cannot flip non-binary response: {raw_response!r}")


def _validate_cross_record_identity(
    baseline_records: Sequence[Mapping[str, Any]],
    vcd_records: Sequence[Mapping[str, Any]],
    detector_predictions: Sequence[Mapping[str, Any]] | None = None,
    ocr_results: Sequence[Mapping[str, Any]] | None = None,
    *,
    expected_detector_mode: str | None = None,
) -> None:
    if not baseline_records:
        return
    base_by_id = _index_by_sample_id(baseline_records, "baseline_records")
    vcd_by_id = _index_by_sample_id(vcd_records, "vcd_records")
    if set(base_by_id) != set(vcd_by_id):
        raise ValueError("sample_id mismatch between baseline_records and vcd_records")

    first = baseline_records[0]
    model_id = first.get("model_id")
    model_revision = first.get("model_revision")
    dataset_revision = first.get("dataset_revision")
    base_run_id = first.get("run_id")

    for sid, b_rec in base_by_id.items():
        v_rec = vcd_by_id[sid]
        for h_key, expected in (
            ("model_id", model_id),
            ("model_revision", model_revision),
            ("dataset_revision", dataset_revision),
        ):
            if b_rec.get(h_key) != expected:
                raise ValueError(f"Inconsistent {h_key} in baseline_records at {sid}: {b_rec.get(h_key)!r} != {expected!r}")
            if v_rec.get(h_key) != expected:
                raise ValueError(
                    f"{h_key} mismatch between baseline ({expected!r}) and VCD ({v_rec.get(h_key)!r}) at {sid}"
                )
        for field in ("visual_input", "category", "subcategory", "pair_key"):
            if b_rec.get(field) != v_rec.get(field):
                raise ValueError(
                    f"{field} mismatch between baseline ({b_rec.get(field)!r}) and VCD ({v_rec.get(field)!r}) at {sid}"
                )

    if detector_predictions:
        for d_rec in detector_predictions:
            if expected_detector_mode is not None and d_rec.get("detector_mode") != expected_detector_mode:
                raise ValueError(
                    f"detector_mode mismatch at {d_rec.get('sample_id')!r}: "
                    f"got {d_rec.get('detector_mode')!r}, expected {expected_detector_mode!r}"
                )
            d_run = d_rec.get("run_id")
            if d_run is not None and base_run_id is not None and d_run != base_run_id:
                raise ValueError(
                    f"run_id mismatch between baseline ({base_run_id!r}) and detector ({d_run!r}) at {d_rec.get('sample_id')!r}"
                )
    if ocr_results:
        for o_rec in ocr_results:
            o_run = o_rec.get("run_id")
            if o_run is not None and base_run_id is not None and o_run != base_run_id:
                raise ValueError(
                    f"run_id mismatch between baseline ({base_run_id!r}) and OCR ({o_run!r}) at {o_rec.get('sample_id')!r}"
                )


def route_records(
    baseline_records: Sequence[Mapping[str, Any]],
    vcd_records: Sequence[Mapping[str, Any]],
    detector_predictions: Sequence[Mapping[str, Any]],
    ocr_results: Sequence[Mapping[str, Any]],
    *,
    policy: str,
    tau: float | None = None,
    allowed_subcategories: set[str] | frozenset[str] | None = None,
    ocr_mode: str = "override",
    ocr_scope: str = "ocr_and_table",
) -> list[dict[str, Any]]:
    if policy not in _VALID_POLICIES:
        raise ValueError(f"Unsupported routing policy {policy!r}; expected one of {sorted(_VALID_POLICIES)}")
    if ocr_mode not in _VALID_OCR_MODES:
        raise ValueError(f"Unsupported ocr_mode {ocr_mode!r}; expected one of {sorted(_VALID_OCR_MODES)}")
    ocr_subcats = _allowed_ocr_subcategories(ocr_scope)
    if policy in {"prob_gated_vcd", "hybrid_ocr_selective_vcd"}:
        if tau is None:
            raise ValueError(f"Policy {policy!r} requires a numeric tau threshold")
        tau_val = float(tau)
        if tau_val < 0.0 or tau_val > 1.0:
            raise ValueError(f"tau must be in [0.0, 1.0], got {tau!r}")
    else:
        tau_val = float(tau) if tau is not None else None

    _validate_cross_record_identity(baseline_records, vcd_records, detector_predictions, ocr_results)
    base_by_id = _index_by_sample_id(baseline_records, "baseline_records")
    vcd_by_id = _index_by_sample_id(vcd_records, "vcd_records")
    det_by_id = _index_by_sample_id(detector_predictions, "detector_predictions") if detector_predictions else {}
    ocr_by_id = _index_by_sample_id(ocr_results, "ocr_results") if ocr_results else {}

    routed: list[dict[str, Any]] = []
    for raw_base in baseline_records:
        base_clean = _strip_forbidden_keys(raw_base)
        sid = str(base_clean["sample_id"])
        vis = int(base_clean["visual_input"])
        sub = str(base_clean.get("subcategory") or "").strip().lower()
        status = str(base_clean.get("status") or "")
        parsed_base = parse_yes_no(base_clean.get("raw_response")) if status == "completed" else None

        # Invariant 1: Never invoke VCD/OCR on v=0, technical errors, or format violations.
        if vis == 0:
            base_clean["routing_decision"] = {
                "policy": policy,
                "selected_source": "baseline",
                "vcd_invoked": False,
                "reason_code": "v0_preserved",
                "ocr_warning": False,
                "tau": tau_val,
            }
            routed.append(base_clean)
            continue
        if status != "completed":
            base_clean["routing_decision"] = {
                "policy": policy,
                "selected_source": "baseline",
                "vcd_invoked": False,
                "reason_code": "technical_error",
                "ocr_warning": False,
                "tau": tau_val,
            }
            routed.append(base_clean)
            continue
        if parsed_base is None:
            base_clean["routing_decision"] = {
                "policy": policy,
                "selected_source": "baseline",
                "vcd_invoked": False,
                "reason_code": "format_violation",
                "ocr_warning": False,
                "tau": tau_val,
            }
            routed.append(base_clean)
            continue

        # Invariant 2: OCR strictly excludes chart and v=0, only fires on evaluated + contradicted.
        ocr_row = ocr_by_id.get(sid)
        ocr_contradicted = (
            sub != "chart"
            and sub in ocr_subcats
            and ocr_row is not None
            and ocr_row.get("status") == "evaluated"
            and ocr_row.get("verdict") == "contradicted"
        )
        ocr_warning = bool(ocr_contradicted)

        if policy == "hybrid_ocr_selective_vcd" and ocr_contradicted and ocr_mode == "override":
            out_rec = deepcopy(base_clean)
            out_rec["raw_response"] = _flip_yes_no_response(base_clean.get("raw_response"))
            # Builder Call #2: clear yes_no_probs on routed record without mutating baseline JSONL.
            out_rec["yes_no_probs"] = None
            out_rec["routing_decision"] = {
                "policy": policy,
                "selected_source": "ocr_override",
                "vcd_invoked": False,
                "reason_code": "ocr_contradicted_override",
                "ocr_warning": True,
                "tau": tau_val,
            }
            routed.append(out_rec)
            continue

        use_vcd = False
        reason_code = "baseline_default"
        if policy == "baseline":
            use_vcd = False
            reason_code = "baseline_only"
        elif policy == "always_vcd":
            use_vcd = True
            reason_code = "always_vcd"
        elif policy == "subcategory_dev":
            if allowed_subcategories is not None and sub in allowed_subcategories:
                use_vcd = True
                reason_code = "subcategory_dev_positive"
            else:
                use_vcd = False
                reason_code = "subcategory_filtered"
        else:
            # prob_gated_vcd or hybrid_ocr_selective_vcd (non-overridden visual sample)
            assert tau_val is not None
            if tau_val >= 1.0:
                use_vcd = False
                reason_code = "budget_fallback_baseline"
            elif allowed_subcategories is not None and sub not in allowed_subcategories:
                use_vcd = False
                reason_code = "subcategory_filtered"
            else:
                det_row = det_by_id.get(sid)
                p_hall = det_row.get("p_hallucination") if det_row is not None else None
                if p_hall is None:
                    use_vcd = False
                    reason_code = "prob_unavailable"
                elif float(p_hall) >= tau_val:
                    use_vcd = True
                    reason_code = "prob_above_tau"
                else:
                    use_vcd = False
                    reason_code = "prob_below_tau"

        if use_vcd:
            out_rec = _strip_forbidden_keys(vcd_by_id[sid])
            out_rec["routing_decision"] = {
                "policy": policy,
                "selected_source": "vcd",
                "vcd_invoked": True,
                "reason_code": reason_code,
                "ocr_warning": ocr_warning if policy == "hybrid_ocr_selective_vcd" else False,
                "tau": tau_val,
            }
            routed.append(out_rec)
        else:
            base_clean["routing_decision"] = {
                "policy": policy,
                "selected_source": "baseline",
                "vcd_invoked": False,
                "reason_code": (
                    "ocr_contradicted_warning_only"
                    if (policy == "hybrid_ocr_selective_vcd" and ocr_contradicted and ocr_mode == "warning_only")
                    else reason_code
                ),
                "ocr_warning": ocr_warning if policy == "hybrid_ocr_selective_vcd" else False,
                "tau": tau_val,
            }
            routed.append(base_clean)

    return routed


def _compute_transitions(
    base_causes: Sequence[Mapping[str, Any]],
    cand_causes: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    base_by_id = {c["sample_id"]: c for c in base_causes}
    cand_by_id = {c["sample_id"]: c for c in cand_causes}
    out = {"fixed": 0, "broken": 0, "both_correct": 0, "both_wrong": 0, "excluded": 0}
    for sid, bc in base_by_id.items():
        cc = cand_by_id[sid]
        if (
            bc["is_technical_error"]
            or cc["is_technical_error"]
            or bc["is_format_violation"]
            or cc["is_format_violation"]
        ):
            out["excluded"] += 1
        elif bc["is_correct"] and cc["is_correct"]:
            out["both_correct"] += 1
        elif (not bc["is_correct"]) and cc["is_correct"]:
            out["fixed"] += 1
        elif bc["is_correct"] and (not cc["is_correct"]):
            out["broken"] += 1
        else:
            out["both_wrong"] += 1
    return out


def _evaluate_routed_slice(
    routed_records: Sequence[Mapping[str, Any]],
    base_causes_slice: Sequence[Mapping[str, Any]],
    gt_map: Mapping[str, Any],
    splits: SplitAssignment,
) -> dict[str, Any]:
    if not routed_records:
        return {
            "total_records": 0,
            "visual_count": 0,
            "vcd_invoked_count": 0,
            "vcd_call_rate": 0.0,
            "vcd_compute_saved": 1.0,
            "ocr_override_count": 0,
            "ocr_warning_count": 0,
            "v0_vcd_invoked": 0,
            "chart_ocr_override": 0,
            "qAcc": 0.0,
            "fAcc": 0.0,
            "aAcc": 0.0,
            "clean_qAcc": 0.0,
            "clean_fAcc": 0.0,
            "clean_aAcc": 0.0,
            "fixed": 0,
            "broken": 0,
            "both_correct": 0,
            "both_wrong": 0,
            "excluded": 0,
            "cause_counts_clean": {"Correct": 0, "LH": 0, "VI": 0, "Mix": 0},
        }
    cand_causes, cand_summary = classify_contract_a(
        routed_records, gt_map, split_assignment=splits, strict_contract_a=False
    )
    trans = _compute_transitions(base_causes_slice, cand_causes)
    visual_rows = [r for r in routed_records if int(r["visual_input"]) > 0]
    vcd_invoked = sum(bool(r["routing_decision"]["vcd_invoked"]) for r in visual_rows)
    vcd_call_rate = round(vcd_invoked / len(visual_rows), 6) if visual_rows else 0.0
    vcd_compute_saved = round(max(0.0, 1.0 - vcd_call_rate), 6)
    ocr_override_count = sum(
        r["routing_decision"]["selected_source"] == "ocr_override" for r in routed_records
    )
    ocr_warning_count = sum(bool(r["routing_decision"].get("ocr_warning")) for r in routed_records)
    v0_vcd_invoked = sum(
        int(r["visual_input"]) == 0 and bool(r["routing_decision"]["vcd_invoked"])
        for r in routed_records
    )
    chart_ocr_override = sum(
        str(r.get("subcategory") or "").strip().lower() == "chart"
        and r["routing_decision"]["selected_source"] == "ocr_override"
        for r in routed_records
    )
    return {
        "total_records": len(routed_records),
        "visual_count": len(visual_rows),
        "vcd_invoked_count": vcd_invoked,
        "vcd_call_rate": vcd_call_rate,
        "vcd_compute_saved": vcd_compute_saved,
        "ocr_override_count": ocr_override_count,
        "ocr_warning_count": ocr_warning_count,
        "v0_vcd_invoked": v0_vcd_invoked,
        "chart_ocr_override": chart_ocr_override,
        "qAcc": round(float(cand_summary["metrics"]["qAcc"]), 6),
        "fAcc": round(float(cand_summary["metrics"]["fAcc"]), 6),
        "aAcc": round(float(cand_summary["metrics"]["aAcc"]), 6),
        "clean_qAcc": round(float(cand_summary["clean_metrics"]["qAcc"]), 6),
        "clean_fAcc": round(float(cand_summary["clean_metrics"]["fAcc"]), 6),
        "clean_aAcc": round(float(cand_summary["clean_metrics"]["aAcc"]), 6),
        "fixed": trans["fixed"],
        "broken": trans["broken"],
        "both_correct": trans["both_correct"],
        "both_wrong": trans["both_wrong"],
        "excluded": trans["excluded"],
        "cause_counts_clean": dict(cand_summary["cause_counts_clean"]),
    }


def select_tau_on_dev(
    baseline_records: Sequence[Mapping[str, Any]],
    vcd_records: Sequence[Mapping[str, Any]],
    detector_predictions: Sequence[Mapping[str, Any]],
    dataset_samples: Mapping[str, Any] | Sequence[Any],
    splits: SplitAssignment,
    *,
    max_vcd_call_rate: float = 0.60,
) -> dict[str, Any]:
    if max_vcd_call_rate < 0.0 or max_vcd_call_rate > 1.0:
        raise ValueError(f"max_vcd_call_rate must be in [0.0, 1.0], got {max_vcd_call_rate!r}")
    gt_map = _build_ground_truth_map(dataset_samples)
    vcd_by_id = _index_by_sample_id(vcd_records, "vcd_records")
    det_by_id = _index_by_sample_id(detector_predictions, "detector_predictions")

    dev_base = [r for r in baseline_records if _split_for_record(r, splits) == "dev"]
    dev_vcd = [vcd_by_id[str(r["sample_id"])] for r in dev_base]
    dev_det = [det_by_id[str(r["sample_id"])] for r in dev_base if str(r["sample_id"]) in det_by_id]
    if not dev_base:
        raise ValueError("Cannot select tau on empty dev split")

    base_causes_dev, base_summary_dev = classify_contract_a(
        dev_base, gt_map, split_assignment=splits, strict_contract_a=False
    )
    always_vcd_routed = route_records(dev_base, dev_vcd, dev_det, [], policy="always_vcd")
    _, vcd_summary_dev = classify_contract_a(
        always_vcd_routed, gt_map, split_assignment=splits, strict_contract_a=False
    )
    dev_positive_subcategories: list[str] = []
    for sub, base_slice in sorted(base_summary_dev.get("by_subcategory", {}).items()):
        vcd_slice = vcd_summary_dev.get("by_subcategory", {}).get(sub)
        if vcd_slice is None:
            continue
        if float(vcd_slice["metrics"]["qAcc"]) > float(base_slice["metrics"]["qAcc"]) + 1e-12:
            dev_positive_subcategories.append(sub)

    grid_results: list[dict[str, Any]] = []
    feasible: list[dict[str, Any]] = []
    for tau in TAU_GRID:
        routed_dev = route_records(
            dev_base, dev_vcd, dev_det, [], policy="prob_gated_vcd", tau=tau
        )
        ev = _evaluate_routed_slice(routed_dev, base_causes_dev, gt_map, splits)
        cand = {
            "tau": tau,
            "dev_qAcc": ev["qAcc"],
            "dev_clean_qAcc": ev["clean_qAcc"],
            "dev_fAcc": ev["fAcc"],
            "dev_aAcc": ev["aAcc"],
            "fixed_dev": ev["fixed"],
            "broken_dev": ev["broken"],
            "vcd_invoked_dev": ev["vcd_invoked_count"],
            "visual_dev_count": ev["visual_count"],
            "vcd_call_rate_dev": ev["vcd_call_rate"],
            "vcd_compute_saved_dev": ev["vcd_compute_saved"],
            "feasible": ev["vcd_call_rate"] <= max_vcd_call_rate + 1e-12,
        }
        grid_results.append(cand)
        if cand["feasible"]:
            feasible.append(cand)

    if feasible:
        # Builder Call #1: maximize dev_qAcc subject to budget; tie-break by lower broken_dev,
        # lower vcd_call_rate_dev, then higher tau.
        best = max(
            feasible,
            key=lambda c: (c["dev_qAcc"], -c["broken_dev"], -c["vcd_call_rate_dev"], c["tau"]),
        )
        return {
            "max_vcd_call_rate": max_vcd_call_rate,
            "selected_tau": best["tau"],
            "budget_fallback_applied": False,
            "dev_qAcc": best["dev_qAcc"],
            "dev_clean_qAcc": best["dev_clean_qAcc"],
            "fixed_dev": best["fixed_dev"],
            "broken_dev": best["broken_dev"],
            "vcd_invoked_dev": best["vcd_invoked_dev"],
            "visual_dev_count": best["visual_dev_count"],
            "vcd_call_rate_dev": best["vcd_call_rate_dev"],
            "vcd_compute_saved_dev": best["vcd_compute_saved_dev"],
            "dev_positive_subcategories": dev_positive_subcategories,
            "grid": grid_results,
        }

    # Deterministic fallback when no tau in TAU_GRID meets budget (Review Focus item 5).
    fallback_routed = route_records(
        dev_base, dev_vcd, dev_det, [], policy="prob_gated_vcd", tau=1.0
    )
    fb_ev = _evaluate_routed_slice(fallback_routed, base_causes_dev, gt_map, splits)
    return {
        "max_vcd_call_rate": max_vcd_call_rate,
        "selected_tau": 1.0,
        "budget_fallback_applied": True,
        "dev_qAcc": fb_ev["qAcc"],
        "dev_clean_qAcc": fb_ev["clean_qAcc"],
        "fixed_dev": fb_ev["fixed"],
        "broken_dev": fb_ev["broken"],
        "vcd_invoked_dev": fb_ev["vcd_invoked_count"],
        "visual_dev_count": fb_ev["visual_count"],
        "vcd_call_rate_dev": fb_ev["vcd_call_rate"],
        "vcd_compute_saved_dev": fb_ev["vcd_compute_saved"],
        "dev_positive_subcategories": dev_positive_subcategories,
        "grid": grid_results,
    }


def _evaluate_policy_all_splits(
    routed_records: Sequence[Mapping[str, Any]],
    base_causes_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    gt_map: Mapping[str, Any],
    splits: SplitAssignment,
) -> dict[str, Any]:
    dev_rows = [r for r in routed_records if _split_for_record(r, splits) == "dev"]
    test_rows = [r for r in routed_records if _split_for_record(r, splits) == "test"]
    return {
        "dev": _evaluate_routed_slice(dev_rows, base_causes_by_split["dev"], gt_map, splits),
        "test": _evaluate_routed_slice(test_rows, base_causes_by_split["test"], gt_map, splits),
        "overall": _evaluate_routed_slice(routed_records, base_causes_by_split["overall"], gt_map, splits),
    }


def build_selective_mitigation_report(
    baseline_records: Sequence[Mapping[str, Any]],
    vcd_records: Sequence[Mapping[str, Any]],
    detector_predictions: Sequence[Mapping[str, Any]],
    ocr_results: Sequence[Mapping[str, Any]],
    dataset_samples: Mapping[str, Any] | Sequence[Any],
    splits: SplitAssignment,
    *,
    detector_mode: str = "single_sample",
    max_vcd_call_rate: float = 0.60,
) -> dict[str, Any]:
    if not baseline_records:
        raise ValueError("Cannot build selective mitigation report from empty baseline_records")
    _validate_cross_record_identity(
        baseline_records,
        vcd_records,
        detector_predictions,
        ocr_results,
        expected_detector_mode=detector_mode,
    )
    gt_map = _build_ground_truth_map(dataset_samples)
    dev_base = [r for r in baseline_records if _split_for_record(r, splits) == "dev"]
    test_base = [r for r in baseline_records if _split_for_record(r, splits) == "test"]
    base_causes_overall, _ = classify_contract_a(
        baseline_records, gt_map, split_assignment=splits, strict_contract_a=False
    )
    base_causes_dev, _ = classify_contract_a(
        dev_base, gt_map, split_assignment=splits, strict_contract_a=False
    )
    base_causes_test, _ = classify_contract_a(
        test_base, gt_map, split_assignment=splits, strict_contract_a=False
    )
    base_causes_by_split = {
        "dev": base_causes_dev,
        "test": base_causes_test,
        "overall": base_causes_overall,
    }

    primary_sel = select_tau_on_dev(
        baseline_records,
        vcd_records,
        detector_predictions,
        gt_map,
        splits,
        max_vcd_call_rate=max_vcd_call_rate,
    )
    tau = float(primary_sel["selected_tau"])
    pos_subcats = set(primary_sel["dev_positive_subcategories"])

    policy_routed: dict[str, list[dict[str, Any]]] = {
        "baseline": route_records(
            baseline_records, vcd_records, detector_predictions, ocr_results, policy="baseline"
        ),
        "always_vcd": route_records(
            baseline_records, vcd_records, detector_predictions, ocr_results, policy="always_vcd"
        ),
        "prob_gated_vcd": route_records(
            baseline_records, vcd_records, detector_predictions, ocr_results,
            policy="prob_gated_vcd", tau=tau,
        ),
        "subcategory_dev_vcd": route_records(
            baseline_records, vcd_records, detector_predictions, ocr_results,
            policy="subcategory_dev", allowed_subcategories=pos_subcats,
        ),
        "hybrid_ocr_override_table_only": route_records(
            baseline_records, vcd_records, detector_predictions, ocr_results,
            policy="hybrid_ocr_selective_vcd", tau=tau, ocr_mode="override", ocr_scope="table_only",
        ),
        "hybrid_ocr_override_ocr_and_table": route_records(
            baseline_records, vcd_records, detector_predictions, ocr_results,
            policy="hybrid_ocr_selective_vcd", tau=tau, ocr_mode="override", ocr_scope="ocr_and_table",
        ),
        "hybrid_ocr_warning_only": route_records(
            baseline_records, vcd_records, detector_predictions, ocr_results,
            policy="hybrid_ocr_selective_vcd", tau=tau, ocr_mode="warning_only", ocr_scope="ocr_and_table",
        ),
    }

    policies_summary = {
        name: _evaluate_policy_all_splits(rows, base_causes_by_split, gt_map, splits)
        for name, rows in policy_routed.items()
    }

    pareto_budgets: list[dict[str, Any]] = []
    for budget in PARETO_BUDGETS:
        sel = select_tau_on_dev(
            baseline_records,
            vcd_records,
            detector_predictions,
            gt_map,
            splits,
            max_vcd_call_rate=budget,
        )
        b_tau = float(sel["selected_tau"])
        prob_rows = route_records(
            baseline_records, vcd_records, detector_predictions, ocr_results,
            policy="prob_gated_vcd", tau=b_tau,
        )
        hyb_rows = route_records(
            baseline_records, vcd_records, detector_predictions, ocr_results,
            policy="hybrid_ocr_selective_vcd", tau=b_tau, ocr_mode="override", ocr_scope="ocr_and_table",
        )
        pareto_budgets.append(
            {
                "max_vcd_call_rate": budget,
                "selected_tau": b_tau,
                "budget_fallback_applied": sel["budget_fallback_applied"],
                "prob_gated_vcd": _evaluate_policy_all_splits(prob_rows, base_causes_by_split, gt_map, splits),
                "hybrid_ocr_override_ocr_and_table": _evaluate_policy_all_splits(
                    hyb_rows, base_causes_by_split, gt_map, splits
                ),
            }
        )

    first = baseline_records[0]
    return {
        "schema_version": "1.0",
        "model": {
            "id": str(first.get("model_id", "")),
            "revision": str(first.get("model_revision", "")),
        },
        "baseline_run_id": str(first.get("run_id", "")),
        "vcd_run_id": str(vcd_records[0].get("run_id", "")),
        "detector_mode": detector_mode,
        "selection": {
            "max_vcd_call_rate": max_vcd_call_rate,
            "selected_tau": tau,
            "budget_fallback_applied": primary_sel["budget_fallback_applied"],
            "vcd_call_rate_dev": primary_sel["vcd_call_rate_dev"],
            "vcd_compute_saved_dev": primary_sel["vcd_compute_saved_dev"],
            "dev_qAcc": primary_sel["dev_qAcc"],
            "dev_positive_subcategories": primary_sel["dev_positive_subcategories"],
        },
        "policies": policies_summary,
        "pareto_budgets": pareto_budgets,
    }


def render_selective_mitigation_markdown(report: Mapping[str, Any]) -> str:
    model = report["model"]
    sel = report["selection"]

    def pct(val: float) -> str:
        return f"{val * 100:.2f}%"

    lines = [
        f"# Selective Mitigation Report — {model['id']} ({report['detector_mode']})",
        "",
        f"- **Model revision:** `{model['revision']}`",
        f"- **Dev-calibrated threshold (`budget <= {sel['max_vcd_call_rate']:.2f}`):** "
        f"`tau = {sel['selected_tau']:.2f}` (fallback={sel['budget_fallback_applied']}, "
        f"dev VCD call rate={pct(sel['vcd_call_rate_dev'])}, compute saved={pct(sel['vcd_compute_saved_dev'])})",
        f"- **Dev-positive VCD subcategories:** `{sel['dev_positive_subcategories']}`",
        "",
        "## 1. Frozen Test Split Policy Comparison",
        "",
        "| Policy | Test qAcc | Test fAcc | Test aAcc | Fixed | Broken | VCD Call Rate | Compute Saved | OCR Overrides |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in report["policies"].items():
        t = item["test"]
        lines.append(
            f"| `{name}` | {pct(t['qAcc'])} | {pct(t['fAcc'])} | {pct(t['aAcc'])} | "
            f"{t['fixed']} | {t['broken']} | {pct(t['vcd_call_rate'])} | "
            f"{pct(t['vcd_compute_saved'])} | {t['ocr_override_count']} |"
        )

    lines.extend([
        "",
        "## 2. Pareto Sweep (Accuracy vs Compute Saved on Frozen Test)",
        "",
        "| Budget | Selected tau | Fallback | Prob-Gated Test qAcc | Prob-Gated Saved | Hybrid OCR+VCD Test qAcc | Hybrid Saved |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ])
    for row in report["pareto_budgets"]:
        pt = row["prob_gated_vcd"]["test"]
        ht = row["hybrid_ocr_override_ocr_and_table"]["test"]
        lines.append(
            f"| `{row['max_vcd_call_rate']:.2f}` | `{row['selected_tau']:.2f}` | {row['budget_fallback_applied']} | "
            f"{pct(pt['qAcc'])} | {pct(pt['vcd_compute_saved'])} | "
            f"{pct(ht['qAcc'])} | {pct(ht['vcd_compute_saved'])} |"
        )

    return "\n".join(lines) + "\n"

def _fallback_classify_ocr_evidence_tier(
    ocr_row: Mapping[str, Any] | None,
    parsed_base: str | None,
) -> tuple[str, str | None, dict[str, Any] | None]:
    if not isinstance(ocr_row, Mapping) or parsed_base not in {"yes", "no"}:
        return ("none", None, None)
    sub = str(ocr_row.get("subcategory") or "").strip().lower()
    if sub not in {"ocr", "table"}:
        return ("none", None, None)
    vis_raw = ocr_row.get("visual_input")
    if isinstance(vis_raw, bool) or vis_raw not in {1, 2}:
        return ("none", None, None)
    if ocr_row.get("status") != "evaluated":
        return ("none", None, None)
    verdict = ocr_row.get("verdict")
    if verdict not in {"supported", "contradicted"}:
        return ("none", None, None)
    ev_lines = ocr_row.get("evidence_lines")
    if not isinstance(ev_lines, list) or not ev_lines:
        return ("none", None, None)

    inferred = parsed_base if verdict == "supported" else ("no" if parsed_base == "yes" else "yes")
    finding = ocr_row.get("finding")
    claim = str(finding.get("claim") or "") if isinstance(finding, Mapping) else ""
    claim_lower = claim.lower()
    if any(marker in claim_lower for marker in _EXPLICIT_OCR_TARGET_MARKERS):
        is_struct = False
    else:
        is_struct = (
            "numeric range" in claim_lower
            or "table row pair" in claim_lower
            or bool(_STRUCTURAL_OCR_COMPARISON_RE.search(claim_lower))
        )
    if is_struct:
        return (
            "structural_positive",
            inferred,
            {
                "ocr_verdict": verdict,
                "rule": "structural_numeric_table",
                "claim": claim[:180],
                "evidence_lines": [str(x) for x in ev_lines[:4]],
            },
        )
    if inferred == "yes":
        return (
            "entity_positive",
            "yes",
            {
                "ocr_verdict": verdict,
                "rule": "positive_presence",
                "claim": claim[:180],
                "evidence_lines": [str(x) for x in ev_lines[:4]],
            },
        )
    return ("negative_absence", None, None)


def _classify_ocr_tier(
    ocr_row: Mapping[str, Any] | None,
    parsed_base: str | None,
) -> tuple[str, str | None, dict[str, Any] | None]:
    if _ocr_classify_tier is not None:
        return _ocr_classify_tier(ocr_row, parsed_base)
    return _fallback_classify_ocr_evidence_tier(ocr_row, parsed_base)


def _normalize_gt_label(value: Any, sid: str) -> str:
    if hasattr(value, "reference"):
        value = value.reference
    elif isinstance(value, Mapping):
        for key in ("gt_answer", "reference", "reference_answer", "ground_truth", "label"):
            if key in value and value[key] is not None:
                value = value[key]
                break
    raw = str(value).strip().lower()
    if raw in {"1", "yes"}:
        return "yes"
    if raw in {"0", "no"}:
        return "no"
    raise ValueError(f"Invalid HallusionBench ground-truth label {value!r} for {sid}")


def _extract_finite_margin(record: Mapping[str, Any] | None) -> float | None:
    if not isinstance(record, Mapping):
        return None
    if record.get("status") != "completed":
        return None
    probs = record.get("yes_no_probs")
    if not isinstance(probs, Mapping):
        return None
    margin = probs.get("margin")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)):
        return None
    val = float(margin)
    return val if math.isfinite(val) else None


def _is_source_label_conflict(record: Mapping[str, Any]) -> bool:
    return str(record.get("data_quality_flag") or "").strip() == "source_label_conflict"


def _validate_stage2_inputs(
    baseline_records: Sequence[Mapping[str, Any]],
    *,
    vcd_records: Sequence[Mapping[str, Any]] | None = None,
    ocr_results: Sequence[Mapping[str, Any]] | None = None,
    pa2_records: Sequence[Mapping[str, Any]] | None = None,
    perturb_records: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[
    dict[str, Mapping[str, Any]],
    dict[str, Mapping[str, Any]],
    dict[str, Mapping[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, Mapping[str, Any]],
]:
    base_by_id = _index_by_sample_id(baseline_records, "baseline_records")
    if not baseline_records:
        return base_by_id, {}, {}, {}, {}

    first = baseline_records[0]
    model_id = first.get("model_id")
    model_revision = first.get("model_revision")
    dataset_revision = first.get("dataset_revision")
    base_run_id = first.get("run_id")

    for sid, b_rec in base_by_id.items():
        for h_key, expected in (
            ("model_id", model_id),
            ("model_revision", model_revision),
            ("dataset_revision", dataset_revision),
        ):
            if b_rec.get(h_key) != expected:
                raise ValueError(
                    f"Inconsistent {h_key} in baseline_records at {sid}: {b_rec.get(h_key)!r} != {expected!r}"
                )

    vcd_by_id: dict[str, Mapping[str, Any]] = {}
    if vcd_records:
        vcd_by_id = _index_by_sample_id(vcd_records, "vcd_records")
        unknown_vcd = sorted(set(vcd_by_id) - set(base_by_id))
        if unknown_vcd:
            raise ValueError(f"vcd_records contains unknown sample_id(s): {unknown_vcd[:5]}")
        for sid, v_rec in vcd_by_id.items():
            _assert_no_forbidden_keys(v_rec, f"vcd_records[{sid}]")
            _assert_finite_numbers(v_rec, f"vcd_records[{sid}]")
            b_rec = base_by_id[sid]
            for h_key, expected in (
                ("model_id", model_id),
                ("model_revision", model_revision),
                ("dataset_revision", dataset_revision),
            ):
                if v_rec.get(h_key) != expected:
                    raise ValueError(
                        f"{h_key} mismatch between baseline ({expected!r}) and VCD ({v_rec.get(h_key)!r}) at {sid}"
                    )
            for field in ("visual_input", "category", "subcategory", "pair_key"):
                if b_rec.get(field) != v_rec.get(field):
                    raise ValueError(
                        f"{field} mismatch between baseline ({b_rec.get(field)!r}) and VCD ({v_rec.get(field)!r}) at {sid}"
                    )

    ocr_by_id: dict[str, Mapping[str, Any]] = {}
    if ocr_results:
        ocr_by_id = _index_by_sample_id(ocr_results, "ocr_results")
        for sid, o_rec in ocr_by_id.items():
            o_run = o_rec.get("run_id")
            if o_run is not None and base_run_id is not None and o_run != base_run_id:
                raise ValueError(
                    f"run_id mismatch between baseline ({base_run_id!r}) and OCR ({o_run!r}) at {sid!r}"
                )

    pa2_by_id: dict[str, dict[str, Any]] = {}
    if pa2_records:
        raw_pa2_by_id = _index_by_sample_id(pa2_records, "pa2_records")
        unknown_pa2 = sorted(set(raw_pa2_by_id) - set(base_by_id))
        if unknown_pa2:
            raise ValueError(f"pa2_records contains unknown sample_id(s): {unknown_pa2[:5]}")
        expected_mid = str(model_id) if isinstance(model_id, str) and model_id.strip() else None
        for sid, p_rec in raw_pa2_by_id.items():
            validated = validate_pa2_record(p_rec, expected_model_id=expected_mid)
            b_rec = base_by_id[sid]
            if int(validated["visual_input"]) != int(b_rec["visual_input"]):
                raise ValueError(
                    f"visual_input mismatch between baseline and PA-2 at {sid}"
                )
            if str(validated["subcategory"]).strip().lower() != str(b_rec.get("subcategory") or "").strip().lower():
                raise ValueError(
                    f"subcategory mismatch between baseline and PA-2 at {sid}"
                )
            if validated.get("mode") == "pa2_ocr_grounded":
                for h_key, expected in (
                    ("model_revision", model_revision),
                    ("dataset_revision", dataset_revision),
                ):
                    if validated.get(h_key) != expected:
                        raise ValueError(
                            f"{h_key} mismatch between baseline ({expected!r}) and PA-2 ({validated.get(h_key)!r}) at {sid}"
                        )
                for field in ("category", "pair_key"):
                    if b_rec.get(field) != validated.get(field):
                        raise ValueError(
                            f"{field} mismatch between baseline ({b_rec.get(field)!r}) and PA-2 ({validated.get(field)!r}) at {sid}"
                        )
            pa2_by_id[sid] = validated

    perturb_by_id: dict[str, Mapping[str, Any]] = {}
    if perturb_records:
        perturb_by_id = _index_by_sample_id(perturb_records, "perturb_records")
        unknown_p = sorted(set(perturb_by_id) - set(base_by_id))
        if unknown_p:
            raise ValueError(f"perturb_records contains unknown sample_id(s): {unknown_p[:5]}")
        for sid, p_rec in perturb_by_id.items():
            _assert_no_forbidden_keys(p_rec, f"perturb_records[{sid}]")
            _assert_finite_numbers(p_rec, f"perturb_records[{sid}]")
            p_run = p_rec.get("run_id")
            if p_run is not None and base_run_id is not None and p_run != base_run_id:
                raise ValueError(
                    f"run_id mismatch between baseline ({base_run_id!r}) and perturb ({p_run!r}) at {sid!r}"
                )

    return base_by_id, vcd_by_id, ocr_by_id, pa2_by_id, perturb_by_id


def risk_zone_from_score(
    abs_score: float | None,
    *,
    is_guard: bool = False,
    is_ocr_verified: bool = False,
    green_min: float = U5_DEFAULT_GREEN_MIN,
    yellow_min: float = U5_DEFAULT_YELLOW_MIN,
) -> str:
    if (
        isinstance(green_min, bool)
        or isinstance(yellow_min, bool)
        or not isinstance(green_min, (int, float))
        or not isinstance(yellow_min, (int, float))
        or not math.isfinite(green_min)
        or not math.isfinite(yellow_min)
        or yellow_min < 0.0
        or green_min < yellow_min
    ):
        raise ValueError(
            f"Invalid U5 thresholds: green_min={green_min!r}, yellow_min={yellow_min!r} "
            "(require finite green_min >= yellow_min >= 0.0)"
        )
    if is_guard:
        return "GUARD_UNTOUCHED"
    if is_ocr_verified:
        return "GREEN_VERIFIED"
    if abs_score is None or isinstance(abs_score, bool) or not math.isfinite(abs_score):
        return "RED_NEEDS_REVIEW"
    score = abs(float(abs_score))
    if score >= float(green_min):
        return "GREEN_AUTO_ACCEPT"
    if score >= float(yellow_min):
        return "YELLOW_MITIGATE"
    return "RED_NEEDS_REVIEW"


def _fit_best_bias(margin_gt_pairs: Sequence[tuple[float, str]]) -> float:
    if not margin_gt_pairs:
        return 0.0
    best_b = 0.0
    best_key: tuple[int, float, float] | None = None
    for b in BIAS_GRID:
        correct = sum(
            1 for margin, gt in margin_gt_pairs if ("yes" if (margin - b) >= 0.0 else "no") == gt
        )
        key = (correct, -abs(b), -b)
        if best_key is None or key > best_key:
            best_key = key
            best_b = float(b)
    return best_b


def _require_finite_float(
    val: Any,
    name: str,
    *,
    min_value: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number, got {val!r}")
    out = float(val)
    if strictly_positive and out <= 0.0:
        raise ValueError(f"{name} must be > 0, got {val!r}")
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {val!r}")
    return out


def _clamp_vcd_margin(val: float | None, limit: float = STAGE3_VCD_MARGIN_CLAMP) -> float | None:
    lim = _require_finite_float(limit, "vcd_clamp", strictly_positive=True)
    if val is None:
        return None
    v = _require_finite_float(val, "vcd_margin")
    return max(-lim, min(lim, v))


def _extract_raw_prob_mass(record: Mapping[str, Any] | None) -> float | None:
    if not isinstance(record, Mapping):
        return None
    probs = record.get("yes_no_probs")
    if not isinstance(probs, Mapping):
        return None
    p_yes_raw = probs.get("p_yes_raw")
    p_no_raw = probs.get("p_no_raw")
    if (
        isinstance(p_yes_raw, bool)
        or isinstance(p_no_raw, bool)
        or not isinstance(p_yes_raw, (int, float))
        or not isinstance(p_no_raw, (int, float))
    ):
        return None
    total = float(p_yes_raw) + float(p_no_raw)
    return total if math.isfinite(total) else None


def _fit_bias_c1_bal(
    margin_gt_pairs: Sequence[tuple[float, str]],
    reg_lambda: float = C1_BAL_REG_LAMBDA,
) -> float:
    lam = _require_finite_float(reg_lambda, "reg_lambda", min_value=0.0)
    if not margin_gt_pairs:
        return 0.0
    best_b = 0.0
    best_key: tuple[float, float, float] | None = None
    for b in BIAS_GRID:
        tp = tn = fp = fn = 0
        for margin, gt in margin_gt_pairs:
            pred = "yes" if (margin - b) >= 0.0 else "no"
            if gt == "yes" and pred == "yes":
                tp += 1
            elif gt == "no" and pred == "no":
                tn += 1
            elif gt == "no" and pred == "yes":
                fp += 1
            else:
                fn += 1
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        bal_acc = 0.5 * (tpr + tnr)
        obj = bal_acc - lam * (b * b)
        key = (round(obj, 12), -abs(b), -b)
        if best_key is None or key > best_key:
            best_key = key
            best_b = float(b)
    return best_b


def _shrink_pa2_bias_eb(
    b_pa2_mle: float,
    b_base: float,
    *,
    n_pa2: int,
    kappa: float = EB_KAPPA_PA2,
) -> float:
    mle = _require_finite_float(b_pa2_mle, "b_pa2_mle")
    prior = _require_finite_float(b_base, "b_base")
    k = _require_finite_float(kappa, "kappa", min_value=0.0)
    if isinstance(n_pa2, bool) or not isinstance(n_pa2, int) or n_pa2 < 0:
        raise ValueError(f"n_pa2 must be a non-negative integer, got {n_pa2!r}")
    if n_pa2 == 0:
        return round(prior, 6)
    weight = float(n_pa2) / (float(n_pa2) + k)
    return round(weight * mle + (1.0 - weight) * prior, 6)


def _route_stage2_with_maps(
    baseline_records: Sequence[Mapping[str, Any]],
    params: Mapping[str, Any],
    *,
    preset: str,
    vcd_by_id: Mapping[str, Mapping[str, Any]],
    ocr_by_id: Mapping[str, Mapping[str, Any]],
    pa2_by_id: Mapping[str, Mapping[str, Any]],
    green_min: float = U5_DEFAULT_GREEN_MIN,
    yellow_min: float = U5_DEFAULT_YELLOW_MIN,
) -> list[dict[str, Any]]:
    if preset not in STAGE2_PRESETS:
        raise ValueError(f"Unsupported Stage 2 preset {preset!r}; expected one of {list(STAGE2_PRESETS)}")
    # Validate U5 thresholds upfront even on empty inputs.
    risk_zone_from_score(0.0, green_min=green_min, yellow_min=yellow_min)

    b0 = float(params.get("b0", 0.0))
    b_base = float(params.get("b_base", 0.0))
    b_vcd = float(params.get("b_vcd", 0.0))
    delta = float(params.get("delta", 0.0))
    b_pa2 = float(params.get("b_pa2", 0.0))

    routed: list[dict[str, Any]] = []
    for raw_base in baseline_records:
        out_rec = _strip_forbidden_keys(raw_base)
        sid = str(out_rec["sample_id"])
        vis = int(out_rec["visual_input"])
        sub = str(out_rec.get("subcategory") or "").strip().lower()
        status = str(out_rec.get("status") or "")
        orig_raw_response = out_rec.get("raw_response")
        out_rec["baseline_raw_response"] = orig_raw_response
        parsed_base = parse_yes_no(orig_raw_response) if status == "completed" else None

        # Tier 0: GUARD (v=0, technical_error, format_violation)
        if vis == 0:
            out_rec["stage2_routing"] = {
                "preset": preset,
                "action_source": "guard_passthrough",
                "verified_decision": parsed_base,
                "baseline_pred": parsed_base,
                "cal_score": None,
                "risk_zone": "GUARD_UNTOUCHED",
                "vcd_invoked": False,
                "pa2_invoked": False,
                "ocr_evidence_tier": "none",
                "guard_reason": "v0_preserved",
            }
            out_rec["routing_decision"] = {
                "policy": preset,
                "selected_source": "baseline",
                "vcd_invoked": False,
                "pa2_invoked": False,
                "reason_code": "guard_passthrough",
                "ocr_warning": False,
                "tau": None,
            }
            routed.append(out_rec)
            continue

        if status != "completed" or parsed_base is None:
            guard_reason = "technical_error" if status != "completed" else "format_violation"
            out_rec["stage2_routing"] = {
                "preset": preset,
                "action_source": "guard_passthrough",
                "verified_decision": None,
                "baseline_pred": None,
                "cal_score": None,
                "risk_zone": "RED_NEEDS_REVIEW",
                "vcd_invoked": False,
                "pa2_invoked": False,
                "ocr_evidence_tier": "none",
                "guard_reason": guard_reason,
            }
            out_rec["routing_decision"] = {
                "policy": preset,
                "selected_source": "baseline",
                "vcd_invoked": False,
                "pa2_invoked": False,
                "reason_code": "guard_passthrough",
                "ocr_warning": False,
                "tau": None,
            }
            routed.append(out_rec)
            continue

        # Tier 1: OCR / PA-2 (strictly v in {1, 2} and sub in {"ocr", "table"}; NEVER "chart")
        ocr_tier = "none"
        ocr_inferred: str | None = None
        if sub in {"ocr", "table"}:
            ocr_tier, ocr_inferred, _ = _classify_ocr_tier(ocr_by_id.get(sid), parsed_base)

        action_source: str | None = None
        verified_decision: str | None = None
        cal_score: float | None = None
        risk_zone: str | None = None
        vcd_invoked = False
        pa2_invoked = False

        if sub in {"ocr", "table"}:
            if preset == "P13_PA2_ocr_table":
                if ocr_tier == "structural_positive" and ocr_inferred in {"yes", "no"}:
                    action_source = "ocr_u4_structural"
                    verified_decision = ocr_inferred
                    cal_score = None
                    risk_zone = risk_zone_from_score(
                        None, is_ocr_verified=True, green_min=green_min, yellow_min=yellow_min
                    )
                else:
                    m_pa2 = _extract_finite_margin(pa2_by_id.get(sid))
                    if m_pa2 is not None:
                        sc = m_pa2 - b_pa2
                        action_source = "pa2_ocr_grounded_prompt"
                        verified_decision = "yes" if sc >= 0.0 else "no"
                        cal_score = round(sc, 6)
                        pa2_invoked = True
                        risk_zone = risk_zone_from_score(
                            abs(sc), green_min=green_min, yellow_min=yellow_min
                        )
                    elif ocr_tier == "entity_positive" and ocr_inferred in {"yes", "no"}:
                        # Builder Call #5: graceful fallback to O_pos when PA-2 record is missing/failed.
                        action_source = "ocr_u4_positive_evidence"
                        verified_decision = ocr_inferred
                        cal_score = None
                        risk_zone = risk_zone_from_score(
                            None, is_ocr_verified=True, green_min=green_min, yellow_min=yellow_min
                        )
            else:
                if ocr_tier in {"structural_positive", "entity_positive"} and ocr_inferred in {"yes", "no"}:
                    action_source = "ocr_u4_positive_evidence"
                    verified_decision = ocr_inferred
                    cal_score = None
                    risk_zone = risk_zone_from_score(
                        None, is_ocr_verified=True, green_min=green_min, yellow_min=yellow_min
                    )

        # Tier 2: Missing/non-finite baseline margin fallback
        if action_source is None:
            m_base = _extract_finite_margin(out_rec)
            if m_base is None:
                out_rec["stage2_routing"] = {
                    "preset": preset,
                    "action_source": "degraded_passthrough",
                    "verified_decision": parsed_base,
                    "baseline_pred": parsed_base,
                    "cal_score": None,
                    "risk_zone": "RED_NEEDS_REVIEW",
                    "vcd_invoked": False,
                    "pa2_invoked": False,
                    "ocr_evidence_tier": ocr_tier,
                    "guard_reason": "missing_or_nonfinite_margin",
                }
                out_rec["routing_decision"] = {
                    "policy": preset,
                    "selected_source": "baseline",
                    "vcd_invoked": False,
                    "pa2_invoked": False,
                    "reason_code": "degraded_passthrough",
                    "ocr_warning": ocr_tier in {"structural_positive", "entity_positive"},
                    "tau": None,
                }
                routed.append(out_rec)
                continue

            # Tier 3: Zero-label calibration (P08_C0_O_pos)
            if preset == "P08_C0_O_pos":
                sc = m_base - b0
                action_source = "c0_zero_label_calib"
                verified_decision = "yes" if sc >= 0.0 else "no"
                cal_score = round(sc, 6)
                risk_zone = risk_zone_from_score(
                    abs(sc), green_min=green_min, yellow_min=yellow_min
                )
            else:
                # Tier 4: Dev-calibrated C1 + Selective VCD Esel
                m_cal = m_base - b_base
                m_vcd = _extract_finite_margin(vcd_by_id.get(sid))
                if (
                    preset in {"P13_Esel_O_pos", "P13_PA2_ocr_table"}
                    and delta > 0.0
                    and abs(m_cal) <= delta
                    and m_vcd is not None
                ):
                    sc = 0.5 * m_cal + 0.5 * (m_vcd - b_vcd)
                    action_source = "esel_selective_vcd"
                    verified_decision = "yes" if sc >= 0.0 else "no"
                    cal_score = round(sc, 6)
                    vcd_invoked = True
                    risk_zone = risk_zone_from_score(
                        abs(sc), green_min=green_min, yellow_min=yellow_min
                    )
                else:
                    action_source = "c1_dev_calibrated"
                    verified_decision = "yes" if m_cal >= 0.0 else "no"
                    cal_score = round(m_cal, 6)
                    vcd_invoked = False
                    risk_zone = risk_zone_from_score(
                        abs(m_cal), green_min=green_min, yellow_min=yellow_min
                    )

        assert action_source is not None and verified_decision in {"yes", "no"} and risk_zone is not None
        out_rec["raw_response"] = "Yes" if verified_decision == "yes" else "No"
        if (
            action_source
            in {
                "ocr_u4_structural",
                "ocr_u4_positive_evidence",
                "esel_selective_vcd",
                "pa2_ocr_grounded_prompt",
            }
            or verified_decision != parsed_base
        ):
            out_rec["yes_no_probs"] = None

        if action_source in {"ocr_u4_structural", "ocr_u4_positive_evidence"}:
            legacy_source = "ocr_override"
        elif action_source == "esel_selective_vcd":
            legacy_source = "vcd"
        elif action_source == "pa2_ocr_grounded_prompt":
            legacy_source = "pa2_ocr_grounded"
        else:
            legacy_source = "baseline"

        out_rec["stage2_routing"] = {
            "preset": preset,
            "action_source": action_source,
            "verified_decision": verified_decision,
            "baseline_pred": parsed_base,
            "cal_score": cal_score,
            "risk_zone": risk_zone,
            "vcd_invoked": vcd_invoked,
            "pa2_invoked": pa2_invoked,
            "ocr_evidence_tier": ocr_tier,
            "guard_reason": None,
        }
        out_rec["routing_decision"] = {
            "policy": preset,
            "selected_source": legacy_source,
            "vcd_invoked": vcd_invoked,
            "pa2_invoked": pa2_invoked,
            "reason_code": action_source,
            "ocr_warning": ocr_tier in {"structural_positive", "entity_positive"},
            "tau": None,
        }
        routed.append(out_rec)

    return routed


def fit_stage2_params_on_dev(
    baseline_records: Sequence[Mapping[str, Any]],
    dataset_samples: Mapping[str, Any] | Sequence[Any],
    splits: SplitAssignment,
    *,
    vcd_records: Sequence[Mapping[str, Any]] | None = None,
    ocr_results: Sequence[Mapping[str, Any]] | None = None,
    pa2_records: Sequence[Mapping[str, Any]] | None = None,
    perturb_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    if not baseline_records:
        raise ValueError("Cannot fit Stage 2 parameters on empty baseline_records")
    _, vcd_by_id, ocr_by_id, pa2_by_id, perturb_by_id = _validate_stage2_inputs(
        baseline_records,
        vcd_records=vcd_records,
        ocr_results=ocr_results,
        pa2_records=pa2_records,
        perturb_records=perturb_records,
    )
    gt_raw = _build_ground_truth_map(dataset_samples)
    dev_base = [r for r in baseline_records if _split_for_record(r, splits) == "dev"]
    if not dev_base:
        raise ValueError("Cannot fit Stage 2 parameters on empty dev split")

    dev_gt_norm: dict[str, str] = {}
    for rec in dev_base:
        sid = str(rec["sample_id"])
        if sid not in gt_raw:
            raise ValueError(f"Missing ground-truth answer for dev sample {sid!r}")
        dev_gt_norm[sid] = _normalize_gt_label(gt_raw[sid], sid)

    # 1) b0 (zero-label): max(0.0, median(gray.margin)) on dev visual completed rows (excl. conflict)
    gray_margins: list[float] = []
    base_pairs: list[tuple[float, str]] = []
    vcd_pairs: list[tuple[float, str]] = []
    pa2_pairs: list[tuple[float, str]] = []

    for rec in dev_base:
        sid = str(rec["sample_id"])
        vis = int(rec["visual_input"])
        if vis == 0 or _is_source_label_conflict(rec):
            continue
        gt = dev_gt_norm[sid]

        p_rec = perturb_by_id.get(sid)
        if isinstance(p_rec, Mapping) and p_rec.get("status") == "completed":
            gray = p_rec.get("gray")
            if isinstance(gray, Mapping):
                gm = gray.get("margin")
                if not isinstance(gm, bool) and isinstance(gm, (int, float)) and math.isfinite(gm):
                    gray_margins.append(float(gm))

        m_base = _extract_finite_margin(rec)
        if m_base is not None:
            base_pairs.append((m_base, gt))

        m_vcd = _extract_finite_margin(vcd_by_id.get(sid))
        if m_vcd is not None:
            vcd_pairs.append((m_vcd, gt))

        sub = str(rec.get("subcategory") or "").strip().lower()
        if sub in {"ocr", "table"}:
            m_pa2 = _extract_finite_margin(pa2_by_id.get(sid))
            if m_pa2 is not None:
                pa2_pairs.append((m_pa2, gt))

    b0 = round(max(0.0, float(statistics.median(gray_margins))), 6) if gray_margins else 0.0
    b_base = _fit_best_bias(base_pairs)
    vcd_dev_available = len(vcd_pairs) > 0
    b_vcd = _fit_best_bias(vcd_pairs) if vcd_dev_available else 0.0
    pa2_dev_available = len(pa2_pairs) > 0
    b_pa2 = _fit_best_bias(pa2_pairs) if pa2_dev_available else 0.0

    # 4) delta: full P13_Esel_O_pos evaluation on dev maximizing clean_qAcc, tie-break smallest delta, highest clean_aAcc
    best_delta = 0.0
    if vcd_dev_available:
        best_key: tuple[float, float, float] | None = None
        for d in DELTA_GRID:
            cand_params = {"b0": b0, "b_base": b_base, "b_vcd": b_vcd, "delta": d, "b_pa2": b_pa2}
            routed_dev = _route_stage2_with_maps(
                dev_base,
                cand_params,
                preset="P13_Esel_O_pos",
                vcd_by_id=vcd_by_id,
                ocr_by_id=ocr_by_id,
                pa2_by_id={},
            )
            _, summary = classify_contract_a(
                routed_dev, dev_gt_norm, split_assignment=splits, strict_contract_a=False
            )
            clean_q = float(summary["clean_metrics"]["qAcc"])
            clean_a = float(summary["clean_metrics"]["aAcc"])
            key = (clean_q, -float(d), clean_a)
            if best_key is None or key > best_key:
                best_key = key
                best_delta = float(d)

    return {
        "b0": b0,
        "b_base": b_base,
        "b_vcd": b_vcd,
        "delta": best_delta,
        "b_pa2": b_pa2,
        "vcd_dev_available": vcd_dev_available,
        "pa2_dev_available": pa2_dev_available,
        "dev_counts": {
            "total_dev": len(dev_base),
            "visual_base_fitted": len(base_pairs),
            "visual_vcd_fitted": len(vcd_pairs),
            "visual_pa2_fitted": len(pa2_pairs),
            "visual_gray_fitted": len(gray_margins),
        },
    }


def route_stage2_records(
    baseline_records: Sequence[Mapping[str, Any]],
    params: Mapping[str, Any],
    *,
    preset: str = "P13_Esel_O_pos",
    vcd_records: Sequence[Mapping[str, Any]] | None = None,
    ocr_results: Sequence[Mapping[str, Any]] | None = None,
    pa2_records: Sequence[Mapping[str, Any]] | None = None,
    green_min: float = U5_DEFAULT_GREEN_MIN,
    yellow_min: float = U5_DEFAULT_YELLOW_MIN,
) -> list[dict[str, Any]]:
    _, vcd_by_id, ocr_by_id, pa2_by_id, _ = _validate_stage2_inputs(
        baseline_records,
        vcd_records=vcd_records,
        ocr_results=ocr_results,
        pa2_records=pa2_records,
    )
    return _route_stage2_with_maps(
        baseline_records,
        params,
        preset=preset,
        vcd_by_id=vcd_by_id,
        ocr_by_id=ocr_by_id,
        pa2_by_id=pa2_by_id,
        green_min=green_min,
        yellow_min=yellow_min,
    )


def export_selective_vcd_candidate_ids(
    baseline_records: Sequence[Mapping[str, Any]],
    params: Mapping[str, Any],
    *,
    ocr_results: Sequence[Mapping[str, Any]] | None = None,
    splits: SplitAssignment | None = None,
    target_split: str | None = "test",
) -> list[str]:
    delta = float(params.get("delta", 0.0))
    if delta <= 0.0:
        return []
    b_base = float(params.get("b_base", 0.0))
    ocr_by_id = _index_by_sample_id(ocr_results, "ocr_results") if ocr_results else {}

    candidates: list[str] = []
    for rec in baseline_records:
        sid = str(rec["sample_id"])
        if splits is not None and target_split is not None:
            if _split_for_record(rec, splits) != target_split:
                continue
        if int(rec["visual_input"]) == 0:
            continue
        if rec.get("status") != "completed":
            continue
        parsed_base = parse_yes_no(rec.get("raw_response"))
        if parsed_base is None:
            continue
        sub = str(rec.get("subcategory") or "").strip().lower()
        if sub in {"ocr", "table"}:
            tier, inferred, _ = _classify_ocr_tier(ocr_by_id.get(sid), parsed_base)
            if tier in {"structural_positive", "entity_positive"} and inferred in {"yes", "no"}:
                continue
        m_base = _extract_finite_margin(rec)
        if m_base is None:
            continue
        if abs(m_base - b_base) <= delta:
            candidates.append(sid)
    return candidates


def _mcnemar_exact_two_sided(fixed: int, broken: int) -> float:
    n = fixed + broken
    if n <= 0:
        return 1.0
    k = min(fixed, broken)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, round(2.0 * tail, 12))


def _compute_bal_acc_and_mcc(causes: Sequence[Mapping[str, Any]]) -> tuple[float, float]:
    tp = tn = fp = fn = 0
    for c in causes:
        if c["is_technical_error"] or c["is_format_violation"]:
            continue
        gt = c["gt_answer"]
        pred = c["parsed_pred"]
        if gt not in {"yes", "no"} or pred not in {"yes", "no"}:
            continue
        if gt == "yes" and pred == "yes":
            tp += 1
        elif gt == "no" and pred == "no":
            tn += 1
        elif gt == "no" and pred == "yes":
            fp += 1
        elif gt == "yes" and pred == "no":
            fn += 1
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    bal_acc = 0.5 * (tpr + tnr)
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom if denom > 0.0 else 0.0
    return round(bal_acc, 6), round(mcc, 6)


def _evaluate_stage2_slice(
    routed_records: Sequence[Mapping[str, Any]],
    base_causes_slice: Sequence[Mapping[str, Any]],
    gt_map: Mapping[str, Any],
    splits: SplitAssignment,
    *,
    vcd_by_id: Mapping[str, Mapping[str, Any]],
    pa2_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    if not routed_records:
        return {
            "total_records": 0,
            "visual_count": 0,
            "qAcc": 0.0,
            "fAcc": 0.0,
            "aAcc": 0.0,
            "clean_qAcc": 0.0,
            "clean_fAcc": 0.0,
            "clean_aAcc": 0.0,
            "bal_acc": 0.0,
            "mcc": 0.0,
            "fixed": 0,
            "broken": 0,
            "net": 0,
            "mcnemar_p": 1.0,
            "vcd_invoked_count": 0,
            "pa2_invoked_count": 0,
            "extra_gpu_ms": 0.0,
            "v0_violations": 0,
            "chart_ocr_or_pa2_violations": 0,
            "action_counts": {},
            "risk_zones_visual": {},
        }

    cand_causes, cand_summary = classify_contract_a(
        routed_records, gt_map, split_assignment=splits, strict_contract_a=False
    )
    trans = _compute_transitions(base_causes_slice, cand_causes)
    bal_acc, mcc = _compute_bal_acc_and_mcc(cand_causes)
    causes_by_id = {c["sample_id"]: c for c in cand_causes}

    visual_rows = [r for r in routed_records if int(r["visual_input"]) > 0]
    vcd_invoked = 0
    pa2_invoked = 0
    extra_gpu_ms = 0.0
    v0_violations = 0
    chart_violations = 0
    action_counts: Counter[str] = Counter()
    zone_stats: dict[str, dict[str, int]] = {
        z: {"count": 0, "scored": 0, "correct": 0}
        for z in ("GREEN_VERIFIED", "GREEN_AUTO_ACCEPT", "YELLOW_MITIGATE", "RED_NEEDS_REVIEW")
    }

    for rec in routed_records:
        sid = str(rec["sample_id"])
        vis = int(rec["visual_input"])
        sub = str(rec.get("subcategory") or "").strip().lower()
        s2 = rec.get("stage2_routing")
        if isinstance(s2, Mapping):
            act = str(s2.get("action_source", "baseline"))
            action_counts[act] += 1
            if bool(s2.get("vcd_invoked")):
                vcd_invoked += 1
                v_rec = vcd_by_id.get(sid)
                if isinstance(v_rec, Mapping) and isinstance(v_rec.get("elapsed_ms"), (int, float)):
                    extra_gpu_ms += float(v_rec["elapsed_ms"])
            if bool(s2.get("pa2_invoked")):
                pa2_invoked += 1
                p_rec = pa2_by_id.get(sid)
                if isinstance(p_rec, Mapping) and isinstance(p_rec.get("elapsed_ms"), (int, float)):
                    extra_gpu_ms += float(p_rec["elapsed_ms"])
            if vis == 0 and (
                act != "guard_passthrough"
                or bool(s2.get("vcd_invoked"))
                or bool(s2.get("pa2_invoked"))
                or s2.get("risk_zone") != "GUARD_UNTOUCHED"
            ):
                v0_violations += 1
            if sub == "chart" and (
                act in {"ocr_u4_structural", "ocr_u4_positive_evidence", "pa2_ocr_grounded_prompt"}
                or bool(s2.get("pa2_invoked"))
            ):
                chart_violations += 1
            if vis > 0:
                zone = str(s2.get("risk_zone", "RED_NEEDS_REVIEW"))
                if zone in zone_stats:
                    zone_stats[zone]["count"] += 1
                    c_row = causes_by_id.get(sid)
                    if (
                        c_row is not None
                        and not _is_source_label_conflict(rec)
                        and not c_row["is_technical_error"]
                        and not c_row["is_format_violation"]
                        and c_row["is_correct"] is not None
                    ):
                        zone_stats[zone]["scored"] += 1
                        if c_row["is_correct"]:
                            zone_stats[zone]["correct"] += 1

    risk_zones_visual: dict[str, dict[str, Any]] = {}
    for z, st in zone_stats.items():
        risk_zones_visual[z] = {
            "count": st["count"],
            "scored": st["scored"],
            "correct": st["correct"],
            "accuracy": round(st["correct"] / st["scored"], 6) if st["scored"] > 0 else None,
        }

    fixed = trans["fixed"]
    broken = trans["broken"]
    return {
        "total_records": len(routed_records),
        "visual_count": len(visual_rows),
        "qAcc": round(float(cand_summary["metrics"]["qAcc"]), 6),
        "fAcc": round(float(cand_summary["metrics"]["fAcc"]), 6),
        "aAcc": round(float(cand_summary["metrics"]["aAcc"]), 6),
        "clean_qAcc": round(float(cand_summary["clean_metrics"]["qAcc"]), 6),
        "clean_fAcc": round(float(cand_summary["clean_metrics"]["fAcc"]), 6),
        "clean_aAcc": round(float(cand_summary["clean_metrics"]["aAcc"]), 6),
        "bal_acc": bal_acc,
        "mcc": mcc,
        "fixed": fixed,
        "broken": broken,
        "net": fixed - broken,
        "mcnemar_p": _mcnemar_exact_two_sided(fixed, broken),
        "vcd_invoked_count": vcd_invoked,
        "pa2_invoked_count": pa2_invoked,
        "extra_gpu_ms": round(extra_gpu_ms, 3),
        "v0_violations": v0_violations,
        "chart_ocr_or_pa2_violations": chart_violations,
        "action_counts": dict(sorted(action_counts.items())),
        "risk_zones_visual": risk_zones_visual,
    }


def _make_baseline_stage2_records(
    baseline_records: Sequence[Mapping[str, Any]],
    *,
    green_min: float,
    yellow_min: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for raw in baseline_records:
        rec = _strip_forbidden_keys(raw)
        rec["baseline_raw_response"] = rec.get("raw_response")
        vis = int(rec["visual_input"])
        status = str(rec.get("status") or "")
        parsed = parse_yes_no(rec.get("raw_response")) if status == "completed" else None
        m = _extract_finite_margin(rec)
        if vis == 0:
            zone = "GUARD_UNTOUCHED"
        elif status != "completed" or parsed is None or m is None:
            zone = "RED_NEEDS_REVIEW"
        else:
            zone = risk_zone_from_score(abs(m), green_min=green_min, yellow_min=yellow_min)
        rec["stage2_routing"] = {
            "preset": "baseline",
            "action_source": "guard_passthrough" if vis == 0 else "baseline",
            "verified_decision": parsed,
            "baseline_pred": parsed,
            "cal_score": round(m, 6) if m is not None else None,
            "risk_zone": zone,
            "vcd_invoked": False,
            "pa2_invoked": False,
            "ocr_evidence_tier": "none",
            "guard_reason": "v0_preserved" if vis == 0 else None,
        }
        rows.append(rec)
    return rows


def _build_dev_oof_routed_by_preset(
    dev_base: Sequence[Mapping[str, Any]],
    gt_map: Mapping[str, Any],
    *,
    vcd_by_id: Mapping[str, Mapping[str, Any]],
    ocr_by_id: Mapping[str, Mapping[str, Any]],
    pa2_by_id: Mapping[str, Mapping[str, Any]],
    perturb_by_id: Mapping[str, Mapping[str, Any]],
    oof_folds: int,
    green_min: float,
    yellow_min: float,
) -> dict[str, list[dict[str, Any]]]:
    dev_groups = sorted({canonical_group_id(r) for r in dev_base})
    k = max(2, min(int(oof_folds), len(dev_groups))) if len(dev_groups) >= 2 else 1
    out_by_preset: dict[str, dict[str, dict[str, Any]]] = {p: {} for p in STAGE2_PRESETS}

    if k == 1:
        # Degenerate tiny fixture (<2 dev groups): route with zero params to avoid leakage.
        zero_params = {"b0": 0.0, "b_base": 0.0, "b_vcd": 0.0, "delta": 0.0, "b_pa2": 0.0}
        for preset in STAGE2_PRESETS:
            routed = _route_stage2_with_maps(
                dev_base, zero_params, preset=preset,
                vcd_by_id=vcd_by_id, ocr_by_id=ocr_by_id, pa2_by_id=pa2_by_id,
                green_min=green_min, yellow_min=yellow_min,
            )
            for row in routed:
                out_by_preset[preset][str(row["sample_id"])] = row
    else:
        for fold_idx in range(k):
            val_groups = {g for i, g in enumerate(dev_groups) if i % k == fold_idx}
            train_groups = set(dev_groups) - val_groups
            train_rows = [r for r in dev_base if canonical_group_id(r) in train_groups]
            val_rows = [r for r in dev_base if canonical_group_id(r) in val_groups]
            fold_split = SplitAssignment(
                schema_version="1.0",
                seed=42,
                dev_ratio=0.0,
                dev_group_ids=tuple(sorted(train_groups)),
                test_group_ids=tuple(sorted(val_groups)),
                group_to_split={
                    **{g: "dev" for g in train_groups},
                    **{g: "test" for g in val_groups},
                },
                sample_to_split={
                    **{str(r["sample_id"]): "dev" for r in train_rows},
                    **{str(r["sample_id"]): "test" for r in val_rows},
                },
                strata_summary={},
            )
            train_ids = {str(r["sample_id"]) for r in train_rows}
            fold_params = fit_stage2_params_on_dev(
                train_rows,
                gt_map,
                fold_split,
                vcd_records=[vcd_by_id[s] for s in train_ids if s in vcd_by_id] or None,
                ocr_results=[ocr_by_id[s] for s in train_ids if s in ocr_by_id] or None,
                pa2_records=[pa2_by_id[s] for s in train_ids if s in pa2_by_id] or None,
                perturb_records=[perturb_by_id[s] for s in train_ids if s in perturb_by_id] or None,
            )
            for preset in STAGE2_PRESETS:
                routed_val = _route_stage2_with_maps(
                    val_rows,
                    fold_params,
                    preset=preset,
                    vcd_by_id=vcd_by_id,
                    ocr_by_id=ocr_by_id,
                    pa2_by_id=pa2_by_id,
                    green_min=green_min,
                    yellow_min=yellow_min,
                )
                for row in routed_val:
                    out_by_preset[preset][str(row["sample_id"])] = row

    return {
        preset: [out_by_preset[preset][str(r["sample_id"])] for r in dev_base]
        for preset in STAGE2_PRESETS
    }


def build_stage2_mitigation_report(
    baseline_records: Sequence[Mapping[str, Any]],
    dataset_samples: Mapping[str, Any] | Sequence[Any],
    splits: SplitAssignment,
    *,
    vcd_records: Sequence[Mapping[str, Any]] | None = None,
    ocr_results: Sequence[Mapping[str, Any]] | None = None,
    pa2_records: Sequence[Mapping[str, Any]] | None = None,
    perturb_records: Sequence[Mapping[str, Any]] | None = None,
    include_dev_oof: bool = True,
    oof_folds: int = 5,
    green_min: float = U5_DEFAULT_GREEN_MIN,
    yellow_min: float = U5_DEFAULT_YELLOW_MIN,
) -> dict[str, Any]:
    if not baseline_records:
        raise ValueError("Cannot build Stage 2 mitigation report from empty baseline_records")
    _, vcd_by_id, ocr_by_id, pa2_by_id, perturb_by_id = _validate_stage2_inputs(
        baseline_records,
        vcd_records=vcd_records,
        ocr_results=ocr_results,
        pa2_records=pa2_records,
        perturb_records=perturb_records,
    )
    gt_map = _build_ground_truth_map(dataset_samples)
    dev_params = fit_stage2_params_on_dev(
        baseline_records,
        gt_map,
        splits,
        vcd_records=vcd_records,
        ocr_results=ocr_results,
        pa2_records=pa2_records,
        perturb_records=perturb_records,
    )

    dev_base = [r for r in baseline_records if _split_for_record(r, splits) == "dev"]
    test_base = [r for r in baseline_records if _split_for_record(r, splits) == "test"]
    base_causes_dev, _ = classify_contract_a(
        dev_base, gt_map, split_assignment=splits, strict_contract_a=False
    )
    base_causes_test, _ = classify_contract_a(
        test_base, gt_map, split_assignment=splits, strict_contract_a=False
    )
    base_causes_overall, _ = classify_contract_a(
        baseline_records, gt_map, split_assignment=splits, strict_contract_a=False
    )

    oof_dev_by_preset: dict[str, list[dict[str, Any]]] | None = None
    if include_dev_oof and dev_base:
        oof_dev_by_preset = _build_dev_oof_routed_by_preset(
            dev_base,
            gt_map,
            vcd_by_id=vcd_by_id,
            ocr_by_id=ocr_by_id,
            pa2_by_id=pa2_by_id,
            perturb_by_id=perturb_by_id,
            oof_folds=oof_folds,
            green_min=green_min,
            yellow_min=yellow_min,
        )

    presets_out: dict[str, dict[str, Any]] = {}
    base_s2_all = _make_baseline_stage2_records(
        baseline_records, green_min=green_min, yellow_min=yellow_min
    )
    base_s2_dev = [r for r in base_s2_all if _split_for_record(r, splits) == "dev"]
    base_s2_test = [r for r in base_s2_all if _split_for_record(r, splits) == "test"]
    presets_out["baseline"] = {
        "dev": _evaluate_stage2_slice(
            base_s2_dev, base_causes_dev, gt_map, splits, vcd_by_id=vcd_by_id, pa2_by_id=pa2_by_id
        ),
        "test": _evaluate_stage2_slice(
            base_s2_test, base_causes_test, gt_map, splits, vcd_by_id=vcd_by_id, pa2_by_id=pa2_by_id
        ),
    }
    if include_dev_oof:
        presets_out["baseline"]["full_honest"] = _evaluate_stage2_slice(
            base_s2_all, base_causes_overall, gt_map, splits, vcd_by_id=vcd_by_id, pa2_by_id=pa2_by_id
        )

    for preset in STAGE2_PRESETS:
        routed_all = _route_stage2_with_maps(
            baseline_records,
            dev_params,
            preset=preset,
            vcd_by_id=vcd_by_id,
            ocr_by_id=ocr_by_id,
            pa2_by_id=pa2_by_id,
            green_min=green_min,
            yellow_min=yellow_min,
        )
        routed_dev = [r for r in routed_all if _split_for_record(r, splits) == "dev"]
        routed_test = [r for r in routed_all if _split_for_record(r, splits) == "test"]
        entry: dict[str, Any] = {
            "dev": _evaluate_stage2_slice(
                routed_dev, base_causes_dev, gt_map, splits, vcd_by_id=vcd_by_id, pa2_by_id=pa2_by_id
            ),
            "test": _evaluate_stage2_slice(
                routed_test, base_causes_test, gt_map, splits, vcd_by_id=vcd_by_id, pa2_by_id=pa2_by_id
            ),
        }
        if include_dev_oof and oof_dev_by_preset is not None:
            oof_map = {str(r["sample_id"]): r for r in oof_dev_by_preset[preset]}
            test_map = {str(r["sample_id"]): r for r in routed_test}
            full_honest_rows = [
                oof_map[str(r["sample_id"])] if str(r["sample_id"]) in oof_map else test_map[str(r["sample_id"])]
                for r in baseline_records
            ]
            entry["full_honest"] = _evaluate_stage2_slice(
                full_honest_rows,
                base_causes_overall,
                gt_map,
                splits,
                vcd_by_id=vcd_by_id,
                pa2_by_id=pa2_by_id,
            )
        presets_out[preset] = entry

    first = baseline_records[0]
    return {
        "schema_version": "2.0",
        "stage": "stage2_option_a",
        "default_preset": "P13_Esel_O_pos",
        "opt_in_preset": "P13_PA2_ocr_table",
        "model": {
            "id": str(first.get("model_id", "")),
            "revision": str(first.get("model_revision", "")),
        },
        "baseline_run_id": str(first.get("run_id", "")),
        "u5_thresholds": {
            "green_min": float(green_min),
            "yellow_min": float(yellow_min),
        },
        "dev_params": dev_params,
        "oof_folds": int(oof_folds) if include_dev_oof else 0,
        "presets": presets_out,
    }


def render_stage2_mitigation_markdown(report: Mapping[str, Any]) -> str:
    model = report["model"]
    dp = report["dev_params"]
    u5 = report["u5_thresholds"]

    def pct(val: float | None) -> str:
        return "N/A" if val is None else f"{val * 100:.2f}%"

    lines = [
        f"# Stage 2 Mitigation Report (Option A + U5 Risk Gate) — {model['id']}",
        "",
        f"- **Model revision:** `{model['revision']}`",
        f"- **Default preset:** `{report['default_preset']}` | **Opt-in preset:** `{report['opt_in_preset']}`",
        f"- **Dev-fitted params (0% Test leakage):** `b0={dp['b0']:.2f}`, `b_base={dp['b_base']:+.2f}`, "
        f"`b_vcd={dp['b_vcd']:+.2f}`, `delta={dp['delta']:.2f}`, `b_pa2={dp['b_pa2']:+.2f}`",
        f"- **U5 thresholds:** `green_min={u5['green_min']:.2f}`, `yellow_min={u5['yellow_min']:.2f}`",
        "",
        "## 1. Frozen Test Split Comparison",
        "",
        "| Preset | Test qAcc | Test fAcc | Test aAcc | BalAcc | MCC | Fixed | Broken | Net | McNemar p | VCD Calls | PA-2 Calls | Extra GPU (min) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("baseline",) + STAGE2_PRESETS:
        t = report["presets"][name]["test"]
        lines.append(
            f"| `{name}` | {pct(t['qAcc'])} | {pct(t['fAcc'])} | {pct(t['aAcc'])} | "
            f"{pct(t['bal_acc'])} | {t['mcc']:.4f} | {t['fixed']} | {t['broken']} | "
            f"{t['net']:+d} | {t['mcnemar_p']:.4g} | {t['vcd_invoked_count']} | "
            f"{t['pa2_invoked_count']} | {t['extra_gpu_ms'] / 60000.0:.2f} |"
        )

    if "full_honest" in report["presets"]["P13_Esel_O_pos"]:
        lines.extend([
            "",
            f"## 2. Full Honest Comparison ({report.get('oof_folds', 5)}-Fold Group Dev OOF + Frozen Test)",
            "",
            "| Preset | Full qAcc | Full fAcc | Full aAcc | BalAcc | MCC | Fixed | Broken | Net | McNemar p |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for name in ("baseline",) + STAGE2_PRESETS:
            f = report["presets"][name]["full_honest"]
            lines.append(
                f"| `{name}` | {pct(f['qAcc'])} | {pct(f['fAcc'])} | {pct(f['aAcc'])} | "
                f"{pct(f['bal_acc'])} | {f['mcc']:.4f} | {f['fixed']} | {f['broken']} | "
                f"{f['net']:+d} | {f['mcnemar_p']:.4g} |"
            )

    lines.extend([
        "",
        "## 3. U5 Risk-Zone Accuracy (Frozen Test Visual)",
        "",
        "| Preset | GREEN_VERIFIED | GREEN_AUTO_ACCEPT | YELLOW_MITIGATE | RED_NEEDS_REVIEW |",
        "|---|---|---|---|---|",
    ])
    for name in ("P13_Esel_O_pos", "P13_PA2_ocr_table"):
        rz = report["presets"][name]["test"]["risk_zones_visual"]
        cells = []
        for z in ("GREEN_VERIFIED", "GREEN_AUTO_ACCEPT", "YELLOW_MITIGATE", "RED_NEEDS_REVIEW"):
            item = rz.get(z, {})
            cells.append(f"{pct(item.get('accuracy'))} ({item.get('correct', 0)}/{item.get('scored', 0)})")
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")

    return "\n".join(lines) + "\n"


def _compute_aurc_metrics(
    routed_records: Sequence[Mapping[str, Any]],
    causes_by_id: Mapping[str, Mapping[str, Any]],
) -> tuple[float, float]:
    scored: list[tuple[float, int]] = []
    for rec in routed_records:
        if int(rec["visual_input"]) == 0 or _is_source_label_conflict(rec):
            continue
        sid = str(rec["sample_id"])
        c_row = causes_by_id.get(sid)
        if (
            c_row is None
            or c_row["is_technical_error"]
            or c_row["is_format_violation"]
            or c_row["is_correct"] is None
        ):
            continue
        s2 = rec.get("stage2_routing")
        if isinstance(s2, Mapping) and s2.get("risk_zone") == "GREEN_VERIFIED":
            conf = float("inf")
        elif isinstance(s2, Mapping) and s2.get("guard_reason") == "format_violation_low_prob_mass":
            conf = -1.0
        elif (
            isinstance(s2, Mapping)
            and not isinstance(s2.get("cal_score"), bool)
            and isinstance(s2.get("cal_score"), (int, float))
            and math.isfinite(s2["cal_score"])
        ):
            conf = abs(float(s2["cal_score"]))
        else:
            conf = -1.0
        scored.append((conf, 0 if c_row["is_correct"] else 1))
    if not scored:
        return 0.0, 0.0

    # Group equal confidence values so AURC / E-AURC are strictly permutation-invariant on ties.
    grouped: dict[float, list[int]] = {}
    for conf, err in scored:
        grouped.setdefault(conf, []).append(err)
    sorted_confs = sorted(grouped.keys(), reverse=True)
    n = len(scored)
    cum_err = 0.0
    total_err = 0
    risks: list[float] = []
    idx = 0
    for conf in sorted_confs:
        errs = grouped[conf]
        g_size = len(errs)
        g_err = sum(errs)
        total_err += g_err
        mean_err = g_err / g_size
        for _ in range(g_size):
            idx += 1
            cum_err += mean_err
            risks.append(cum_err / idx)
    aurc = sum(risks) / n
    k_corr = n - total_err
    opt_risks = [0.0] * k_corr + [(i - k_corr) / i for i in range(k_corr + 1, n + 1)]
    opt_aurc = sum(opt_risks) / n
    return round(aurc, 6), round(max(0.0, aurc - opt_aurc), 6)


def _route_stage3_with_maps(
    baseline_records: Sequence[Mapping[str, Any]],
    params: Mapping[str, Any],
    *,
    preset: str,
    vcd_by_id: Mapping[str, Mapping[str, Any]],
    ocr_by_id: Mapping[str, Mapping[str, Any]],
    pa2_by_id: Mapping[str, Mapping[str, Any]],
    green_min: float = U5_DEFAULT_GREEN_MIN,
    yellow_min: float = U5_DEFAULT_YELLOW_MIN,
    vcd_clamp: float | None = None,
) -> list[dict[str, Any]]:
    if preset not in STAGE3_PRESETS:
        raise ValueError(f"Unsupported Stage 3 preset {preset!r}; expected one of {list(STAGE3_PRESETS)}")
    risk_zone_from_score(0.0, green_min=green_min, yellow_min=yellow_min)

    b_base = _require_finite_float(params.get("b_base", 0.0), "params.b_base")
    b_vcd = _require_finite_float(params.get("b_vcd", 0.0), "params.b_vcd")
    delta = _require_finite_float(params.get("delta", 0.0), "params.delta", min_value=0.0)
    b_pa2 = _require_finite_float(params.get("b_pa2", b_base), "params.b_pa2")
    raw_clamp = params.get("vcd_margin_clamp", STAGE3_VCD_MARGIN_CLAMP) if vcd_clamp is None else vcd_clamp
    clamp_limit = _require_finite_float(raw_clamp, "vcd_clamp", strictly_positive=True)

    routed: list[dict[str, Any]] = []
    for raw_base in baseline_records:
        out_rec = _strip_forbidden_keys(raw_base)
        sid = str(out_rec["sample_id"])
        vis = int(out_rec["visual_input"])
        sub = str(out_rec.get("subcategory") or "").strip().lower()
        status = str(out_rec.get("status") or "")
        orig_raw_response = out_rec.get("raw_response")
        out_rec["baseline_raw_response"] = orig_raw_response
        parsed_base = parse_yes_no(orig_raw_response) if status == "completed" else None

        # Tier 0: v=0 strictly preserved untouched (even if format_violation).
        if vis == 0:
            out_rec["stage2_routing"] = {
                "preset": preset,
                "action_source": "guard_passthrough",
                "verified_decision": parsed_base,
                "baseline_pred": parsed_base,
                "cal_score": None,
                "risk_zone": "GUARD_UNTOUCHED",
                "vcd_invoked": False,
                "pa2_invoked": False,
                "ocr_evidence_tier": "none",
                "guard_reason": "v0_preserved",
                "recovered_format_violation": False,
            }
            out_rec["routing_decision"] = {
                "policy": preset,
                "selected_source": "baseline",
                "vcd_invoked": False,
                "pa2_invoked": False,
                "reason_code": "guard_passthrough",
                "ocr_warning": False,
                "tau": None,
            }
            routed.append(out_rec)
            continue

        if status != "completed":
            out_rec["stage2_routing"] = {
                "preset": preset,
                "action_source": "guard_passthrough",
                "verified_decision": None,
                "baseline_pred": None,
                "cal_score": None,
                "risk_zone": "RED_NEEDS_REVIEW",
                "vcd_invoked": False,
                "pa2_invoked": False,
                "ocr_evidence_tier": "none",
                "guard_reason": "technical_error",
                "recovered_format_violation": False,
            }
            out_rec["routing_decision"] = {
                "policy": preset,
                "selected_source": "baseline",
                "vcd_invoked": False,
                "pa2_invoked": False,
                "reason_code": "guard_passthrough",
                "ocr_warning": False,
                "tau": None,
            }
            routed.append(out_rec)
            continue

        # Tier 0.5: Zero-GPU visual format_violation logit recovery (never invokes VCD or PA-2; fail-closed on missing/low prob mass).
        if parsed_base is None:
            m_try = _extract_finite_margin(out_rec)
            if m_try is None:
                out_rec["stage2_routing"] = {
                    "preset": preset,
                    "action_source": "guard_passthrough",
                    "verified_decision": None,
                    "baseline_pred": None,
                    "cal_score": None,
                    "risk_zone": "RED_NEEDS_REVIEW",
                    "vcd_invoked": False,
                    "pa2_invoked": False,
                    "ocr_evidence_tier": "none",
                    "guard_reason": "format_violation",
                    "recovered_format_violation": False,
                }
                out_rec["routing_decision"] = {
                    "policy": preset,
                    "selected_source": "baseline",
                    "vcd_invoked": False,
                    "pa2_invoked": False,
                    "reason_code": "guard_passthrough",
                    "ocr_warning": False,
                    "tau": None,
                }
                routed.append(out_rec)
                continue
            prob_mass = _extract_raw_prob_mass(out_rec)
            force_red_low_mass = prob_mass is None or prob_mass < STAGE3_LOW_PROB_MASS_MIN
            sc_fmt = round(m_try - b_base, 6)
            dec_fmt = "yes" if sc_fmt >= 0.0 else "no"
            zone_fmt = (
                "RED_NEEDS_REVIEW"
                if force_red_low_mass
                else risk_zone_from_score(abs(sc_fmt), green_min=green_min, yellow_min=yellow_min)
            )
            out_rec["raw_response"] = "Yes" if dec_fmt == "yes" else "No"
            out_rec["yes_no_probs"] = None
            out_rec["stage2_routing"] = {
                "preset": preset,
                "action_source": "format_violation_logit_recovery",
                "verified_decision": dec_fmt,
                "baseline_pred": None,
                "cal_score": sc_fmt,
                "risk_zone": zone_fmt,
                "vcd_invoked": False,
                "pa2_invoked": False,
                "ocr_evidence_tier": "none",
                "guard_reason": "format_violation_low_prob_mass" if force_red_low_mass else None,
                "recovered_format_violation": True,
            }
            out_rec["routing_decision"] = {
                "policy": preset,
                "selected_source": "baseline",
                "vcd_invoked": False,
                "pa2_invoked": False,
                "reason_code": "format_violation_logit_recovery",
                "ocr_warning": False,
                "tau": None,
            }
            routed.append(out_rec)
            continue

        # Tier 1: OCR / PA-2 (strictly v in {1, 2} and sub in {"ocr", "table"}; NEVER "chart")
        ocr_tier = "none"
        ocr_inferred: str | None = None
        if sub in {"ocr", "table"}:
            ocr_tier, ocr_inferred, _ = _classify_ocr_tier(ocr_by_id.get(sid), parsed_base)

        action_source: str | None = None
        verified_decision: str | None = None
        cal_score: float | None = None
        risk_zone: str | None = None
        vcd_invoked = False
        pa2_invoked = False

        if sub in {"ocr", "table"}:
            if preset == "S3_FastVCD_PA2":
                if ocr_tier == "structural_positive" and ocr_inferred in {"yes", "no"}:
                    action_source = "ocr_u4_structural"
                    verified_decision = ocr_inferred
                    cal_score = None
                    risk_zone = risk_zone_from_score(
                        None, is_ocr_verified=True, green_min=green_min, yellow_min=yellow_min
                    )
                else:
                    m_pa2 = _extract_finite_margin(pa2_by_id.get(sid))
                    if m_pa2 is not None:
                        sc = m_pa2 - b_pa2
                        action_source = "pa2_ocr_grounded_prompt"
                        verified_decision = "yes" if sc >= 0.0 else "no"
                        cal_score = round(sc, 6)
                        pa2_invoked = True
                        risk_zone = risk_zone_from_score(
                            abs(sc), green_min=green_min, yellow_min=yellow_min
                        )
                    elif ocr_tier == "entity_positive" and ocr_inferred in {"yes", "no"}:
                        action_source = "ocr_u4_positive_evidence"
                        verified_decision = ocr_inferred
                        cal_score = None
                        risk_zone = risk_zone_from_score(
                            None, is_ocr_verified=True, green_min=green_min, yellow_min=yellow_min
                        )
            else:
                if ocr_tier in {"structural_positive", "entity_positive"} and ocr_inferred in {"yes", "no"}:
                    action_source = "ocr_u4_positive_evidence"
                    verified_decision = ocr_inferred
                    cal_score = None
                    risk_zone = risk_zone_from_score(
                        None, is_ocr_verified=True, green_min=green_min, yellow_min=yellow_min
                    )

        # Tier 2: Missing/non-finite baseline margin fallback
        if action_source is None:
            m_base = _extract_finite_margin(out_rec)
            if m_base is None:
                out_rec["stage2_routing"] = {
                    "preset": preset,
                    "action_source": "degraded_passthrough",
                    "verified_decision": parsed_base,
                    "baseline_pred": parsed_base,
                    "cal_score": None,
                    "risk_zone": "RED_NEEDS_REVIEW",
                    "vcd_invoked": False,
                    "pa2_invoked": False,
                    "ocr_evidence_tier": ocr_tier,
                    "guard_reason": "missing_or_nonfinite_margin",
                    "recovered_format_violation": False,
                }
                out_rec["routing_decision"] = {
                    "policy": preset,
                    "selected_source": "baseline",
                    "vcd_invoked": False,
                    "pa2_invoked": False,
                    "reason_code": "degraded_passthrough",
                    "ocr_warning": ocr_tier in {"structural_positive", "entity_positive"},
                    "tau": None,
                }
                routed.append(out_rec)
                continue

            # Tier 3: C1-Bal calibrated margin + Clamped Selective VCD
            m_cal = m_base - b_base
            m_vcd = _clamp_vcd_margin(_extract_finite_margin(vcd_by_id.get(sid)), limit=clamp_limit)
            if delta > 0.0 and abs(m_cal) <= delta and m_vcd is not None:
                sc = 0.5 * m_cal + 0.5 * (m_vcd - b_vcd)
                action_source = "esel_selective_vcd"
                verified_decision = "yes" if sc >= 0.0 else "no"
                cal_score = round(sc, 6)
                vcd_invoked = True
            else:
                action_source = "c1_dev_calibrated"
                verified_decision = "yes" if m_cal >= 0.0 else "no"
                cal_score = round(m_cal, 6)
                vcd_invoked = False
            risk_zone = risk_zone_from_score(abs(cal_score), green_min=green_min, yellow_min=yellow_min)

        assert action_source is not None and verified_decision in {"yes", "no"} and risk_zone is not None
        out_rec["raw_response"] = "Yes" if verified_decision == "yes" else "No"
        if (
            action_source
            in {
                "ocr_u4_structural",
                "ocr_u4_positive_evidence",
                "esel_selective_vcd",
                "pa2_ocr_grounded_prompt",
            }
            or verified_decision != parsed_base
        ):
            out_rec["yes_no_probs"] = None

        if action_source in {"ocr_u4_structural", "ocr_u4_positive_evidence"}:
            legacy_source = "ocr_override"
        elif action_source == "esel_selective_vcd":
            legacy_source = "vcd"
        elif action_source == "pa2_ocr_grounded_prompt":
            legacy_source = "pa2_ocr_grounded"
        else:
            legacy_source = "baseline"

        out_rec["stage2_routing"] = {
            "preset": preset,
            "action_source": action_source,
            "verified_decision": verified_decision,
            "baseline_pred": parsed_base,
            "cal_score": cal_score,
            "risk_zone": risk_zone,
            "vcd_invoked": vcd_invoked,
            "pa2_invoked": pa2_invoked,
            "ocr_evidence_tier": ocr_tier,
            "guard_reason": None,
            "recovered_format_violation": False,
        }
        out_rec["routing_decision"] = {
            "policy": preset,
            "selected_source": legacy_source,
            "vcd_invoked": vcd_invoked,
            "pa2_invoked": pa2_invoked,
            "reason_code": action_source,
            "ocr_warning": ocr_tier in {"structural_positive", "entity_positive"},
            "tau": None,
        }
        routed.append(out_rec)

    return routed


def fit_stage3_params_on_dev(
    baseline_records: Sequence[Mapping[str, Any]],
    dataset_samples: Mapping[str, Any] | Sequence[Any],
    splits: SplitAssignment,
    *,
    vcd_records: Sequence[Mapping[str, Any]] | None = None,
    ocr_results: Sequence[Mapping[str, Any]] | None = None,
    pa2_records: Sequence[Mapping[str, Any]] | None = None,
    vcd_clamp: float = STAGE3_VCD_MARGIN_CLAMP,
    reg_lambda: float = C1_BAL_REG_LAMBDA,
    eb_kappa_pa2: float = EB_KAPPA_PA2,
) -> dict[str, Any]:
    clamp_lim = _require_finite_float(vcd_clamp, "vcd_clamp", strictly_positive=True)
    lam = _require_finite_float(reg_lambda, "reg_lambda", min_value=0.0)
    kappa = _require_finite_float(eb_kappa_pa2, "eb_kappa_pa2", min_value=0.0)
    if not baseline_records:
        raise ValueError("Cannot fit Stage 3 parameters on empty baseline_records")
    _, vcd_by_id, ocr_by_id, pa2_by_id, _ = _validate_stage2_inputs(
        baseline_records,
        vcd_records=vcd_records,
        ocr_results=ocr_results,
        pa2_records=pa2_records,
    )
    gt_raw = _build_ground_truth_map(dataset_samples)
    dev_base = [r for r in baseline_records if _split_for_record(r, splits) == "dev"]
    if not dev_base:
        raise ValueError("Cannot fit Stage 3 parameters on empty dev split")

    dev_gt_norm: dict[str, str] = {}
    for rec in dev_base:
        sid = str(rec["sample_id"])
        if sid not in gt_raw:
            raise ValueError(f"Missing ground-truth answer for dev sample {sid!r}")
        dev_gt_norm[sid] = _normalize_gt_label(gt_raw[sid], sid)

    base_pairs: list[tuple[float, str]] = []
    vcd_pairs: list[tuple[float, str]] = []
    pa2_pairs: list[tuple[float, str]] = []
    for rec in dev_base:
        sid = str(rec["sample_id"])
        if int(rec["visual_input"]) == 0 or _is_source_label_conflict(rec):
            continue
        gt = dev_gt_norm[sid]
        m_base = _extract_finite_margin(rec)
        if m_base is not None:
            base_pairs.append((m_base, gt))
        m_vcd = _clamp_vcd_margin(_extract_finite_margin(vcd_by_id.get(sid)), limit=clamp_lim)
        if m_vcd is not None:
            vcd_pairs.append((m_vcd, gt))
        sub = str(rec.get("subcategory") or "").strip().lower()
        if sub in {"ocr", "table"}:
            m_pa2 = _extract_finite_margin(pa2_by_id.get(sid))
            if m_pa2 is not None:
                pa2_pairs.append((m_pa2, gt))

    b_base = _fit_bias_c1_bal(base_pairs, reg_lambda=lam)
    vcd_dev_available = len(vcd_pairs) > 0
    b_vcd = _fit_bias_c1_bal(vcd_pairs, reg_lambda=lam) if vcd_dev_available else 0.0
    pa2_dev_available = len(pa2_pairs) > 0
    b_pa2_mle = _fit_bias_c1_bal(pa2_pairs, reg_lambda=lam) if pa2_dev_available else b_base
    b_pa2 = _shrink_pa2_bias_eb(b_pa2_mle, b_base, n_pa2=len(pa2_pairs), kappa=kappa)

    best_delta = 0.0
    if vcd_dev_available:
        best_key: tuple[float, float, float] | None = None
        for d in DELTA_GRID:
            cand_params = {"b0": 0.0, "b_base": b_base, "b_vcd": b_vcd, "delta": d, "b_pa2": b_pa2}
            routed_dev = _route_stage3_with_maps(
                dev_base,
                cand_params,
                preset="S3_C1Bal_O_pos",
                vcd_by_id=vcd_by_id,
                ocr_by_id=ocr_by_id,
                pa2_by_id={},
                vcd_clamp=clamp_lim,
            )
            _, summary = classify_contract_a(
                routed_dev, dev_gt_norm, split_assignment=splits, strict_contract_a=False
            )
            key = (float(summary["clean_metrics"]["qAcc"]), -float(d), float(summary["clean_metrics"]["aAcc"]))
            if best_key is None or key > best_key:
                best_key = key
                best_delta = float(d)

    return {
        "b0": 0.0,
        "b_base": b_base,
        "b_vcd": b_vcd,
        "delta": best_delta,
        "b_pa2": b_pa2,
        "b_pa2_mle": b_pa2_mle,
        "c1_bal_reg_lambda": lam,
        "eb_kappa_pa2": kappa,
        "vcd_margin_clamp": clamp_lim,
        "vcd_dev_available": vcd_dev_available,
        "pa2_dev_available": pa2_dev_available,
        "dev_counts": {
            "total_dev": len(dev_base),
            "visual_base_fitted": len(base_pairs),
            "visual_vcd_fitted": len(vcd_pairs),
            "visual_pa2_fitted": len(pa2_pairs),
        },
    }


def route_stage3_records(
    baseline_records: Sequence[Mapping[str, Any]],
    params: Mapping[str, Any],
    *,
    preset: str = "S3_C1Bal_O_pos",
    vcd_records: Sequence[Mapping[str, Any]] | None = None,
    ocr_results: Sequence[Mapping[str, Any]] | None = None,
    pa2_records: Sequence[Mapping[str, Any]] | None = None,
    green_min: float = U5_DEFAULT_GREEN_MIN,
    yellow_min: float = U5_DEFAULT_YELLOW_MIN,
    vcd_clamp: float | None = None,
) -> list[dict[str, Any]]:
    _, vcd_by_id, ocr_by_id, pa2_by_id, _ = _validate_stage2_inputs(
        baseline_records,
        vcd_records=vcd_records,
        ocr_results=ocr_results,
        pa2_records=pa2_records,
    )
    return _route_stage3_with_maps(
        baseline_records,
        params,
        preset=preset,
        vcd_by_id=vcd_by_id,
        ocr_by_id=ocr_by_id,
        pa2_by_id=pa2_by_id,
        green_min=green_min,
        yellow_min=yellow_min,
        vcd_clamp=vcd_clamp,
    )


def _evaluate_stage3_slice(
    routed_records: Sequence[Mapping[str, Any]],
    base_causes_slice: Sequence[Mapping[str, Any]],
    gt_map: Mapping[str, Any],
    splits: SplitAssignment,
    *,
    vcd_by_id: Mapping[str, Mapping[str, Any]],
    pa2_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    if not routed_records:
        out = _evaluate_stage2_slice(
            routed_records, base_causes_slice, gt_map, splits, vcd_by_id=vcd_by_id, pa2_by_id=pa2_by_id
        )
        out["yes_rate"] = 0.0
        out["aurc"] = 0.0
        out["e_aurc"] = 0.0
        out["recovered_format_violations"] = 0
        out["recovered_format_correct"] = 0
        out["recovered_format_wrong"] = 0
        return out

    cand_causes, cand_summary = classify_contract_a(
        routed_records, gt_map, split_assignment=splits, strict_contract_a=False
    )
    trans = _compute_transitions(base_causes_slice, cand_causes)
    bal_acc, mcc = _compute_bal_acc_and_mcc(cand_causes)
    causes_by_id = {c["sample_id"]: c for c in cand_causes}

    visual_rows = [r for r in routed_records if int(r["visual_input"]) > 0]
    vcd_invoked = 0
    pa2_invoked = 0
    extra_gpu_ms = 0.0
    v0_violations = 0
    chart_violations = 0
    recovered_fmt_count = 0
    action_counts: Counter[str] = Counter()
    zone_stats: dict[str, dict[str, int]] = {
        z: {"count": 0, "scored": 0, "correct": 0}
        for z in ("GREEN_VERIFIED", "GREEN_AUTO_ACCEPT", "YELLOW_MITIGATE", "RED_NEEDS_REVIEW")
    }

    for rec in routed_records:
        sid = str(rec["sample_id"])
        vis = int(rec["visual_input"])
        sub = str(rec.get("subcategory") or "").strip().lower()
        s2 = rec.get("stage2_routing")
        if isinstance(s2, Mapping):
            act = str(s2.get("action_source", "baseline"))
            action_counts[act] += 1
            if bool(s2.get("recovered_format_violation")):
                recovered_fmt_count += 1
            if bool(s2.get("vcd_invoked")):
                vcd_invoked += 1
                v_rec = vcd_by_id.get(sid)
                if isinstance(v_rec, Mapping) and isinstance(v_rec.get("elapsed_ms"), (int, float)):
                    extra_gpu_ms += float(v_rec["elapsed_ms"])
            if bool(s2.get("pa2_invoked")):
                pa2_invoked += 1
                p_rec = pa2_by_id.get(sid)
                if isinstance(p_rec, Mapping) and isinstance(p_rec.get("elapsed_ms"), (int, float)):
                    extra_gpu_ms += float(p_rec["elapsed_ms"])
            if vis == 0 and (
                act != "guard_passthrough"
                or bool(s2.get("vcd_invoked"))
                or bool(s2.get("pa2_invoked"))
                or s2.get("risk_zone") != "GUARD_UNTOUCHED"
            ):
                v0_violations += 1
            if sub == "chart" and (
                act in {"ocr_u4_structural", "ocr_u4_positive_evidence", "pa2_ocr_grounded_prompt"}
                or bool(s2.get("pa2_invoked"))
            ):
                chart_violations += 1
            if vis > 0:
                zone = str(s2.get("risk_zone", "RED_NEEDS_REVIEW"))
                if zone in zone_stats:
                    zone_stats[zone]["count"] += 1
                    c_row = causes_by_id.get(sid)
                    if (
                        c_row is not None
                        and not _is_source_label_conflict(rec)
                        and not c_row["is_technical_error"]
                        and not c_row["is_format_violation"]
                        and c_row["is_correct"] is not None
                    ):
                        zone_stats[zone]["scored"] += 1
                        if c_row["is_correct"]:
                            zone_stats[zone]["correct"] += 1

    risk_zones_visual: dict[str, dict[str, Any]] = {
        z: {
            "count": st["count"],
            "scored": st["scored"],
            "correct": st["correct"],
            "accuracy": round(st["correct"] / st["scored"], 6) if st["scored"] > 0 else None,
        }
        for z, st in zone_stats.items()
    }

    # Baseline format_violation has is_correct == False (0).
    # Recovering it correctly is (0 -> 1) => fixed += 1; recovering it wrongly is (0 -> 0) => both_wrong, NOT broken!
    base_by_id = {c["sample_id"]: c for c in base_causes_slice}
    fmt_fixed = fmt_wrong = 0
    for sid, bc in base_by_id.items():
        cc = causes_by_id[sid]
        if bc["is_format_violation"] and not cc["is_format_violation"] and not cc["is_technical_error"]:
            if cc["is_correct"]:
                fmt_fixed += 1
            else:
                fmt_wrong += 1

    fixed = int(trans["fixed"]) + fmt_fixed
    broken = int(trans["broken"])
    valid_preds = [
        c["parsed_pred"]
        for c in cand_causes
        if not c["is_technical_error"] and not c["is_format_violation"] and c["parsed_pred"] in {"yes", "no"}
    ]
    yes_rate = round(sum(1 for p in valid_preds if p == "yes") / len(valid_preds), 6) if valid_preds else 0.0
    aurc, e_aurc = _compute_aurc_metrics(routed_records, causes_by_id)

    return {
        "total_records": len(routed_records),
        "visual_count": len(visual_rows),
        "qAcc": round(float(cand_summary["metrics"]["qAcc"]), 6),
        "fAcc": round(float(cand_summary["metrics"]["fAcc"]), 6),
        "aAcc": round(float(cand_summary["metrics"]["aAcc"]), 6),
        "clean_qAcc": round(float(cand_summary["clean_metrics"]["qAcc"]), 6),
        "clean_fAcc": round(float(cand_summary["clean_metrics"]["fAcc"]), 6),
        "clean_aAcc": round(float(cand_summary["clean_metrics"]["aAcc"]), 6),
        "bal_acc": bal_acc,
        "mcc": mcc,
        "yes_rate": yes_rate,
        "fixed": fixed,
        "broken": broken,
        "net": fixed - broken,
        "mcnemar_p": _mcnemar_exact_two_sided(fixed, broken),
        "aurc": aurc,
        "e_aurc": e_aurc,
        "recovered_format_violations": recovered_fmt_count,
        "recovered_format_correct": fmt_fixed,
        "recovered_format_wrong": fmt_wrong,
        "vcd_invoked_count": vcd_invoked,
        "pa2_invoked_count": pa2_invoked,
        "extra_gpu_ms": round(extra_gpu_ms, 3),
        "v0_violations": v0_violations,
        "chart_ocr_or_pa2_violations": chart_violations,
        "action_counts": dict(sorted(action_counts.items())),
        "risk_zones_visual": risk_zones_visual,
    }


def _build_dev_oof_routed_stage3(
    dev_base: Sequence[Mapping[str, Any]],
    gt_map: Mapping[str, Any],
    *,
    vcd_by_id: Mapping[str, Mapping[str, Any]],
    ocr_by_id: Mapping[str, Mapping[str, Any]],
    pa2_by_id: Mapping[str, Mapping[str, Any]],
    oof_folds: int,
    green_min: float,
    yellow_min: float,
    vcd_clamp: float,
    reg_lambda: float = C1_BAL_REG_LAMBDA,
    eb_kappa_pa2: float = EB_KAPPA_PA2,
) -> dict[str, list[dict[str, Any]]]:
    dev_groups = sorted({canonical_group_id(r) for r in dev_base})
    k = max(2, min(int(oof_folds), len(dev_groups))) if len(dev_groups) >= 2 else 1
    out_by_preset: dict[str, dict[str, dict[str, Any]]] = {p: {} for p in STAGE3_PRESETS}

    if k == 1:
        zero_params = {"b0": 0.0, "b_base": 0.0, "b_vcd": 0.0, "delta": 0.0, "b_pa2": 0.0}
        for preset in STAGE3_PRESETS:
            routed = _route_stage3_with_maps(
                dev_base, zero_params, preset=preset,
                vcd_by_id=vcd_by_id, ocr_by_id=ocr_by_id, pa2_by_id=pa2_by_id,
                green_min=green_min, yellow_min=yellow_min, vcd_clamp=vcd_clamp,
            )
            for row in routed:
                out_by_preset[preset][str(row["sample_id"])] = row
    else:
        for fold_idx in range(k):
            val_groups = {g for i, g in enumerate(dev_groups) if i % k == fold_idx}
            train_groups = set(dev_groups) - val_groups
            train_rows = [r for r in dev_base if canonical_group_id(r) in train_groups]
            val_rows = [r for r in dev_base if canonical_group_id(r) in val_groups]
            fold_split = SplitAssignment(
                schema_version="1.0",
                seed=42,
                dev_ratio=0.0,
                dev_group_ids=tuple(sorted(train_groups)),
                test_group_ids=tuple(sorted(val_groups)),
                group_to_split={
                    **{g: "dev" for g in train_groups},
                    **{g: "test" for g in val_groups},
                },
                sample_to_split={
                    **{str(r["sample_id"]): "dev" for r in train_rows},
                    **{str(r["sample_id"]): "test" for r in val_rows},
                },
                strata_summary={},
            )
            train_ids = {str(r["sample_id"]) for r in train_rows}
            fold_params = fit_stage3_params_on_dev(
                train_rows,
                gt_map,
                fold_split,
                vcd_records=[vcd_by_id[s] for s in train_ids if s in vcd_by_id] or None,
                ocr_results=[ocr_by_id[s] for s in train_ids if s in ocr_by_id] or None,
                pa2_records=[pa2_by_id[s] for s in train_ids if s in pa2_by_id] or None,
                vcd_clamp=vcd_clamp,
                reg_lambda=reg_lambda,
                eb_kappa_pa2=eb_kappa_pa2,
            )
            for preset in STAGE3_PRESETS:
                routed_val = _route_stage3_with_maps(
                    val_rows,
                    fold_params,
                    preset=preset,
                    vcd_by_id=vcd_by_id,
                    ocr_by_id=ocr_by_id,
                    pa2_by_id=pa2_by_id,
                    green_min=green_min,
                    yellow_min=yellow_min,
                    vcd_clamp=vcd_clamp,
                )
                for row in routed_val:
                    out_by_preset[preset][str(row["sample_id"])] = row

    return {
        preset: [out_by_preset[preset][str(r["sample_id"])] for r in dev_base]
        for preset in STAGE3_PRESETS
    }


def build_stage3_mitigation_report(
    baseline_records: Sequence[Mapping[str, Any]],
    dataset_samples: Mapping[str, Any] | Sequence[Any],
    splits: SplitAssignment,
    *,
    vcd_records: Sequence[Mapping[str, Any]] | None = None,
    ocr_results: Sequence[Mapping[str, Any]] | None = None,
    pa2_records: Sequence[Mapping[str, Any]] | None = None,
    include_dev_oof: bool = True,
    oof_folds: int = 5,
    green_min: float = U5_DEFAULT_GREEN_MIN,
    yellow_min: float = U5_DEFAULT_YELLOW_MIN,
    vcd_clamp: float = STAGE3_VCD_MARGIN_CLAMP,
    reg_lambda: float = C1_BAL_REG_LAMBDA,
    eb_kappa_pa2: float = EB_KAPPA_PA2,
    eval_test: bool = True,
) -> dict[str, Any]:
    if not baseline_records:
        raise ValueError("Cannot build Stage 3 mitigation report from empty baseline_records")
    _, vcd_by_id, ocr_by_id, pa2_by_id, _ = _validate_stage2_inputs(
        baseline_records,
        vcd_records=vcd_records,
        ocr_results=ocr_results,
        pa2_records=pa2_records,
    )
    gt_map = _build_ground_truth_map(dataset_samples)
    dev_params = fit_stage3_params_on_dev(
        baseline_records,
        gt_map,
        splits,
        vcd_records=vcd_records,
        ocr_results=ocr_results,
        pa2_records=pa2_records,
        vcd_clamp=vcd_clamp,
        reg_lambda=reg_lambda,
        eb_kappa_pa2=eb_kappa_pa2,
    )

    dev_base = [r for r in baseline_records if _split_for_record(r, splits) == "dev"]
    test_base = [r for r in baseline_records if _split_for_record(r, splits) == "test"] if eval_test else []
    base_causes_dev, _ = classify_contract_a(
        dev_base, gt_map, split_assignment=splits, strict_contract_a=False
    )
    base_causes_test = (
        classify_contract_a(test_base, gt_map, split_assignment=splits, strict_contract_a=False)[0]
        if eval_test
        else []
    )
    base_causes_overall = (
        classify_contract_a(baseline_records, gt_map, split_assignment=splits, strict_contract_a=False)[0]
        if eval_test
        else []
    )

    oof_dev_by_preset: dict[str, list[dict[str, Any]]] | None = None
    if include_dev_oof and dev_base:
        oof_dev_by_preset = _build_dev_oof_routed_stage3(
            dev_base,
            gt_map,
            vcd_by_id=vcd_by_id,
            ocr_by_id=ocr_by_id,
            pa2_by_id=pa2_by_id,
            oof_folds=oof_folds,
            green_min=green_min,
            yellow_min=yellow_min,
            vcd_clamp=vcd_clamp,
            reg_lambda=reg_lambda,
            eb_kappa_pa2=eb_kappa_pa2,
        )

    presets_out: dict[str, dict[str, Any]] = {}
    base_target_rows = baseline_records if eval_test else dev_base
    base_s2_rows = _make_baseline_stage2_records(
        base_target_rows, green_min=green_min, yellow_min=yellow_min
    )
    base_s2_dev = [r for r in base_s2_rows if _split_for_record(r, splits) == "dev"]
    base_s2_test = [r for r in base_s2_rows if _split_for_record(r, splits) == "test"] if eval_test else []
    base_dev_eval = _evaluate_stage3_slice(
        base_s2_dev, base_causes_dev, gt_map, splits, vcd_by_id=vcd_by_id, pa2_by_id=pa2_by_id
    )
    base_entry: dict[str, Any] = {"dev": base_dev_eval}
    if include_dev_oof and dev_base:
        base_entry["dev_oof"] = deepcopy(base_dev_eval)
    if eval_test:
        base_entry["test"] = _evaluate_stage3_slice(
            base_s2_test, base_causes_test, gt_map, splits, vcd_by_id=vcd_by_id, pa2_by_id=pa2_by_id
        )
        if include_dev_oof:
            base_entry["full_honest"] = _evaluate_stage3_slice(
                base_s2_rows, base_causes_overall, gt_map, splits, vcd_by_id=vcd_by_id, pa2_by_id=pa2_by_id
            )
    presets_out["baseline"] = base_entry

    for preset in STAGE3_PRESETS:
        routed_rows = _route_stage3_with_maps(
            base_target_rows,
            dev_params,
            preset=preset,
            vcd_by_id=vcd_by_id,
            ocr_by_id=ocr_by_id,
            pa2_by_id=pa2_by_id,
            green_min=green_min,
            yellow_min=yellow_min,
            vcd_clamp=vcd_clamp,
        )
        routed_dev = [r for r in routed_rows if _split_for_record(r, splits) == "dev"]
        routed_test = [r for r in routed_rows if _split_for_record(r, splits) == "test"] if eval_test else []
        entry: dict[str, Any] = {
            "dev": _evaluate_stage3_slice(
                routed_dev, base_causes_dev, gt_map, splits, vcd_by_id=vcd_by_id, pa2_by_id=pa2_by_id
            ),
        }
        if include_dev_oof and oof_dev_by_preset is not None:
            entry["dev_oof"] = _evaluate_stage3_slice(
                oof_dev_by_preset[preset],
                base_causes_dev,
                gt_map,
                splits,
                vcd_by_id=vcd_by_id,
                pa2_by_id=pa2_by_id,
            )
        if eval_test:
            entry["test"] = _evaluate_stage3_slice(
                routed_test, base_causes_test, gt_map, splits, vcd_by_id=vcd_by_id, pa2_by_id=pa2_by_id
            )
            if include_dev_oof and oof_dev_by_preset is not None:
                oof_map = {str(r["sample_id"]): r for r in oof_dev_by_preset[preset]}
                test_map = {str(r["sample_id"]): r for r in routed_test}
                full_honest_rows = [
                    oof_map[str(r["sample_id"])] if str(r["sample_id"]) in oof_map else test_map[str(r["sample_id"])]
                    for r in baseline_records
                ]
                entry["full_honest"] = _evaluate_stage3_slice(
                    full_honest_rows,
                    base_causes_overall,
                    gt_map,
                    splits,
                    vcd_by_id=vcd_by_id,
                    pa2_by_id=pa2_by_id,
                )
        presets_out[preset] = entry

    first = baseline_records[0]
    return {
        "schema_version": "3.0",
        "stage": "stage3a_core",
        "default_preset": "S3_C1Bal_O_pos",
        "opt_in_preset": "S3_FastVCD_PA2",
        "model": {
            "id": str(first.get("model_id", "")),
            "revision": str(first.get("model_revision", "")),
        },
        "baseline_run_id": str(first.get("run_id", "")),
        "u5_thresholds": {
            "green_min": float(green_min),
            "yellow_min": float(yellow_min),
        },
        "dev_params": dev_params,
        "oof_folds": int(oof_folds) if include_dev_oof else 0,
        "eval_test": bool(eval_test),
        "presets": presets_out,
    }


def render_stage3_mitigation_markdown(report: Mapping[str, Any]) -> str:
    model = report["model"]
    dp = report["dev_params"]

    def pct(val: float | None) -> str:
        return "N/A" if val is None else f"{val * 100:.2f}%"

    lines = [
        f"# Stage 3A Core Mitigation Report — {model['id']}",
        "",
        f"- **Model revision:** `{model['revision']}`",
        f"- **Default preset:** `{report['default_preset']}` | **Opt-in preset:** `{report['opt_in_preset']}`",
        f"- **Dev-fitted params (C1-Bal λ={dp.get('c1_bal_reg_lambda', C1_BAL_REG_LAMBDA)}, EB κ={dp.get('eb_kappa_pa2', EB_KAPPA_PA2)}, VCD clamp=±{dp.get('vcd_margin_clamp', STAGE3_VCD_MARGIN_CLAMP)}):** "
        f"`b_base={dp['b_base']:+.2f}`, `b_vcd={dp['b_vcd']:+.2f}`, `delta={dp['delta']:.2f}`, "
        f"`b_pa2={dp['b_pa2']:+.4f}` (MLE `{dp.get('b_pa2_mle', dp['b_pa2']):+.2f}`)",
        "",
    ]

    def _append_table(title: str, split_key: str) -> None:
        if split_key not in report["presets"]["S3_C1Bal_O_pos"]:
            return
        lines.extend([
            f"## {title}",
            "",
            "| Preset | qAcc | fAcc | aAcc | BalAcc | MCC | Yes-rate | Fixed | Broken | Net | McNemar p | AURC | E-AURC | FmtRec (OK/Wrong) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for name in ("baseline",) + STAGE3_PRESETS:
            s = report["presets"][name][split_key]
            fmt_str = f"{s['recovered_format_violations']} ({s.get('recovered_format_correct', 0)}/{s.get('recovered_format_wrong', 0)})"
            lines.append(
                f"| `{name}` | {pct(s['qAcc'])} | {pct(s['fAcc'])} | {pct(s['aAcc'])} | "
                f"{pct(s['bal_acc'])} | {s['mcc']:.4f} | {pct(s['yes_rate'])} | {s['fixed']} | {s['broken']} | "
                f"{s['net']:+d} | {s['mcnemar_p']:.4g} | {s['aurc']:.4f} | {s['e_aurc']:.4f} | {fmt_str} |"
            )
        lines.append("")

    oof_k = int(report.get("oof_folds", 5)) or 5
    if "dev_oof" in report["presets"]["S3_C1Bal_O_pos"]:
        _append_table(f"1. Dev {oof_k}-Fold Group-OOF Comparison", "dev_oof")
    elif not report.get("eval_test", True):
        _append_table("1. In-Sample Dev Comparison (--no-oof)", "dev")
    _append_table("2. Frozen Test Split Comparison", "test")
    _append_table("3. Full Honest Comparison (Dev OOF + Frozen Test)", "full_honest")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Dev-calibrated Selective VCD, OCR-Override, and Stage 2 Option A mitigation router for HallusionBench."
    )
    parser.add_argument("--stage2", action="store_true", help="Run Stage 2 Option A mitigation engine instead of Stage 1")
    parser.add_argument("--stage3", action="store_true", help="Run Stage 3A Core mitigation engine (C1-Bal + EB PA-2 + FmtRec + VCD Clamp)")
    parser.add_argument("--dev-only", action="store_true", help="Stage 3 only: evaluate dev/dev_oof only without touching Frozen Test")
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline Contract A JSONL")
    parser.add_argument("--vcd", type=Path, default=None, help="VCD Contract D JSONL (required in Stage 1; optional/partial in Stage 2)")
    parser.add_argument("--detector", type=Path, default=None, help="Detector Contract E JSONL (required in Stage 1; unused in Stage 2)")
    parser.add_argument("--ocr", type=Path, default=None, help="OCR v2 results JSONL (required in Stage 1; optional in Stage 2)")
    parser.add_argument("--pa2", type=Path, default=None, help="Optional PA-2 OCR-grounded JSONL (Stage 2)")
    parser.add_argument("--perturb", type=Path, default=None, help="Optional Contract B perturbation JSONL for P08 b0 (Stage 2)")
    parser.add_argument("--dataset", type=Path, required=True, help="HallusionBench.json")
    parser.add_argument("--splits", type=Path, required=True, help="Frozen Dev/Test splits_v1.json")
    parser.add_argument("--output-json", type=Path, required=True, help="Output JSON report path")
    parser.add_argument("--output-md", type=Path, default=None, help="Optional Markdown report path")
    parser.add_argument("--routed-out", type=Path, default=None, help="Optional routed JSONL output path")
    parser.add_argument(
        "--routed-policy",
        choices=("prob_gated_vcd", "hybrid_ocr_override_table_only", "hybrid_ocr_override_ocr_and_table", "hybrid_ocr_warning_only"),
        default="hybrid_ocr_override_ocr_and_table",
        help="Stage 1 policy to materialize when --routed-out is provided",
    )
    parser.add_argument(
        "--preset",
        choices=STAGE2_PRESETS + STAGE3_PRESETS,
        default=None,
        help="Stage 2 or Stage 3 preset to materialize when --routed-out is provided",
    )
    parser.add_argument(
        "--export-selective-vcd-ids",
        type=Path,
        default=None,
        help="Optional JSON path to export Stage 2 Selective VCD candidate sample_ids for Test split",
    )
    parser.add_argument("--u5-green-min", type=float, default=U5_DEFAULT_GREEN_MIN, help="U5 GREEN_AUTO_ACCEPT |cal_score| threshold")
    parser.add_argument("--u5-yellow-min", type=float, default=U5_DEFAULT_YELLOW_MIN, help="U5 YELLOW_MITIGATE |cal_score| threshold")
    parser.add_argument("--no-oof", action="store_true", help="Skip 5-fold group Dev OOF computation in Stage 2 or Stage 3 report")
    parser.add_argument("--detector-mode", choices=("single_sample", "paired_audit"), default="single_sample")
    parser.add_argument("--max-vcd-call-rate", type=float, default=0.60)
    args = parser.parse_args(argv)

    try:
        if args.stage2 and args.stage3:
            parser.error("Cannot combine --stage2 and --stage3")
        if args.dev_only and not args.stage3:
            parser.error("--dev-only is only supported with --stage3")
        if args.stage3:
            preset_s3 = args.preset or "S3_C1Bal_O_pos"
            if preset_s3 not in STAGE3_PRESETS:
                parser.error(f"--stage3 requires --preset in {list(STAGE3_PRESETS)}, got {preset_s3!r}")
            guard_distinct_paths(
                [args.baseline, args.vcd, args.ocr, args.pa2, args.dataset, args.splits],
                [args.output_json, args.output_md, args.routed_out, args.export_selective_vcd_ids],
            )
            base = read_jsonl(args.baseline)
            vcd = read_jsonl(args.vcd) if args.vcd is not None else None
            ocr = read_jsonl(args.ocr) if args.ocr is not None else None
            pa2 = read_jsonl(args.pa2) if args.pa2 is not None else None
            eval_map = HallusionBenchDatasetAdapter().load_evaluation_map(args.dataset)
            splits = load_splits_json(args.splits)

            report = build_stage3_mitigation_report(
                base,
                eval_map,
                splits,
                vcd_records=vcd,
                ocr_results=ocr,
                pa2_records=pa2,
                include_dev_oof=not args.no_oof,
                green_min=args.u5_green_min,
                yellow_min=args.u5_yellow_min,
                eval_test=not args.dev_only,
            )
            atomic_write_json(args.output_json, report)
            if args.output_md is not None:
                atomic_write_text(args.output_md, render_stage3_mitigation_markdown(report))
            if args.routed_out is not None:
                routed = route_stage3_records(
                    base,
                    report["dev_params"],
                    preset=preset_s3,
                    vcd_records=vcd,
                    ocr_results=ocr,
                    pa2_records=pa2,
                    green_min=args.u5_green_min,
                    yellow_min=args.u5_yellow_min,
                )
                write_jsonl(args.routed_out, routed)
            if args.export_selective_vcd_ids is not None:
                cand_ids = export_selective_vcd_candidate_ids(
                    base,
                    report["dev_params"],
                    ocr_results=ocr,
                    splits=splits,
                    target_split="test",
                )
                atomic_write_json(args.export_selective_vcd_ids, cand_ids)
            return

        if args.stage2:
            preset_s2 = args.preset or "P13_Esel_O_pos"
            if preset_s2 not in STAGE2_PRESETS:
                parser.error(f"--stage2 requires --preset in {list(STAGE2_PRESETS)}, got {preset_s2!r}")
            guard_distinct_paths(
                [args.baseline, args.vcd, args.ocr, args.pa2, args.perturb, args.dataset, args.splits],
                [args.output_json, args.output_md, args.routed_out, args.export_selective_vcd_ids],
            )
            base = read_jsonl(args.baseline)
            vcd = read_jsonl(args.vcd) if args.vcd is not None else None
            ocr = read_jsonl(args.ocr) if args.ocr is not None else None
            pa2 = read_jsonl(args.pa2) if args.pa2 is not None else None
            perturb = read_jsonl(args.perturb) if args.perturb is not None else None
            eval_map = HallusionBenchDatasetAdapter().load_evaluation_map(args.dataset)
            splits = load_splits_json(args.splits)

            report = build_stage2_mitigation_report(
                base,
                eval_map,
                splits,
                vcd_records=vcd,
                ocr_results=ocr,
                pa2_records=pa2,
                perturb_records=perturb,
                include_dev_oof=not args.no_oof,
                green_min=args.u5_green_min,
                yellow_min=args.u5_yellow_min,
            )
            atomic_write_json(args.output_json, report)
            if args.output_md is not None:
                atomic_write_text(args.output_md, render_stage2_mitigation_markdown(report))
            if args.routed_out is not None:
                routed = route_stage2_records(
                    base,
                    report["dev_params"],
                    preset=preset_s2,
                    vcd_records=vcd,
                    ocr_results=ocr,
                    pa2_records=pa2,
                    green_min=args.u5_green_min,
                    yellow_min=args.u5_yellow_min,
                )
                write_jsonl(args.routed_out, routed)
            if args.export_selective_vcd_ids is not None:
                cand_ids = export_selective_vcd_candidate_ids(
                    base,
                    report["dev_params"],
                    ocr_results=ocr,
                    splits=splits,
                    target_split="test",
                )
                atomic_write_json(args.export_selective_vcd_ids, cand_ids)
            return

        if args.vcd is None or args.detector is None or args.ocr is None:
            parser.error("Stage 1 mode requires --vcd, --detector, and --ocr (or pass --stage2 / --stage3)")

        guard_distinct_paths(
            [args.baseline, args.vcd, args.detector, args.ocr, args.dataset, args.splits],
            [args.output_json, args.output_md, args.routed_out],
        )
        base = read_jsonl(args.baseline)
        vcd = read_jsonl(args.vcd)
        det = read_jsonl(args.detector)
        ocr = read_jsonl(args.ocr)
        eval_map = HallusionBenchDatasetAdapter().load_evaluation_map(args.dataset)
        splits = load_splits_json(args.splits)

        report = build_selective_mitigation_report(
            base,
            vcd,
            det,
            ocr,
            eval_map,
            splits,
            detector_mode=args.detector_mode,
            max_vcd_call_rate=args.max_vcd_call_rate,
        )
        atomic_write_json(args.output_json, report)
        if args.output_md is not None:
            atomic_write_text(args.output_md, render_selective_mitigation_markdown(report))
        if args.routed_out is not None:
            tau = float(report["selection"]["selected_tau"])
            if args.routed_policy == "prob_gated_vcd":
                routed = route_records(base, vcd, det, ocr, policy="prob_gated_vcd", tau=tau)
            elif args.routed_policy == "hybrid_ocr_override_table_only":
                routed = route_records(
                    base, vcd, det, ocr,
                    policy="hybrid_ocr_selective_vcd", tau=tau, ocr_mode="override", ocr_scope="table_only",
                )
            elif args.routed_policy == "hybrid_ocr_warning_only":
                routed = route_records(
                    base, vcd, det, ocr,
                    policy="hybrid_ocr_selective_vcd", tau=tau, ocr_mode="warning_only", ocr_scope="ocr_and_table",
                )
            else:
                routed = route_records(
                    base, vcd, det, ocr,
                    policy="hybrid_ocr_selective_vcd", tau=tau, ocr_mode="override", ocr_scope="ocr_and_table",
                )
            write_jsonl(args.routed_out, routed)
    except (OSError, ValueError, DatasetAdapterError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
