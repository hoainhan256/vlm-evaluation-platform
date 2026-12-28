from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

from worker.datasets.base import DatasetAdapterError
from worker.datasets.hallusionbench import HallusionBenchDatasetAdapter
from worker.evaluators.hallusionbench import parse_yes_no
from .decision_tree import classify_contract_a
from .schemas import (
    FORBIDDEN_INFERENCE_KEYS,
    HallusionSchemaError,
    atomic_write_json,
    atomic_write_text,
    guard_distinct_paths,
    read_jsonl,
    write_jsonl,
)
from .splits import SplitAssignment, canonical_group_id, load_splits_json

TAU_GRID: tuple[float, ...] = tuple(round(0.10 + 0.05 * i, 2) for i in range(17))
PARETO_BUDGETS: tuple[float, ...] = (0.25, 0.40, 0.50, 0.60, 1.00)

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


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Dev-calibrated Selective VCD and OCR-Override mitigation router for HallusionBench."
    )
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline Contract A JSONL")
    parser.add_argument("--vcd", type=Path, required=True, help="VCD Contract D JSONL")
    parser.add_argument("--detector", type=Path, required=True, help="Detector Contract E JSONL")
    parser.add_argument("--ocr", type=Path, required=True, help="OCR v2 results JSONL")
    parser.add_argument("--dataset", type=Path, required=True, help="HallusionBench.json")
    parser.add_argument("--splits", type=Path, required=True, help="Frozen Dev/Test splits_v1.json")
    parser.add_argument("--output-json", type=Path, required=True, help="Output JSON report path")
    parser.add_argument("--output-md", type=Path, default=None, help="Optional Markdown report path")
    parser.add_argument("--routed-out", type=Path, default=None, help="Optional routed JSONL output path")
    parser.add_argument(
        "--routed-policy",
        choices=("prob_gated_vcd", "hybrid_ocr_override_table_only", "hybrid_ocr_override_ocr_and_table", "hybrid_ocr_warning_only"),
        default="hybrid_ocr_override_ocr_and_table",
        help="Policy to materialize when --routed-out is provided",
    )
    parser.add_argument("--detector-mode", choices=("single_sample", "paired_audit"), default="single_sample")
    parser.add_argument("--max-vcd-call-rate", type=float, default=0.60)
    args = parser.parse_args(argv)

    try:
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
