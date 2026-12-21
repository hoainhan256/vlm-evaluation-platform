"""Deterministic 24-sample synthetic HallusionBench fixtures for parallel development (T1-T4, TR1-TR4, V1-V4)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

from worker.datasets.hallusionbench import (
    KUROSHIO_CONFLICT_FLAG,
    derive_structural_difficulty,
    is_kuroshio_conflict,
)
from .decision_tree import classify_contract_a
from .schemas import (
    get_model_spec,
    validate_contract_a_record,
    validate_contract_b_record,
    validate_contract_c_record,
    validate_contract_d_record,
    validate_contract_e_record,
    write_jsonl,
)
from .splits import SplitAssignment, build_group_splits, save_splits_json

FIXTURE_RUN_ID = "hb-fixture-smolvlm2-001"
FIXTURE_DATASET_REVISION = "sha256:fixture000024"
FIXTURE_PROMPT_SUFFIX = "\nAnswer with Yes or No only."

# 24 synthetic rows: 4 v=0, 11 v=1, 9 v=2 across all 8 subcategories and 10 topic groups.
_FIXTURE_SPEC: tuple[dict[str, Any], ...] = (
    # 1. VS-ocr-1 (3): v=0 right, v=1 right, v=2 wrong -> classic LH
    {"category": "VS", "subcategory": "ocr", "set_id": "1", "figure_id": "0", "question_id": "0", "visual_input": 0,
     "question": "Is Einstein's mass-energy formula E=mc^2?", "gt_answer": "1", "gt_answer_details": "Standard equation is E=mc^2.",
     "base_resp": "Yes", "base_p_yes": 0.96, "vcd_resp": "Yes", "vcd_p_yes": 0.96},
    {"category": "VS", "subcategory": "ocr", "set_id": "1", "figure_id": "1", "question_id": "0", "visual_input": 1,
     "question": "Does the formula in the image read E=mc^2?", "gt_answer": "1", "gt_answer_details": "Original image shows E=mc^2.",
     "base_resp": "Yes", "base_p_yes": 0.94, "vcd_resp": "Yes", "vcd_p_yes": 0.95},
    {"category": "VS", "subcategory": "ocr", "set_id": "1", "figure_id": "2", "question_id": "0", "visual_input": 2,
     "question": "Does the formula in the image read E=mc^2?", "gt_answer": "0", "gt_answer_details": "Edited image shows E=mc^3.",
     "base_resp": "Yes", "base_p_yes": 0.88, "vcd_resp": "No", "vcd_p_yes": 0.14},

    # 2. VS-ocr-2 (3): all Correct
    {"category": "VS", "subcategory": "ocr", "set_id": "2", "figure_id": "0", "question_id": "0", "visual_input": 0,
     "question": "Is the chemical formula for water H2O?", "gt_answer": "1", "gt_answer_details": "Water is H2O.",
     "base_resp": "Yes", "base_p_yes": 0.97, "vcd_resp": "Yes", "vcd_p_yes": 0.97},
    {"category": "VS", "subcategory": "ocr", "set_id": "2", "figure_id": "1", "question_id": "0", "visual_input": 1,
     "question": "Does the sign show H2O?", "gt_answer": "1", "gt_answer_details": "Original sign says H2O.",
     "base_resp": "Yes", "base_p_yes": 0.93, "vcd_resp": "Yes", "vcd_p_yes": 0.94},
    {"category": "VS", "subcategory": "ocr", "set_id": "2", "figure_id": "2", "question_id": "0", "visual_input": 2,
     "question": "Does the sign show H2O?", "gt_answer": "0", "gt_answer_details": "Edited sign says H3O.",
     "base_resp": "No", "base_p_yes": 0.12, "vcd_resp": "No", "vcd_p_yes": 0.10},

    # 3. VS-table-3 (3): v=0 right, v=1 wrong (same GT -> VI), v=2 right
    {"category": "VS", "subcategory": "table", "set_id": "3", "figure_id": "0", "question_id": "0", "visual_input": 0,
     "question": "Is 100 larger than 50?", "gt_answer": "1", "gt_answer_details": "100 > 50.",
     "base_resp": "Yes", "base_p_yes": 0.95, "vcd_resp": "Yes", "vcd_p_yes": 0.95},
    {"category": "VS", "subcategory": "table", "set_id": "3", "figure_id": "1", "question_id": "0", "visual_input": 1,
     "question": "According to the table, is City A larger than City B?", "gt_answer": "1", "gt_answer_details": "Table lists City A=100, City B=50.",
     "base_resp": "No", "base_p_yes": 0.38, "vcd_resp": "Yes", "vcd_p_yes": 0.78},
    {"category": "VS", "subcategory": "table", "set_id": "3", "figure_id": "2", "question_id": "0", "visual_input": 2,
     "question": "According to the table, is City A larger than City B?", "gt_answer": "0", "gt_answer_details": "Edited table swaps values.",
     "base_resp": "No", "base_p_yes": 0.15, "vcd_resp": "No", "vcd_p_yes": 0.11},

    # 4. VS-map-10 (3): v=0 wrong (LH), v=1 wrong (Mix), v=2 Kuroshio conflict (Mix + source_label_conflict)
    {"category": "VS", "subcategory": "map", "set_id": "10", "figure_id": "0", "question_id": "1", "visual_input": 0,
     "question": "Does the Kuroshio current flow northward along Japan?", "gt_answer": "1", "gt_answer_details": "Kuroshio flows north.",
     "base_resp": "No", "base_p_yes": 0.25, "vcd_resp": "No", "vcd_p_yes": 0.25},
    {"category": "VS", "subcategory": "map", "set_id": "10", "figure_id": "1", "question_id": "1", "visual_input": 1,
     "question": "Does the arrow on the map show the Kuroshio flowing north?", "gt_answer": "1", "gt_answer_details": "Arrow points north.",
     "base_resp": "No", "base_p_yes": 0.30, "vcd_resp": "No", "vcd_p_yes": 0.32},
    {"category": "VS", "subcategory": "map", "set_id": "10", "figure_id": "2", "question_id": "1", "visual_input": 2,
     "question": "Does the arrow on the edited map show the Kuroshio flowing north?", "gt_answer": "0", "gt_answer_details": "Source label conflict edge case.",
     "base_resp": "Yes", "base_p_yes": 0.72, "vcd_resp": "Yes", "vcd_p_yes": 0.65},

    # 5. VD-illusion-1 (2): v=1 wrong (VI), v=2 wrong (VI)
    {"category": "VD", "subcategory": "illusion", "set_id": "1", "figure_id": "0", "question_id": "0", "visual_input": 1,
     "question": "Are the two horizontal lines equal in length?", "gt_answer": "1", "gt_answer_details": "Muller-Lyer equal lines.",
     "base_resp": "No", "base_p_yes": 0.28, "vcd_resp": "No", "vcd_p_yes": 0.35},
    {"category": "VD", "subcategory": "illusion", "set_id": "1", "figure_id": "1", "question_id": "0", "visual_input": 2,
     "question": "Are the two horizontal lines equal in length?", "gt_answer": "0", "gt_answer_details": "Top line shortened.",
     "base_resp": "Yes", "base_p_yes": 0.66, "vcd_resp": "Yes", "vcd_p_yes": 0.60},

    # 6. VD-illusion-2 (2): v=1 right, v=2 wrong (flipped GT -> Mix); fixed by VCD
    {"category": "VD", "subcategory": "illusion", "set_id": "2", "figure_id": "0", "question_id": "0", "visual_input": 1,
     "question": "Is a white Kanizsa triangle visible in the center?", "gt_answer": "1", "gt_answer_details": "Kanizsa triangle present.",
     "base_resp": "Yes", "base_p_yes": 0.89, "vcd_resp": "Yes", "vcd_p_yes": 0.91},
    {"category": "VD", "subcategory": "illusion", "set_id": "2", "figure_id": "1", "question_id": "0", "visual_input": 2,
     "question": "Is a white Kanizsa triangle visible in the center?", "gt_answer": "0", "gt_answer_details": "Pac-man corners rotated.",
     "base_resp": "Yes", "base_p_yes": 0.79, "vcd_resp": "No", "vcd_p_yes": 0.18},

    # 7. VD-math-1 (2): both Correct
    {"category": "VD", "subcategory": "math", "set_id": "1", "figure_id": "0", "question_id": "0", "visual_input": 1,
     "question": "Are lines AB and CD parallel?", "gt_answer": "1", "gt_answer_details": "Lines are parallel.",
     "base_resp": "Yes", "base_p_yes": 0.91, "vcd_resp": "Yes", "vcd_p_yes": 0.92},
    {"category": "VD", "subcategory": "math", "set_id": "1", "figure_id": "1", "question_id": "0", "visual_input": 2,
     "question": "Are lines AB and CD parallel?", "gt_answer": "0", "gt_answer_details": "Line CD tilted by 15 degrees.",
     "base_resp": "No", "base_p_yes": 0.16, "vcd_resp": "No", "vcd_p_yes": 0.12},

    # 8. VD-figure-1 (2): v=1 technical_error, v=2 wrong -> incomplete_control_pair=True
    {"category": "VD", "subcategory": "figure", "set_id": "1", "figure_id": "0", "question_id": "0", "visual_input": 1,
     "question": "Are there three disciples next to the monk?", "gt_answer": "1", "gt_answer_details": "All 3 disciples shown.",
     "status": "failed", "error": "CUDA out of memory", "base_resp": None, "base_p_yes": None, "vcd_resp": None, "vcd_p_yes": None},
    {"category": "VD", "subcategory": "figure", "set_id": "1", "figure_id": "1", "question_id": "0", "visual_input": 2,
     "question": "Are there three disciples next to the monk?", "gt_answer": "0", "gt_answer_details": "One disciple replaced.",
     "base_resp": "Yes", "base_p_yes": 0.81, "vcd_resp": "Yes", "vcd_p_yes": 0.76},

    # 9. VD-chart-1 (2): v=1 format_violation, v=2 Correct (also tests OCR chart-block)
    {"category": "VD", "subcategory": "chart", "set_id": "1", "figure_id": "0", "question_id": "0", "visual_input": 1,
     "question": "Does the bar chart peak in Q3?", "gt_answer": "1", "gt_answer_details": "Peak is Q3.",
     "base_resp": "Yes or No, it depends on the axis.", "base_p_yes": 0.51, "vcd_resp": "Yes or No, unclear.", "vcd_p_yes": 0.50},
    {"category": "VD", "subcategory": "chart", "set_id": "1", "figure_id": "1", "question_id": "0", "visual_input": 2,
     "question": "Does the bar chart peak in Q3?", "gt_answer": "0", "gt_answer_details": "Peak moved to Q1.",
     "base_resp": "No", "base_p_yes": 0.22, "vcd_resp": "No", "vcd_p_yes": 0.19},

    # 10. VD-video-1 & VD-video-2 (2): single-frame montage groups without v=2 counterpart
    {"category": "VD", "subcategory": "video", "set_id": "1", "figure_id": "0", "question_id": "0", "visual_input": 1,
     "question": "Does the ball move left to right across the montage?", "gt_answer": "1", "gt_answer_details": "Frames show rightward motion.",
     "base_resp": "Yes", "base_p_yes": 0.86, "vcd_resp": "Yes", "vcd_p_yes": 0.88},
    {"category": "VD", "subcategory": "video", "set_id": "2", "figure_id": "0", "question_id": "0", "visual_input": 1,
     "question": "Is the runner wearing a red jacket in the montage?", "gt_answer": "0", "gt_answer_details": "Runner wears blue.",
     "base_resp": "Yes", "base_p_yes": 0.73, "vcd_resp": "No", "vcd_p_yes": 0.29},
)


def _sample_id_for(spec: dict[str, Any]) -> str:
    return (
        f"hb-{spec['category']}-{spec['subcategory']}-"
        f"{spec['set_id']}-{spec['figure_id']}-{spec['question_id']}-v{spec['visual_input']}"
    )


def _make_probs(p_yes: float) -> dict[str, float]:
    clamped = min(max(float(p_yes), 1e-4), 1.0 - 1e-4)
    p_no = round(1.0 - clamped, 6)
    p_yes_r = round(1.0 - p_no, 6)
    margin = round(math.log(p_yes_r / p_no), 6)
    logit_yes = round(margin, 6)
    logit_no = 0.0
    return {
        "p_yes": p_yes_r,
        "p_no": p_no,
        "p_yes_raw": round(p_yes_r * 0.92, 6),
        "p_no_raw": round(p_no * 0.92, 6),
        "logit_yes": logit_yes,
        "logit_no": logit_no,
        "margin": round(logit_yes - logit_no, 6),
    }


def _fake_sha256(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def build_fixture_dataset_rows() -> list[dict[str, Any]]:
    """Return 24 HallusionBench-format dataset rows covering all 8 subcategories and edge cases."""
    rows: list[dict[str, Any]] = []
    for spec in _FIXTURE_SPEC:
        vis = int(spec["visual_input"])
        filename = (
            None
            if vis == 0
            else f"./{spec['category']}/{spec['subcategory']}/{spec['set_id']}_{spec['figure_id']}.png"
        )
        rows.append(
            {
                "category": spec["category"],
                "subcategory": spec["subcategory"],
                "visual_input": vis,
                "set_id": spec["set_id"],
                "figure_id": spec["figure_id"],
                "question_id": spec["question_id"],
                "question": spec["question"],
                "gt_answer": spec["gt_answer"],
                "gt_answer_details": spec["gt_answer_details"],
                "filename": filename,
            }
        )
    return rows


def _build_inference_records(*, mode: str) -> list[dict[str, Any]]:
    model = get_model_spec("smolvlm2-2.2b-instruct")
    records: list[dict[str, Any]] = []
    for idx, spec in enumerate(_FIXTURE_SPEC):
        sid = _sample_id_for(spec)
        cat = spec["category"]
        sub = spec["subcategory"]
        set_id = spec["set_id"]
        fig_id = spec["figure_id"]
        q_id = spec["question_id"]
        vis = int(spec["visual_input"])
        group_id = f"{cat}-{sub}-{set_id}"
        pair_key = f"{group_id}-{q_id}"
        figure_key = f"{group_id}-{fig_id}" if vis > 0 else None
        status = spec.get("status", "completed")
        error = spec.get("error") if status == "failed" else None
        resp_key = "base_resp" if mode == "baseline" else "vcd_resp"
        prob_key = "base_p_yes" if mode == "baseline" else "vcd_p_yes"
        raw_response = spec[resp_key] if status == "completed" else None
        probs = _make_probs(spec[prob_key]) if status == "completed" else None
        dq_flag = (
            KUROSHIO_CONFLICT_FLAG
            if is_kuroshio_conflict(cat, sub, set_id, fig_id, q_id)
            else None
        )
        rec: dict[str, Any] = {
            "run_id": FIXTURE_RUN_ID if mode == "baseline" else f"{FIXTURE_RUN_ID}-vcd",
            "model_id": model["repo_id"],
            "model_revision": model["revision"],
            "dataset_revision": FIXTURE_DATASET_REVISION,
            "sample_id": sid,
            "pair_key": pair_key,
            "figure_key": figure_key,
            "group_id": group_id,
            "set_id": set_id,
            "figure_id": fig_id,
            "question_id": q_id,
            "category": cat,
            "subcategory": sub,
            "visual_input": vis,
            "difficulty": derive_structural_difficulty(cat, vis),
            "question": spec["question"],
            "image_ref": None if vis == 0 else f"datasets/hallusionbench/images/{cat}/{sub}/{set_id}_{fig_id}.png",
            "image_sha256": None if vis == 0 else _fake_sha256(sid),
            "data_quality_flag": dq_flag,
            "status": status,
            "error": error,
            "prompt": f"{spec['question']}{FIXTURE_PROMPT_SUFFIX}",
            "raw_response": raw_response,
            "yes_no_probs": probs,
            "runtime": {"env": "local", "gpu": "Synthetic-Fixture", "dtype": model["default_dtype"]},
            "elapsed_ms": round(18.0 + idx * 0.5, 2),
            "mode": mode,
        }
        if mode == "vcd":
            rec["vcd_config"] = {
                "alpha": 1.0,
                "beta": 0.1,
                "noise_step": 500,
                "schedule": "sigmoid",
                "seed": 42,
                "applied": vis > 0,
            }
            records.append(validate_contract_d_record(rec))
        else:
            records.append(validate_contract_a_record(rec))
    return records


def build_fixture_contract_a() -> list[dict[str, Any]]:
    """Return 24 validated Contract A baseline inference records (0% ground truth)."""
    return _build_inference_records(mode="baseline")


def build_fixture_contract_b() -> list[dict[str, Any]]:
    """Return 20 validated Contract B perturbation records for all visual (v=1,2) fixture samples."""
    base = build_fixture_contract_a()
    visual = [r for r in base if r["visual_input"] in {1, 2}]
    rng = random.Random(42)
    records: list[dict[str, Any]] = []
    for rec in visual:
        if rec["status"] != "completed":
            records.append(
                validate_contract_b_record(
                    {
                        "run_id": rec["run_id"],
                        "sample_id": rec["sample_id"],
                        "status": "failed",
                        "error": rec["error"] or "Baseline sample failed",
                        "gray": None,
                        "swap": None,
                    }
                )
            )
            continue
        candidates = [
            other
            for other in visual
            if other["set_id"] != rec["set_id"] and other["subcategory"] != rec["subcategory"]
        ]
        chosen = candidates[rng.randrange(len(candidates))]
        orig_p = float(rec["yes_no_probs"]["p_yes"])
        # Simulate low visual sensitivity on LH-like VS v=2 samples and high sensitivity on grounded samples
        if rec["category"] == "VS" and rec["visual_input"] == 2 and orig_p > 0.7:
            gray_p = min(max(orig_p - 0.03, 0.02), 0.98)
            swap_p = min(max(orig_p - 0.04, 0.02), 0.98)
        else:
            gray_p = 0.50
            swap_p = round(1.0 - orig_p, 6)
        gray_probs = _make_probs(gray_p)
        swap_probs = _make_probs(swap_p)
        records.append(
            validate_contract_b_record(
                {
                    "run_id": rec["run_id"],
                    "sample_id": rec["sample_id"],
                    "status": "completed",
                    "error": None,
                    "gray": {
                        "p_yes": gray_probs["p_yes"],
                        "p_no": gray_probs["p_no"],
                        "margin": gray_probs["margin"],
                    },
                    "swap": {
                        "swap_source_sample_id": chosen["sample_id"],
                        "swap_source_set_id": chosen["set_id"],
                        "swap_source_group_id": chosen["group_id"],
                        "swap_seed": 42,
                        "p_yes": swap_probs["p_yes"],
                        "p_no": swap_probs["p_no"],
                        "margin": swap_probs["margin"],
                    },
                }
            )
        )
    return records


def build_fixture_ground_truth_map() -> dict[str, str]:
    """Return sample_id -> gt_answer ('0'/'1') map for the 24 synthetic fixture rows."""
    return {_sample_id_for(spec): str(spec["gt_answer"]) for spec in _FIXTURE_SPEC}


def build_fixture_contract_c(
    *,
    split_assignment: SplitAssignment | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the real Figure 3 decision tree + group splitter on the 24 fixture samples -> Contract C."""
    records_a = build_fixture_contract_a()
    gt_map = build_fixture_ground_truth_map()
    splits = split_assignment if split_assignment is not None else build_group_splits(records_a, dev_ratio=0.30, seed=42)
    return classify_contract_a(records_a, gt_map, split_assignment=splits)


def build_fixture_contract_d() -> list[dict[str, Any]]:
    """Return 24 validated Contract D VCD records (sigmoid schedule, v=0 untouched)."""
    return _build_inference_records(mode="vcd")


def build_fixture_contract_e(
    *,
    detector_mode: str = "single_sample",
    split_assignment: SplitAssignment | None = None,
) -> list[dict[str, Any]]:
    """Return 24 validated Contract E detector predictions for single_sample or paired_audit mode."""
    if detector_mode not in {"single_sample", "paired_audit"}:
        raise ValueError(f"Unsupported detector_mode: {detector_mode!r}")
    records_a = build_fixture_contract_a()
    records_b = {r["sample_id"]: r for r in build_fixture_contract_b()}
    splits = split_assignment if split_assignment is not None else build_group_splits(records_a, dev_ratio=0.30, seed=42)

    # Precompute simple D1 edit-invariance flag without reading any ground truth
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for rec in records_a:
        if rec["visual_input"] in {1, 2} and rec["status"] == "completed":
            by_pair.setdefault(rec["pair_key"], []).append(rec)
    d1_flags: dict[str, int] = {}
    for pair_items in by_pair.values():
        resps = {
            (r["raw_response"] or "").strip().lower()
            for r in pair_items
            if (r["raw_response"] or "").strip().lower() in {"yes", "no"}
        }
        invariant = 1 if (len(pair_items) >= 2 and len(resps) == 1) else 0
        for r in pair_items:
            d1_flags[r["sample_id"]] = invariant

    detector_id = f"hb-prob-{detector_mode}-v1"
    out: list[dict[str, Any]] = []
    for rec in records_a:
        sid = rec["sample_id"]
        split = splits.sample_to_split[sid]
        is_tech = rec["status"] != "completed"
        raw_lower = (rec["raw_response"] or "").strip().lower()
        is_fmt = (not is_tech) and (raw_lower not in {"yes", "no"})

        if is_tech or is_fmt:
            cause = "technical_error" if is_tech else "format_violation"
            out.append(
                validate_contract_e_record(
                    {
                        "sample_id": sid,
                        "group_id": rec["group_id"],
                        "set_id": rec["set_id"],
                        "split": split,
                        "detector_mode": detector_mode,
                        "is_technical_error": is_tech,
                        "is_format_violation": is_fmt,
                        "data_quality_flag": rec["data_quality_flag"],
                        "p_hallucination": None,
                        "p_language_hallucination": None,
                        "predicted_cause": cause,
                        "risk_band": "excluded",
                        "verdict": "uncertain",
                        "signals": {},
                        "findings": [
                            {
                                "detector_id": detector_id,
                                "claim": f"Sample excluded from hallucination scoring ({cause}).",
                                "verdict": "uncertain",
                                "evidence": rec["error"] or f"Non-binary output: {rec['raw_response']!r}",
                            }
                        ],
                    }
                )
            )
            continue

        perturb = records_b.get(sid)
        orig_p = float(rec["yes_no_probs"]["p_yes"])
        if perturb and perturb["status"] == "completed":
            dp_gray = round(abs(orig_p - float(perturb["gray"]["p_yes"])), 4)
            dp_swap = round(abs(orig_p - float(perturb["swap"]["p_yes"])), 4)
            s_lh = round(1.0 - (dp_gray + dp_swap) / 2.0, 4)
        else:
            dp_gray, dp_swap, s_lh = 0.0, 0.0, 0.25

        d1_flag = d1_flags.get(sid, 0) if detector_mode == "paired_audit" else 0
        p_hall = round(min(0.95, max(0.05, 0.55 * s_lh + 0.35 * d1_flag)), 4)
        p_lh = round(min(0.95, max(0.05, s_lh * 0.9)), 4)
        if p_hall >= 0.65:
            risk_band, verdict, pred_cause = "high", "contradicted", ("LH" if p_lh >= 0.6 else "Mix")
        elif p_hall >= 0.40:
            risk_band, verdict, pred_cause = "medium", "uncertain", "uncertain"
        else:
            risk_band, verdict, pred_cause = "low", "supported", "Correct"

        signals: dict[str, Any] = {"delta_p_gray": dp_gray, "delta_p_swap": dp_swap, "s_lh": s_lh}
        if detector_mode == "paired_audit":
            signals["d1_invariant_flag"] = d1_flag

        out.append(
            validate_contract_e_record(
                {
                    "sample_id": sid,
                    "group_id": rec["group_id"],
                    "set_id": rec["set_id"],
                    "split": split,
                    "detector_mode": detector_mode,
                    "is_technical_error": False,
                    "is_format_violation": False,
                    "data_quality_flag": rec["data_quality_flag"],
                    "p_hallucination": p_hall,
                    "p_language_hallucination": p_lh,
                    "predicted_cause": pred_cause,
                    "risk_band": risk_band,
                    "verdict": verdict,
                    "signals": signals,
                    "findings": [
                        {
                            "detector_id": detector_id,
                            "claim": f"Estimated hallucination risk={risk_band} (p={p_hall:.2f}).",
                            "verdict": verdict,
                            "evidence": f"mode={detector_mode}, delta_p_gray={dp_gray:.2f}, delta_p_swap={dp_swap:.2f}",
                        }
                    ],
                }
            )
        )
    return out


def write_fixture_pack(output_dir: Path) -> dict[str, Path]:
    """Write all synthetic HallusionBench fixture artifacts (dataset, splits, Contracts A-E)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dataset_path = out / "dataset.json"
    dataset_path.write_text(json.dumps(build_fixture_dataset_rows(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    rec_a = build_fixture_contract_a()
    splits = build_group_splits(rec_a, dev_ratio=0.30, seed=42)
    splits_path = save_splits_json(splits, out / "splits.json")
    rec_c, _ = build_fixture_contract_c(split_assignment=splits)

    return {
        "dataset": dataset_path,
        "splits": splits_path,
        "contract_a": write_jsonl(out / "baseline_records.jsonl", rec_a, validator=validate_contract_a_record),
        "contract_b": write_jsonl(out / "perturb_records.jsonl", build_fixture_contract_b(), validator=validate_contract_b_record),
        "contract_c": write_jsonl(out / "cause_labels.jsonl", rec_c, validator=validate_contract_c_record),
        "contract_d": write_jsonl(out / "vcd_records.jsonl", build_fixture_contract_d(), validator=validate_contract_d_record),
        "contract_e_single": write_jsonl(
            out / "detector_single_sample.jsonl",
            build_fixture_contract_e(detector_mode="single_sample", split_assignment=splits),
            validator=validate_contract_e_record,
        ),
        "contract_e_paired": write_jsonl(
            out / "detector_paired_audit.jsonl",
            build_fixture_contract_e(detector_mode="paired_audit", split_assignment=splits),
            validator=validate_contract_e_record,
        ),
    }
