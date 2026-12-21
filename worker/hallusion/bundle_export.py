"""Export HallusionBench Contract A/D + Contract C + optional Contract E into Run Bundle v1.0."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from worker.datasets.io import validate_run_bundle
from .decision_tree import compute_decision_tree_summary, parse_yes_no
from .schemas import (
    HallusionSchemaError,
    load_models_config,
    read_jsonl,
    validate_contract_a_record,
    validate_contract_c_record,
    validate_contract_d_record,
    validate_contract_e_record,
)

HB_DECISION_TREE_PROTOCOL = "hallusionbench-decision-tree-v1"


def _resolve_model_label(model_id: str, explicit_label: str | None) -> str:
    if explicit_label is not None and explicit_label.strip():
        return explicit_label.strip()
    try:
        cfg = load_models_config()
        for entry in cfg["models"]:
            if entry["repo_id"] == model_id or entry["slug"] == model_id:
                return str(entry["label"])
    except HallusionSchemaError:
        pass
    return model_id


def _validate_inference_record(record: Mapping[str, Any]) -> dict[str, Any]:
    if record.get("mode") == "vcd":
        return validate_contract_d_record(record)
    return validate_contract_a_record(record)


def _gt_to_reference(gt_answer: str) -> str:
    return "1" if gt_answer == "yes" else "0"


def _ratio_metric(key: str, label: str, value: float) -> dict[str, Any]:
    return {"key": key, "label": label, "value": float(value), "unit": "ratio"}


def _count_metric(key: str, label: str, value: int) -> dict[str, Any]:
    return {"key": key, "label": label, "value": int(value), "unit": "count"}


def export_hallusion_run_bundle(
    baseline_records: Sequence[Mapping[str, Any]],
    cause_records: Sequence[Mapping[str, Any]],
    *,
    detector_records: Sequence[Mapping[str, Any]] | None = None,
    detector_mode: str | None = None,
    reference_map: Mapping[str, str] | None = None,
    model_label: str | None = None,
    dataset_label: str = "HallusionBench",
    source: str = "worker",
    run_id: str | None = None,
) -> dict[str, Any]:
    """Assemble and validate a schema-v1.0 Run Bundle from Contract A/D, Contract C, and optional Contract E."""
    if not baseline_records:
        raise HallusionSchemaError("Cannot export Run Bundle from empty baseline_records")
    if detector_mode is not None and detector_mode not in {"single_sample", "paired_audit"}:
        raise HallusionSchemaError(f"Invalid detector_mode: {detector_mode!r}")

    inf_list = [_validate_inference_record(r) for r in baseline_records]
    cause_list = [validate_contract_c_record(r) for r in cause_records]

    inf_by_id: dict[str, dict[str, Any]] = {}
    first_inf = inf_list[0]
    for rec in inf_list:
        sid = rec["sample_id"]
        if sid in inf_by_id:
            raise HallusionSchemaError(f"Duplicate sample_id in baseline_records: {sid}")
        for header_key in ("run_id", "model_id", "model_revision", "dataset_revision", "mode"):
            if rec[header_key] != first_inf[header_key]:
                raise HallusionSchemaError(
                    f"Inconsistent {header_key} in baseline_records for {sid}: "
                    f"{rec[header_key]!r} != {first_inf[header_key]!r}"
                )
        inf_by_id[sid] = rec

    cause_by_id: dict[str, dict[str, Any]] = {}
    for rec in cause_list:
        sid = rec["sample_id"]
        if sid in cause_by_id:
            raise HallusionSchemaError(f"Duplicate sample_id in cause_records: {sid}")
        cause_by_id[sid] = rec

    if set(inf_by_id) != set(cause_by_id):
        raise HallusionSchemaError(
            f"sample_id mismatch between baseline_records and cause_records: "
            f"missing_in_causes={sorted(set(inf_by_id) - set(cause_by_id))}, "
            f"extra_in_causes={sorted(set(cause_by_id) - set(inf_by_id))}"
        )
    for sid, rec in inf_by_id.items():
        c_rec = cause_by_id[sid]
        for field in ("run_id", "status", "pair_key", "category", "visual_input", "set_id"):
            if c_rec[field] != rec[field]:
                raise HallusionSchemaError(
                    f"{field} mismatch between baseline_records ({rec[field]!r}) and "
                    f"cause_records ({c_rec[field]!r}) for {sid}"
                )
        if rec["status"] == "completed":
            expected_parsed = parse_yes_no(rec["raw_response"])
            if c_rec["parsed_pred"] != expected_parsed:
                raise HallusionSchemaError(
                    f"parsed_pred mismatch between baseline raw_response ({expected_parsed!r}) "
                    f"and cause_records ({c_rec['parsed_pred']!r}) for {sid}"
                )

    det_by_id: dict[str, dict[str, Any]] = {}
    if detector_records is not None:
        validated_det = [validate_contract_e_record(r) for r in detector_records]
        if detector_mode is not None:
            validated_det = [r for r in validated_det if r["detector_mode"] == detector_mode]
        seen_modes: set[str] = set()
        for rec in validated_det:
            sid = rec["sample_id"]
            seen_modes.add(rec["detector_mode"])
            if sid in det_by_id:
                raise HallusionSchemaError(
                    f"Duplicate sample_id {sid!r} in detector_records; pass detector_mode to select one mode"
                )
            det_by_id[sid] = rec
        if len(seen_modes) > 1:
            raise HallusionSchemaError(
                f"Mixed detector_mode values {sorted(seen_modes)} in detector_records; pass detector_mode to select one mode"
            )
        if set(det_by_id) != set(inf_by_id):
            raise HallusionSchemaError(
                f"sample_id mismatch between baseline_records and detector_records: "
                f"missing_in_detector={sorted(set(inf_by_id) - set(det_by_id))}, "
                f"extra_in_detector={sorted(set(det_by_id) - set(inf_by_id))}"
            )

    summary = compute_decision_tree_summary(cause_list)
    first = inf_list[0]
    resolved_run_id = run_id.strip() if isinstance(run_id, str) and run_id.strip() else first["run_id"]
    resolved_model_label = _resolve_model_label(first["model_id"], model_label)

    samples: list[dict[str, Any]] = []
    for rec in inf_list:
        sid = rec["sample_id"]
        cause = cause_by_id[sid]
        det = det_by_id.get(sid)

        expected_ref = _gt_to_reference(cause["gt_answer"])
        raw_ref = reference_map.get(sid) if reference_map is not None else None
        if raw_ref is not None and not isinstance(raw_ref, bool) and str(raw_ref).strip():
            ref_val = str(raw_ref).strip()
            if ref_val in {"0", "1"} and ref_val != expected_ref:
                raise HallusionSchemaError(
                    f"reference_map[{sid!r}]={ref_val!r} contradicts cause gt_answer={cause['gt_answer']!r}"
                )
        else:
            ref_val = expected_ref

        metadata: dict[str, Any] = {
            "group_id": cause["group_id"],
            "pair_key": cause["pair_key"],
            "category": cause["category"],
            "subcategory": cause["subcategory"],
            "set_id": cause["set_id"],
            "visual_input": cause["visual_input"],
            "mode": rec["mode"],
        }
        if cause["figure_key"] is not None:
            metadata["figure_key"] = cause["figure_key"]
        for opt_key in ("figure_id", "question_id"):
            if rec.get(opt_key) is not None:
                metadata[opt_key] = rec[opt_key]
        if cause["difficulty"] is not None:
            metadata["difficulty"] = cause["difficulty"]
        if cause["split"] is not None:
            metadata["split"] = cause["split"]
        if cause["data_quality_flag"] is not None:
            metadata["data_quality_flag"] = cause["data_quality_flag"]

        completed = rec["status"] == "completed"
        if completed:
            error_type = (
                "format_violation"
                if cause["is_format_violation"]
                else ("None" if cause["is_correct"] else "incorrect_prediction")
            )
            evaluation: dict[str, Any] | None = {
                "protocol": HB_DECISION_TREE_PROTOCOL,
                "result": {
                    "parsed_prediction": cause["parsed_pred"],
                    "reference_answer": cause["gt_answer"],
                    "is_correct": cause["is_correct"],
                    "cause": cause["cause"],
                    "eval_all_cause": cause["eval_all_cause"],
                    "is_lh_strict": cause["is_lh_strict"],
                    "is_lh_inclusive": cause["is_lh_inclusive"],
                    "incomplete_control_pair": cause["incomplete_control_pair"],
                    "error_type": error_type,
                },
            }
        else:
            evaluation = None

        findings = (
            [
                {
                    "detector_id": f["detector_id"],
                    "claim": f["claim"],
                    "verdict": f["verdict"],
                    "evidence": f["evidence"],
                }
                for f in det["findings"]
            ]
            if det is not None
            else []
        )

        sample_obj: dict[str, Any] = {
            "sample_id": sid,
            "question": rec["question"],
            "image_ref": rec["image_ref"],
            "reference": ref_val,
            "metadata": metadata,
            "status": rec["status"],
            "response": rec["raw_response"] if completed else None,
            "evaluation": evaluation,
            "findings": findings,
        }
        if not completed:
            sample_obj["error"] = rec["error"] or "technical_error"
        samples.append(sample_obj)

    statuses = {s["status"] for s in samples}
    run_status = "failed" if "failed" in statuses else "completed"
    counts = summary["metrics"]["counts"]
    clean_counts = summary["cause_counts_clean"]
    clean_rates = summary["cause_rates_clean"]
    excluded = summary["excluded_counts"]

    metrics = [
        _ratio_metric("aAcc", "Accuracy per question", summary["metrics"]["aAcc"]),
        _ratio_metric("fAcc", "Accuracy per figure", summary["metrics"]["fAcc"]),
        _ratio_metric("qAcc", "Accuracy per complete pair", summary["metrics"]["qAcc"]),
        _ratio_metric("lh_rate", "Language Hallucination rate (clean)", clean_rates["LH"]),
        _ratio_metric("vi_rate", "Visual Illusion rate (clean)", clean_rates["VI"]),
        _ratio_metric("mix_rate", "Mixed hallucination rate (clean)", clean_rates["Mix"]),
        _count_metric("scored_questions", "Scored questions", counts["scored_questions"]),
        _count_metric("scored_figures", "Scored figures", counts["scored_figures"]),
        _count_metric("scored_complete_pairs", "Scored complete pairs", counts["scored_complete_pairs"]),
        _count_metric("lh_count", "Language Hallucination count (clean)", clean_counts["LH"]),
        _count_metric("vi_count", "Visual Illusion count (clean)", clean_counts["VI"]),
        _count_metric("mix_count", "Mixed hallucination count (clean)", clean_counts["Mix"]),
        _count_metric("technical_error_count", "Technical errors", excluded["technical_error"]),
        _count_metric("format_violation_count", "Format violations", excluded["format_violation"]),
        _count_metric("incomplete_control_pair_count", "Incomplete control pairs", excluded["incomplete_control_pair"]),
        _count_metric("source_label_conflict_count", "Source label conflicts", excluded["source_label_conflict"]),
    ]

    bundle = {
        "schema_version": "1.0",
        "run_id": resolved_run_id,
        "source": source,
        "model": {
            "id": first["model_id"],
            "label": resolved_model_label,
            "revision": first["model_revision"],
        },
        "dataset": {
            "id": "hallusionbench",
            "label": dataset_label,
            "revision": first["dataset_revision"],
        },
        "status": run_status,
        "progress": {
            "requested": len(samples),
            "outputs": sum(s["status"] == "completed" for s in samples),
        },
        "benchmark": {
            "protocol": HB_DECISION_TREE_PROTOCOL,
            "evaluated_samples": counts["scored_questions"],
            "metrics": metrics,
        },
        "samples": samples,
    }
    return validate_run_bundle(bundle)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=target.parent,
            prefix=f".{target.name}.", suffix=".tmp", delete=False,
        ) as handle:
            tmp_name = handle.name
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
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
    parser.add_argument("--baseline", type=Path, required=True, help="Contract A (or D) JSONL")
    parser.add_argument("--causes", type=Path, required=True, help="Contract C JSONL")
    parser.add_argument("--detector", type=Path, default=None, help="Optional Contract E JSONL")
    parser.add_argument("--detector-mode", choices=("single_sample", "paired_audit"), default=None)
    parser.add_argument("--source", choices=("worker", "imported", "synthetic_demo"), default="worker")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--output", type=Path, required=True, help="Output run-bundle.json path")
    args = parser.parse_args(argv)

    base = read_jsonl(args.baseline)
    causes = read_jsonl(args.causes, validator=validate_contract_c_record)
    det = read_jsonl(args.detector, validator=validate_contract_e_record) if args.detector is not None else None

    bundle = export_hallusion_run_bundle(
        base,
        causes,
        detector_records=det,
        detector_mode=args.detector_mode,
        source=args.source,
        run_id=args.run_id,
    )
    _atomic_write_json(args.output, bundle)


if __name__ == "__main__":
    main()
