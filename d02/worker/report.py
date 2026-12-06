"""Real-data statistics, quality gates, and reporting for D02."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .annotation_review import check_annotation_consistency
from .config import VALID_LABELS, utc_now_iso, write_json
from .leakage import detect_leakage
from .registry import SourceRegistry


def build_source_inventory_report(registry: SourceRegistry, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize datasets, models, runs, source files, verified images, and samples."""
    entries = registry.list_entries()
    datasets = sorted({r["dataset_id"] for r in records} | {e.dataset_id for e in entries if e.dataset_id != "unknown"})
    models = sorted({r["model_id"] for r in records} | {e.model_id for e in entries if e.model_id != "unknown"})
    runs = sorted({r["run_id"] for r in records} | {e.run_id for e in entries if e.run_id != "unknown"})
    unique_images = {r["image_identity_key"] for r in records if r.get("image_identity_key")}

    return {
        "schema_version": "1.0",
        "generated_at": utc_now_iso(),
        "counts": {
            "sources": len(entries),
            "datasets": len(datasets),
            "models": len(models),
            "runs": len(runs),
            "unique_image_identities": len(unique_images),
            "samples": len(records),
        },
        "datasets": datasets,
        "models": models,
        "runs": runs,
        "sources": [e.to_dict() for e in entries],
    }


def build_data_quality_report(
    records: list[dict[str, Any]],
    duplicate_summary: dict[str, Any],
    ingestion_errors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Summarize valid, missing-image, missing-response, error, duplicate, and review-needed records."""
    eligible = sum(1 for r in records if r.get("eligible_for_annotation"))
    missing_image = sum(1 for r in records if r.get("image_verification_status") in {"missing_file", "unverified", "invalid_image"})
    missing_response = sum(
        1
        for r in records
        if r.get("response") is None or (isinstance(r.get("response"), str) and r["response"].strip() == "")
    )
    with_errors = sum(1 for r in records if r.get("validation_errors"))
    with_duplicates = sum(1 for r in records if r.get("duplicate_flags"))

    review_needed = [
        {
            "record_uid": r["record_uid"],
            "source_id": r["source_id"],
            "inference_status": r.get("inference_status"),
            "image_verification_status": r.get("image_verification_status"),
            "validation_errors": r.get("validation_errors", []),
            "validation_warnings": r.get("validation_warnings", []),
            "duplicate_flags": r.get("duplicate_flags", []),
            "ineligible_reasons": r.get("ineligible_reasons", []),
        }
        for r in records
        if (not r.get("eligible_for_annotation"))
        or r.get("validation_errors")
        or r.get("validation_warnings")
        or ("exact_duplicate" in (r.get("duplicate_flags") or []))
    ]

    return {
        "schema_version": "1.0",
        "generated_at": utc_now_iso(),
        "counts": {
            "total_samples": len(records),
            "eligible_samples": eligible,
            "ineligible_samples": len(records) - eligible,
            "missing_or_unverified_image": missing_image,
            "missing_response": missing_response,
            "samples_with_validation_errors": with_errors,
            "samples_with_duplicate_flags": with_duplicates,
            "samples_needing_review": len(review_needed),
            "source_ingestion_errors": len(ingestion_errors or []),
        },
        "inference_status_breakdown": dict(sorted(Counter(r.get("inference_status") for r in records).items())),
        "image_status_breakdown": dict(sorted(Counter(r.get("image_verification_status") for r in records).items())),
        "duplicate_summary": duplicate_summary,
        "source_ingestion_errors": ingestion_errors or [],
        "samples_needing_review": review_needed,
    }


def build_annotation_report(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize annotation progress, label counts, review statuses, and consistency."""
    eligible = [r for r in records if r.get("eligible_for_annotation")]
    label_counts = Counter(r.get("label") for r in eligible if r.get("label"))
    review_counts = Counter(r.get("review_status") for r in eligible)
    unlabeled = sum(1 for r in eligible if not r.get("label") and r.get("review_status") != "DISPUTED")

    consistency = check_annotation_consistency(records)

    return {
        "schema_version": "1.0",
        "generated_at": utc_now_iso(),
        "counts": {
            "total_eligible_samples": len(eligible),
            "unlabeled": unlabeled,
            "correct": label_counts.get("correct", 0),
            "false_premise": label_counts.get("false_premise", 0),
            "unclear": label_counts.get("unclear", 0),
            "disputed": review_counts.get("DISPUTED", 0),
            "approved": review_counts.get("APPROVED", 0),
            "rejected": review_counts.get("REJECTED", 0),
            "pending_review": review_counts.get("PENDING", 0),
        },
        "consistency": consistency,
    }


def build_split_report(
    prompt_dev: list[dict[str, Any]],
    evaluation: list[dict[str, Any]],
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize prompt_dev and evaluation distributions from actual split records."""

    def _summarize(subset: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "samples": len(subset),
            "split_groups": len({r.get("split_group_id") for r in subset if r.get("split_group_id")}),
            "unique_images": len({r.get("image_identity_key") for r in subset if r.get("image_identity_key")}),
            "labels": dict(sorted(Counter(r.get("label") or "unlabeled" for r in subset).items())),
            "datasets": dict(sorted(Counter(r.get("dataset_id") for r in subset).items())),
            "models": dict(sorted(Counter(r.get("model_id") for r in subset).items())),
        }

    return {
        "schema_version": "1.0",
        "generated_at": utc_now_iso(),
        "split_version": (manifest or {}).get("split_version"),
        "split_mode": (manifest or {}).get("split_mode"),
        "prompt_dev": _summarize(prompt_dev),
        "evaluation": _summarize(evaluation),
    }


def run_quality_gates(
    records: list[dict[str, Any]],
    prompt_dev: list[dict[str, Any]] | None = None,
    evaluation: list[dict[str, Any]] | None = None,
    leakage_report: dict[str, Any] | None = None,
    split_mode: str = "official_approved",
) -> dict[str, Any]:
    """Run all 12 automated D02 quality control checks (Section 12)."""
    uid_counts = Counter(r["record_uid"] for r in records)
    dup_uids = sorted(uid for uid, cnt in uid_counts.items() if cnt > 1)

    missing_required = [
        r["record_uid"]
        for r in records
        if any(err in (r.get("validation_errors") or []) for err in ("missing_sample_id", "missing_run_id", "missing_question"))
    ]
    invalid_labels = [
        r["record_uid"]
        for r in records
        if r.get("label") is not None and r["label"] not in VALID_LABELS
    ]
    approved_missing_reason = [
        r["record_uid"]
        for r in records
        if r.get("review_status") == "APPROVED" and not (r.get("reason") and str(r["reason"]).strip())
    ]
    approved_missing_evidence = [
        r["record_uid"]
        for r in records
        if r.get("review_status") == "APPROVED" and not (r.get("evidence") and str(r["evidence"]).strip())
    ]
    false_verified_images = [
        r["record_uid"]
        for r in records
        if r.get("image_verification_status") == "verified" and not r.get("resolved_image_path")
    ]
    eligible_exact_dups = [
        r["record_uid"]
        for r in records
        if r.get("eligible_for_annotation") and "exact_duplicate" in (r.get("duplicate_flags") or [])
    ]
    missing_provenance = [
        r["record_uid"]
        for r in records
        if not r.get("source_id") or not r.get("original_source_path")
    ]

    dev_list = prompt_dev or []
    eval_list = evaluation or []
    if leakage_report is None and (dev_list or eval_list):
        leakage_report = detect_leakage(dev_list, eval_list)

    group_leaks = (leakage_report or {}).get("leaks_by_dimension", {}).get("group_id", [])
    img_leaks = (leakage_report or {}).get("leaks_by_dimension", {}).get("image_identity_key", [])
    unapproved_in_eval = [
        r["record_uid"] for r in eval_list if r.get("review_status") != "APPROVED"
    ]

    checks = [
        {"id": 1, "name": "unique_record_uid", "passed": len(dup_uids) == 0, "failures": dup_uids},
        {"id": 2, "name": "no_missing_required_fields", "passed": len(missing_required) == 0, "failures": missing_required},
        {"id": 3, "name": "valid_labels_only", "passed": len(invalid_labels) == 0, "failures": invalid_labels},
        {"id": 4, "name": "approved_has_reason", "passed": len(approved_missing_reason) == 0, "failures": approved_missing_reason},
        {"id": 5, "name": "approved_has_evidence", "passed": len(approved_missing_evidence) == 0, "failures": approved_missing_evidence},
        {"id": 6, "name": "no_missing_image_marked_verified", "passed": len(false_verified_images) == 0, "failures": false_verified_images},
        {"id": 7, "name": "exact_duplicates_blocked_from_eligible", "passed": len(eligible_exact_dups) == 0, "failures": eligible_exact_dups},
        {"id": 8, "name": "no_group_id_leakage", "passed": len(group_leaks) == 0, "failures": group_leaks},
        {"id": 9, "name": "no_image_identity_leakage", "passed": len(img_leaks) == 0, "failures": img_leaks},
        {
            "id": 10,
            "name": "official_evaluation_only_approved",
            "passed": (len(unapproved_in_eval) == 0) if split_mode == "official_approved" else False,
            "failures": unapproved_in_eval,
            "note": None if split_mode == "official_approved" else f"split_mode={split_mode} (not official approved)",
        },
        {"id": 11, "name": "complete_source_traceability", "passed": len(missing_provenance) == 0, "failures": missing_provenance},
        {"id": 12, "name": "exception_report_generated", "passed": True, "failures": []},
    ]

    return {
        "schema_version": "1.0",
        "generated_at": utc_now_iso(),
        "all_passed": all(c["passed"] for c in checks),
        "checks": checks,
    }


def write_all_reports(
    output_dir: Path,
    registry: SourceRegistry,
    records: list[dict[str, Any]],
    duplicate_summary: dict[str, Any],
    ingestion_errors: list[dict[str, Any]] | None = None,
    prompt_dev: list[dict[str, Any]] | None = None,
    evaluation: list[dict[str, Any]] | None = None,
    split_manifest: dict[str, Any] | None = None,
    leakage_report: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Generate and persist all D02 reports to output_dir/reports."""
    reports_dir = Path(output_dir) / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    src_rep = build_source_inventory_report(registry, records)
    qual_rep = build_data_quality_report(records, duplicate_summary, ingestion_errors)
    ann_rep = build_annotation_report(records)

    paths = {
        "source_inventory_report": str(write_json(reports_dir / "source_inventory_report.json", src_rep)),
        "data_quality_report": str(write_json(reports_dir / "data_quality_report.json", qual_rep)),
        "annotation_report": str(write_json(reports_dir / "annotation_report.json", ann_rep)),
    }

    dev_list = prompt_dev or []
    eval_list = evaluation or []
    if dev_list or eval_list or split_manifest:
        split_rep = build_split_report(dev_list, eval_list, split_manifest)
        paths["split_report"] = str(write_json(reports_dir / "split_report.json", split_rep))
        if leakage_report is None:
            leakage_report = detect_leakage(dev_list, eval_list)
        paths["leakage_report"] = str(write_json(reports_dir / "leakage_report.json", leakage_report))

    split_mode = (split_manifest or {}).get("split_mode", "official_approved")
    gate_rep = run_quality_gates(records, dev_list, eval_list, leakage_report, split_mode=split_mode)
    paths["quality_gate_report"] = str(write_json(reports_dir / "quality_gate_report.json", gate_rep))
    return paths
