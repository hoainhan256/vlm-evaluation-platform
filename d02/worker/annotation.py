"""Annotation template export (UTF-8-SIG CSV / JSONL) and multi-file validated import."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .config import (
    ANNOTATION_GUIDELINE_VERSION,
    TEMPLATE_COLUMNS,
    VALID_LABELS,
    make_record_uid,
    read_jsonl,
    utc_now_iso,
    write_jsonl,
)


def export_annotation_template(
    records: list[dict[str, Any]],
    csv_path: Path,
    jsonl_path: Path | None = None,
    only_eligible: bool = True,
) -> dict[str, Any]:
    """Export annotation template CSV (UTF-8-SIG for Windows Excel) and optional JSONL."""
    selected = [rec for rec in records if (rec.get("eligible_for_annotation") if only_eligible else True)]

    target_csv = Path(csv_path)
    target_csv.parent.mkdir(parents=True, exist_ok=True)
    with target_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(TEMPLATE_COLUMNS))
        writer.writeheader()
        for rec in selected:
            writer.writerow(
                {
                    "annotation_id": rec.get("annotation_id") or "",
                    "sample_id": rec.get("sample_id") or "",
                    "run_id": rec.get("run_id") or "",
                    "dataset_id": rec.get("dataset_id") or "",
                    "model_id": rec.get("model_id") or "",
                    "image_ref": rec.get("resolved_image_path") or rec.get("image_ref") or "",
                    "question": rec.get("question") or "",
                    "response": rec.get("response") or "",
                    "label": rec.get("label") or "",
                    "reason": rec.get("reason") or "",
                    "evidence": rec.get("evidence") or "",
                    "annotator_id": rec.get("annotator_id") or "",
                    "annotation_status": rec.get("annotation_status") or "UNLABELED",
                    "review_status": rec.get("review_status") or "PENDING",
                }
            )

    if jsonl_path is not None:
        write_jsonl(
            jsonl_path,
            [
                {col: (rec.get("resolved_image_path") or rec.get("image_ref") or "") if col == "image_ref" else rec.get(col) for col in TEMPLATE_COLUMNS}
                for rec in selected
            ],
        )

    return {
        "exported_count": len(selected),
        "skipped_ineligible": len(records) - len(selected),
        "csv_path": str(target_csv),
        "jsonl_path": str(jsonl_path) if jsonl_path else None,
    }


def _load_annotation_rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    if suffix == ".jsonl":
        return read_jsonl(path)
    raise ValueError(f"Unsupported annotation file format '{suffix}': {path}")


def _clean_text(val: Any) -> str:
    return "" if val is None else str(val).strip()


def validate_annotation_row(
    row: dict[str, Any],
    inventory_index: dict[str, dict[str, Any]],
) -> list[str]:
    """Validate one imported annotation row against D02 rules."""
    errors: list[str] = []
    sample_id = _clean_text(row.get("sample_id"))
    run_id = _clean_text(row.get("run_id"))
    if not sample_id:
        errors.append("missing_sample_id")
    if not run_id:
        errors.append("missing_run_id")

    uid = make_record_uid(run_id, sample_id)
    target = inventory_index.get(uid)
    if target is None:
        errors.append("unknown_sample_uid")
        return errors

    if not target.get("eligible_for_annotation"):
        errors.append("sample_not_eligible_for_annotation")

    label = _clean_text(row.get("label"))
    reason = _clean_text(row.get("reason"))
    evidence = _clean_text(row.get("evidence"))
    annotator_id = _clean_text(row.get("annotator_id"))

    if not label:
        errors.append("missing_label")
    elif label not in VALID_LABELS:
        errors.append(f"invalid_label:{label}")

    if not reason:
        errors.append("missing_reason")
    if not evidence:
        errors.append("missing_evidence")
    if not annotator_id:
        errors.append("missing_annotator_id")

    # Never allow model response alone to be copied verbatim as evidence
    response_text = _clean_text(target.get("response"))
    if evidence and response_text and evidence == response_text:
        errors.append("evidence_equals_model_response")

    return errors


def import_annotations(
    records: list[dict[str, Any]],
    annotation_files: list[Path],
    overwrite_approved: bool = False,
) -> dict[str, Any]:
    """Import one or multiple annotation files into inventory records without overwriting prior annotators."""
    index: dict[str, dict[str, Any]] = {rec["record_uid"]: rec for rec in records}

    imported_count = 0
    skipped_unlabeled = 0
    blocked_approved = 0
    disputed_count = 0
    validation_errors: list[dict[str, Any]] = []

    for ann_path in annotation_files:
        rows = _load_annotation_rows(Path(ann_path))
        for row_idx, row in enumerate(rows, start=1):
            label = _clean_text(row.get("label"))
            reason = _clean_text(row.get("reason"))
            evidence = _clean_text(row.get("evidence"))
            annotator_id = _clean_text(row.get("annotator_id"))
            if not label and not reason and not evidence:
                skipped_unlabeled += 1
                continue

            row_errors = validate_annotation_row(row, index)
            uid = make_record_uid(_clean_text(row.get("run_id")), _clean_text(row.get("sample_id")))
            if row_errors:
                validation_errors.append(
                    {
                        "file": str(ann_path),
                        "row": row_idx,
                        "record_uid": uid,
                        "errors": row_errors,
                    }
                )
                continue

            target = index[uid]
            if target.get("review_status") == "APPROVED" and not overwrite_approved:
                blocked_approved += 1
                continue

            entry = {
                "annotator_id": annotator_id,
                "label": label,
                "reason": reason,
                "evidence": evidence,
                "source_file": str(ann_path),
                "annotation_version": target.get("annotation_version") or ANNOTATION_GUIDELINE_VERSION,
                "recorded_at": utc_now_iso(),
            }
            history: list[dict[str, Any]] = list(target.get("annotations_history") or [])
            # Update only this annotator's own prior entry if re-submitted; never overwrite another annotator
            history = [h for h in history if h.get("annotator_id") != annotator_id]
            history.append(entry)
            target["annotations_history"] = history

            distinct_labels = {h["label"] for h in history if h.get("label")}
            target["annotator_id"] = annotator_id
            target["annotation_status"] = "REVIEW_PENDING"

            if len(distinct_labels) > 1:
                # Disagreement detected: preserve both, mark DISPUTED, do not auto-finalize
                target["label"] = None
                target["reason"] = None
                target["evidence"] = None
                target["review_status"] = "DISPUTED"
                disputed_count += 1
            else:
                target["label"] = label
                target["reason"] = reason
                target["evidence"] = evidence
                target["review_status"] = "PENDING"

            imported_count += 1

    return {
        "files_processed": [str(p) for p in annotation_files],
        "imported_count": imported_count,
        "skipped_unlabeled": skipped_unlabeled,
        "blocked_approved": blocked_approved,
        "disputed_count": disputed_count,
        "validation_error_count": len(validation_errors),
        "validation_errors": validation_errors,
    }
