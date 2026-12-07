"""Normalization of raw ingested records into the canonical D02 record format."""

from __future__ import annotations

from typing import Any

from .config import (
    ANNOTATION_GUIDELINE_VERSION,
    D02_SCHEMA_VERSION,
    make_annotation_id,
    make_record_uid,
)
from .adapters.base import RawRecord
from .registry import SourceEntry
from .validate import validate_raw_record


def _pick_str(value: Any, fallback: str) -> str:
    if value is None:
        return fallback
    text = str(value).strip()
    return text if text else fallback


def normalize_record(raw: RawRecord, source: SourceEntry) -> dict[str, Any]:
    """Normalize a RawRecord into a lossless, traceable D02 sample dictionary."""
    outcome = validate_raw_record(raw)
    run_id = _pick_str(raw.run_id, source.run_id)
    sample_id = _pick_str(raw.sample_id, "__MISSING_SAMPLE_ID__")

    record_uid = make_record_uid(run_id, sample_id)
    annotation_id = make_annotation_id(run_id, sample_id)

    image_verification = "not_applicable" if outcome.is_text_only else "unverified"
    image_identity_key = None

    return {
        "d02_schema_version": D02_SCHEMA_VERSION,
        "record_uid": record_uid,
        # Source Information (traceable, never guesses missing versions)
        "source_id": source.source_id,
        "dataset_id": _pick_str(raw.dataset_id, source.dataset_id),
        "dataset_name": _pick_str(raw.dataset_name, source.dataset_name),
        "dataset_version": _pick_str(raw.dataset_version, source.dataset_version),
        "benchmark_name": _pick_str(raw.benchmark_name, source.benchmark_name),
        "model_id": _pick_str(raw.model_id, source.model_id),
        "model_name": _pick_str(raw.model_name, source.model_name),
        "model_revision": _pick_str(raw.model_revision, source.model_revision),
        "run_id": run_id,
        "original_source_path": raw.original_source_path,
        # Sample Information
        "sample_id": sample_id,
        "image_id": str(raw.image_id).strip() if raw.image_id is not None and str(raw.image_id).strip() else None,
        "image_ref": raw.image_ref.strip() if isinstance(raw.image_ref, str) and raw.image_ref.strip() else None,
        "resolved_image_path": None,
        "image_verification_status": image_verification,
        "image_sha256": None,
        "image_dhash": None,
        "image_identity_key": image_identity_key,
        "question": raw.question.strip() if isinstance(raw.question, str) else None,
        "response": raw.response if raw.response is not None else None,
        "reference": raw.reference if raw.reference is not None else None,
        "inference_status": outcome.normalized_inference_status,
        "inference_error": raw.inference_error,
        "benchmark_evaluation": raw.benchmark_evaluation,
        "metadata": dict(raw.metadata or {}),
        # Validation & Eligibility
        "validation_errors": list(outcome.errors),
        "validation_warnings": list(outcome.warnings),
        "eligible_for_annotation": False,
        "ineligible_reasons": [],
        # Duplicate Detection
        "duplicate_flags": [],
        "duplicate_cluster_id": None,
        # Annotation Information
        "annotation_id": annotation_id,
        "label": None,
        "reason": None,
        "evidence": None,
        "annotator_id": None,
        "annotation_status": "UNLABELED",
        "review_status": "PENDING",
        "annotation_version": ANNOTATION_GUIDELINE_VERSION,
        "reviewed_by": None,
        "review_timestamp": None,
        "review_notes": None,
        "annotations_history": [],
        # Split Information
        "group_id": raw.group_id,
        "split_group_id": None,
        "split": None,
        "split_version": None,
        "split_reason": None,
    }
