"""Validation checks for ingested sample records."""

from __future__ import annotations

from dataclasses import dataclass, field

from .adapters.base import RawRecord
from .config import INFERENCE_STATUSES, normalize_inference_status


@dataclass
class ValidationOutcome:
    """Validation errors, warnings, and eligibility assessment for one record."""

    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    normalized_inference_status: str = "unknown"
    is_text_only: bool = False


def _is_blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def validate_raw_record(record: RawRecord) -> ValidationOutcome:
    """Validate required fields, inference status, and missing vs non-applicable metadata."""
    errors: list[str] = []
    warnings: list[str] = []

    if _is_blank(record.sample_id):
        errors.append("missing_sample_id")
    if _is_blank(record.run_id) or str(record.run_id).strip() == "unknown":
        errors.append("missing_run_id")
    if _is_blank(record.question):
        errors.append("missing_question")

    norm_status = normalize_inference_status(record.inference_status, record.response)
    if norm_status not in INFERENCE_STATUSES or (record.inference_status is not None and norm_status == "unknown"):
        errors.append("invalid_inference_status")

    if norm_status == "completed" and _is_blank(record.response):
        errors.append("missing_response_for_completed_run")
    elif norm_status in {"queued", "running", "failed", "unknown"} and _is_blank(record.response):
        warnings.append(f"response_unavailable_status_{norm_status}")

    modality = str((record.metadata or {}).get("modality", "")).strip().lower()
    is_text_only = modality == "text_only"
    if _is_blank(record.image_ref) and not is_text_only:
        warnings.append("missing_image_ref")

    if not record.metadata:
        warnings.append("missing_metadata")
    if _is_blank(record.reference):
        warnings.append("missing_reference")

    return ValidationOutcome(
        errors=errors,
        warnings=warnings,
        normalized_inference_status=norm_status,
        is_text_only=is_text_only,
    )
