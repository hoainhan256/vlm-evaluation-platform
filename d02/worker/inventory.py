"""Sample inventory assembly keeping all valid, failed, incomplete, and ineligible records."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import read_jsonl, write_jsonl


def evaluate_eligibility(record: dict[str, Any]) -> dict[str, Any]:
    """Compute annotation eligibility while never deleting incomplete or failed samples."""
    reasons: list[str] = []

    if record.get("validation_errors"):
        reasons.extend(record["validation_errors"])

    status = record.get("inference_status")
    if status != "completed":
        reasons.append(f"inference_status_is_{status}")

    response = record.get("response")
    if response is None or (isinstance(response, str) and response.strip() == ""):
        reasons.append("missing_model_response")

    img_status = record.get("image_verification_status")
    if img_status not in {"verified", "not_applicable"}:
        reasons.append(f"image_status_is_{img_status}")

    # Deduplicate preserving order
    unique_reasons = list(dict.fromkeys(reasons))
    record["ineligible_reasons"] = unique_reasons
    record["eligible_for_annotation"] = len(unique_reasons) == 0
    return record


def build_inventory(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply eligibility checks across all records."""
    return [evaluate_eligibility(rec) for rec in records]


def save_inventory(records: list[dict[str, Any]], path: Path) -> Path:
    """Persist full sample inventory to JSONL."""
    return write_jsonl(path, records)


def load_inventory(path: Path) -> list[dict[str, Any]]:
    """Load sample inventory from JSONL."""
    return read_jsonl(path)
