"""Shared constants, schemas, and I/O helpers for the D02 pipeline."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

D02_SCHEMA_VERSION = "1.0"
ANNOTATION_GUIDELINE_VERSION = "1.0-draft"

VALID_LABELS = ("correct", "false_premise", "unclear")
ANNOTATION_STATUSES = ("UNLABELED", "ANNOTATED", "REVIEW_PENDING")
REVIEW_STATUSES = ("PENDING", "APPROVED", "REJECTED", "DISPUTED")
INFERENCE_STATUSES = ("completed", "failed", "queued", "running", "unknown")

TEMPLATE_COLUMNS = (
    "annotation_id",
    "sample_id",
    "run_id",
    "dataset_id",
    "model_id",
    "image_ref",
    "question",
    "response",
    "label",
    "reason",
    "evidence",
    "annotator_id",
    "annotation_status",
    "review_status",
)

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def make_record_uid(run_id: str, sample_id: str) -> str:
    """Build canonical record identifier from run_id and sample_id."""
    return f"{run_id}::{sample_id}"


def make_annotation_id(run_id: str, sample_id: str) -> str:
    """Build canonical annotation identifier from run_id and sample_id."""
    return f"ann::{run_id}::{sample_id}"


def read_json(path: Path) -> Any:
    """Read a JSON file using utf-8-sig so BOM files work seamlessly on Windows."""
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path: Path, data: Any) -> Path:
    """Write formatted UTF-8 JSON to disk, creating parent directories if needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file line by line, skipping empty lines."""
    target = Path(path)
    records: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8-sig") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                item = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {target}:{line_no}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object at {target}:{line_no}")
            records.append(item)
    return records


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> Path:
    """Write records as UTF-8 JSONL, creating parent directories if needed."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return target


def normalize_inference_status(raw_status: Any, response: Any = None) -> str:
    """Map heterogeneous source inference statuses into canonical D02 statuses."""
    if raw_status is None:
        return "completed" if isinstance(response, str) and response.strip() else "unknown"
    text = str(raw_status).strip().lower()
    mapping = {
        "completed": "completed",
        "success": "completed",
        "succeeded": "completed",
        "ok": "completed",
        "done": "completed",
        "failed": "failed",
        "fail": "failed",
        "error": "failed",
        "queued": "queued",
        "pending": "queued",
        "running": "running",
        "in_progress": "running",
    }
    return mapping.get(text, "unknown")
