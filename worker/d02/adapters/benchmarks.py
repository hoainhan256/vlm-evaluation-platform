"""Adapters for POPE, HallusionBench, and extensible tabular JSON/JSONL/CSV datasets."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from ..config import read_json, read_jsonl
from ..registry import SourceEntry
from .base import BaseAdapter, RawRecord, register_adapter


def _load_tabular_rows(path: Path) -> list[dict[str, Any]]:
    """Load rows uniformly from JSON, JSONL, or CSV."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return read_jsonl(path)
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            return [dict(row) for row in reader]
    if suffix == ".json":
        payload = read_json(path)
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            for key in ("records", "samples", "results", "data", "rows"):
                if isinstance(payload.get(key), list):
                    return payload[key]
        raise ValueError(f"JSON file {path} must be a list or contain a records/samples list")
    raise ValueError(f"Unsupported tabular file extension '{suffix}' for {path}")


def _pick_field(row: dict[str, Any], mapping: dict[str, str], target: str, aliases: tuple[str, ...]) -> Any:
    """Pick a field using explicit manifest mapping first, then standard aliases."""
    mapped_key = mapping.get(target)
    if mapped_key and mapped_key in row:
        return row[mapped_key]
    for alias in aliases:
        if alias in row and row[alias] not in (None, ""):
            return row[alias]
    return None


def _build_tabular_records(
    source: SourceEntry,
    default_benchmark: str,
    extra_metadata_keys: tuple[str, ...] = (),
) -> list[RawRecord]:
    path = Path(source.source_path)
    rows = _load_tabular_rows(path)
    mapping = source.field_mapping

    records: list[RawRecord] = []
    consumed_keys = set(mapping.values())
    base_aliases = {
        "sample_id": ("sample_id", "question_id", "id", "qid"),
        "image_id": ("image_id", "img_id"),
        "image_ref": ("image_ref", "image_filename", "image_path", "image", "image_src"),
        "question": ("question", "text", "prompt"),
        "response": ("response", "model_answer", "prediction", "answer", "output"),
        "reference": ("reference", "gt_answer", "ground_truth", "label", "answer_gt"),
        "inference_status": ("inference_status", "status"),
        "inference_error": ("error", "inference_error"),
        "run_id": ("run_id",),
        "group_id": ("group_id", "pair_id"),
    }

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Expected dict row at index {idx} in {path}")
        sample_id = _pick_field(row, mapping, "sample_id", base_aliases["sample_id"])
        image_id = _pick_field(row, mapping, "image_id", base_aliases["image_id"])
        image_ref = _pick_field(row, mapping, "image_ref", base_aliases["image_ref"])
        question = _pick_field(row, mapping, "question", base_aliases["question"])
        response = _pick_field(row, mapping, "response", base_aliases["response"])
        reference = _pick_field(row, mapping, "reference", base_aliases["reference"])
        inf_status = _pick_field(row, mapping, "inference_status", base_aliases["inference_status"])
        inf_error = _pick_field(row, mapping, "inference_error", base_aliases["inference_error"])
        run_id = _pick_field(row, mapping, "run_id", base_aliases["run_id"]) or source.run_id
        group_id = _pick_field(row, mapping, "group_id", base_aliases["group_id"])

        known_used = consumed_keys | {a for vals in base_aliases.values() for a in vals}
        metadata: dict[str, Any] = {}
        for key in extra_metadata_keys:
            if key in row and row[key] is not None:
                metadata[key] = row[key]
        for key, value in row.items():
            if key not in known_used and value not in (None, ""):
                metadata[key] = value

        bench_name = source.benchmark_name if source.benchmark_name != "unknown" else default_benchmark
        records.append(
            RawRecord(
                source_id=source.source_id,
                original_source_path=str(path),
                run_id=str(run_id) if run_id is not None else None,
                sample_id=sample_id,
                image_id=image_id,
                image_ref=str(image_ref) if image_ref is not None else None,
                question=str(question) if question is not None else None,
                response=str(response) if response is not None else None,
                reference=str(reference) if reference is not None else None,
                inference_status=inf_status,
                inference_error=str(inf_error) if inf_error is not None else None,
                dataset_id=source.dataset_id,
                dataset_name=source.dataset_name if source.dataset_name != "unknown" else bench_name,
                dataset_version=source.dataset_version,
                benchmark_name=bench_name,
                model_id=source.model_id,
                model_name=source.model_name,
                model_revision=source.model_revision,
                group_id=str(group_id) if group_id is not None else None,
                metadata=metadata,
            )
        )
    return records


@register_adapter("pope")
class PopeAdapter(BaseAdapter):
    """Ingest POPE benchmark datasets/inference outputs (JSON/JSONL/CSV)."""

    def load(self, source: SourceEntry) -> list[RawRecord]:
        return _build_tabular_records(
            source,
            default_benchmark="POPE",
            extra_metadata_keys=("category", "strategy", "pope_strategy", "split"),
        )


@register_adapter("hallusion_bench")
class HallusionBenchAdapter(BaseAdapter):
    """Ingest HallusionBench datasets/inference outputs while preserving pair/set grouping."""

    def load(self, source: SourceEntry) -> list[RawRecord]:
        records = _build_tabular_records(
            source,
            default_benchmark="HallusionBench",
            extra_metadata_keys=("category", "subcategory", "visual_input", "set_id", "figure_id", "question_id"),
        )
        for rec in records:
            if rec.group_id is None:
                cat = rec.metadata.get("category")
                sub = rec.metadata.get("subcategory")
                set_id = rec.metadata.get("set_id") or rec.metadata.get("figure_id")
                if set_id is not None:
                    rec.group_id = f"hallusion::{cat or 'na'}::{sub or 'na'}::{set_id}"
        return records


@register_adapter("tabular")
class TabularAdapter(BaseAdapter):
    """Generic extensible adapter for custom JSON/JSONL/CSV sources using field_mapping."""

    def load(self, source: SourceEntry) -> list[RawRecord]:
        return _build_tabular_records(source, default_benchmark=source.benchmark_name)
