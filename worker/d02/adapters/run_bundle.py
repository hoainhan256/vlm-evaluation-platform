"""Adapter for VLM Evaluation Platform run-bundle v1.0 JSON files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import read_json
from ..registry import SourceEntry
from .base import BaseAdapter, RawRecord, register_adapter


@register_adapter("run_bundle")
class RunBundleAdapter(BaseAdapter):
    """Ingest a JSON file conforming to contracts/run-bundle.schema.json."""

    def load(self, source: SourceEntry) -> list[RawRecord]:
        path = Path(source.source_path)
        bundle = read_json(path)
        if not isinstance(bundle, dict):
            raise ValueError(f"Expected JSON object in run bundle: {path}")
        if bundle.get("schema_version") != "1.0":
            raise ValueError(f"Unsupported run-bundle schema_version: {bundle.get('schema_version')!r}")

        samples = bundle.get("samples")
        if not isinstance(samples, list):
            raise ValueError(f"Run bundle missing 'samples' list: {path}")

        model_obj: dict[str, Any] = bundle.get("model") or {}
        dataset_obj: dict[str, Any] = bundle.get("dataset") or {}
        run_id = bundle.get("run_id") or source.run_id
        dataset_id = dataset_obj.get("id") or source.dataset_id
        dataset_name = dataset_obj.get("label") or source.dataset_name
        dataset_version = dataset_obj.get("revision") or source.dataset_version
        model_id = model_obj.get("id") or source.model_id
        model_name = model_obj.get("label") or source.model_name
        model_revision = model_obj.get("revision") or source.model_revision

        records: list[RawRecord] = []
        for sample in samples:
            if not isinstance(sample, dict):
                raise ValueError(f"Each sample in run bundle {path} must be an object")
            metadata = dict(sample.get("metadata") or {})
            group_id = metadata.get("group_id")
            image_id = metadata.get("image_id")
            records.append(
                RawRecord(
                    source_id=source.source_id,
                    original_source_path=str(path),
                    run_id=run_id,
                    sample_id=sample.get("sample_id"),
                    image_id=image_id,
                    image_ref=sample.get("image_ref"),
                    question=sample.get("question"),
                    response=sample.get("response"),
                    reference=sample.get("reference"),
                    inference_status=sample.get("status"),
                    inference_error=sample.get("error"),
                    dataset_id=dataset_id,
                    dataset_name=dataset_name,
                    dataset_version=dataset_version,
                    benchmark_name=source.benchmark_name if source.benchmark_name != "unknown" else dataset_name,
                    model_id=model_id,
                    model_name=model_name,
                    model_revision=model_revision,
                    group_id=str(group_id) if group_id is not None else None,
                    benchmark_evaluation=sample.get("evaluation"),
                    metadata=metadata,
                )
            )
        return records
