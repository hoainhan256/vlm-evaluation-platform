"""Adapters for MMHal-Bench inference results and evaluation packages."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import read_json, read_jsonl
from ..registry import SourceEntry
from .base import BaseAdapter, RawRecord, register_adapter


def _read_items(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load MMHal records from JSON or JSONL and return (records, top_level_meta)."""
    if path.suffix.lower() == ".jsonl":
        return read_jsonl(path), {}
    payload = read_json(path)
    if isinstance(payload, list):
        return payload, {}
    if isinstance(payload, dict):
        for key in ("records", "samples", "results", "data"):
            if isinstance(payload.get(key), list):
                meta = {k: v for k, v in payload.items() if k != key}
                return payload[key], meta
    raise ValueError(f"Unsupported MMHal JSON structure in {path}")


def _build_auxiliary_index(path_str: str | None) -> dict[str, dict[str, Any]]:
    """Index auxiliary MMHal template/eval file by sample/image ID for lossless enrichment."""
    if not path_str:
        return {}
    aux_path = Path(path_str)
    items, _ = _read_items(aux_path)
    index: dict[str, dict[str, Any]] = {}
    for item in items:
        for key in ("image_id", "id", "sample_id"):
            val = item.get(key)
            if val is not None and str(val).strip():
                index[str(val).strip()] = item
    return index


def _extract_image_ref(item: dict[str, Any], aux: dict[str, Any]) -> str | None:
    """Select the most informative image reference available without fabricating paths."""
    for candidate in (
        item.get("image_filename"),
        aux.get("image_filename"),
        item.get("image_path"),
        aux.get("image_path"),
        item.get("image_src"),
        aux.get("image_src"),
        item.get("image"),
        aux.get("image"),
    ):
        if candidate is not None and str(candidate).strip():
            return str(candidate).strip()
    return None


@register_adapter("mmhal_inference")
class MmhalInferenceAdapter(BaseAdapter):
    """Ingest MMHal-Bench inference outputs (e.g. qwen3_mmhal_responses.json)."""

    def load(self, source: SourceEntry) -> list[RawRecord]:
        path = Path(source.source_path)
        items, top_meta = _read_items(path)
        aux_index = _build_auxiliary_index(source.dataset_source_path)
        config_meta = read_json(Path(source.config_source_path)) if source.config_source_path else {}

        model_id = config_meta.get("model_id") or top_meta.get("model") or source.model_id
        dataset_id = config_meta.get("dataset") or top_meta.get("dataset") or source.dataset_id

        records: list[RawRecord] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"Expected object at index {idx} in {path}")
            sample_id = item.get("sample_id") or item.get("id") or item.get("image_id")
            aux = aux_index.get(str(sample_id), {}) if sample_id is not None else {}
            image_id = item.get("image_id") or aux.get("image_id") or item.get("id")
            image_ref = _extract_image_ref(item, aux)

            metadata: dict[str, Any] = {}
            for key in ("question_type", "question_topic", "image_content", "image_src", "image_filename"):
                val = item.get(key) if item.get(key) is not None else aux.get(key)
                if val is not None:
                    metadata[key] = val
            if item.get("image") is not None:
                metadata["raw_image_field"] = item.get("image")
            if config_meta:
                metadata["inference_config"] = config_meta

            response = item.get("model_answer")
            if response is None:
                response = item.get("response")

            reference = item.get("ground_truth")
            if reference is None:
                reference = item.get("gt_answer") or aux.get("gt_answer") or item.get("ground_truth_answer")

            records.append(
                RawRecord(
                    source_id=source.source_id,
                    original_source_path=str(path),
                    run_id=item.get("run_id") or source.run_id,
                    sample_id=sample_id,
                    image_id=image_id,
                    image_ref=image_ref,
                    question=item.get("question") or aux.get("question"),
                    response=response,
                    reference=reference,
                    inference_status=item.get("inference_status") or item.get("status"),
                    inference_error=item.get("error"),
                    dataset_id=dataset_id,
                    dataset_name=source.dataset_name if source.dataset_name != "unknown" else "MMHal-Bench",
                    dataset_version=source.dataset_version,
                    benchmark_name=source.benchmark_name if source.benchmark_name != "unknown" else "MMHal-Bench",
                    model_id=model_id,
                    model_name=source.model_name if source.model_name != "unknown" else str(model_id),
                    model_revision=source.model_revision,
                    group_id=str(item.get("group_id")) if item.get("group_id") is not None else None,
                    metadata=metadata,
                )
            )
        return records


@register_adapter("mmhal_eval")
class MmhalEvalAdapter(BaseAdapter):
    """Ingest evaluated MMHal-Bench files while keeping benchmark scores separate from D02 labels."""

    def load(self, source: SourceEntry) -> list[RawRecord]:
        path = Path(source.source_path)
        items, top_meta = _read_items(path)
        model_id = top_meta.get("model") or source.model_id
        benchmark_name = top_meta.get("benchmark") or (
            source.benchmark_name if source.benchmark_name != "unknown" else "MMHal-Bench"
        )

        records: list[RawRecord] = []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                raise ValueError(f"Expected object at index {idx} in {path}")
            sample_id = item.get("id") or item.get("sample_id") or item.get("image_id")
            metadata = {
                key: item[key]
                for key in ("question_type", "question_topic", "image_content", "image_source", "image_filename")
                if key in item and item[key] is not None
            }
            if "image_source" in metadata and "image_src" not in metadata:
                metadata["image_src"] = metadata["image_source"]

            bench_eval = None
            if any(k in item for k in ("score", "hallucination_detected", "evaluation_status")):
                bench_eval = {
                    "protocol": benchmark_name,
                    "result": {
                        k: item[k]
                        for k in (
                            "score",
                            "hallucination_detected",
                            "hallucination_evidence",
                            "evaluation_status",
                            "accuracy_comment",
                            "visual_grounding_comment",
                            "score_rationale",
                            "evaluator_method",
                        )
                        if k in item
                    },
                }

            records.append(
                RawRecord(
                    source_id=source.source_id,
                    original_source_path=str(path),
                    run_id=item.get("run_id") or source.run_id,
                    sample_id=sample_id,
                    image_id=item.get("image_id") or sample_id,
                    image_ref=item.get("image_filename") or item.get("image_source") or item.get("image_src"),
                    question=item.get("question"),
                    response=item.get("model_answer") if item.get("model_answer") is not None else item.get("response"),
                    reference=item.get("ground_truth_answer") or item.get("gt_answer") or item.get("ground_truth"),
                    inference_status=item.get("inference_status") or item.get("status"),
                    inference_error=item.get("error"),
                    dataset_id=source.dataset_id,
                    dataset_name=source.dataset_name if source.dataset_name != "unknown" else benchmark_name,
                    dataset_version=source.dataset_version,
                    benchmark_name=benchmark_name,
                    model_id=model_id,
                    model_name=source.model_name if source.model_name != "unknown" else str(model_id),
                    model_revision=source.model_revision,
                    group_id=str(item.get("group_id")) if item.get("group_id") is not None else None,
                    benchmark_evaluation=bench_eval,
                    metadata=metadata,
                )
            )
        return records
