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


def _load_config_metadata(path_str: str | None) -> dict[str, Any]:
    if not path_str:
        return {}
    cfg_path = Path(path_str)
    payload = read_json(cfg_path)
    return payload if isinstance(payload, dict) else {}


def _pick_field(row: dict[str, Any], mapping: dict[str, str], target: str, aliases: tuple[str, ...]) -> Any:
    """Pick a field using explicit manifest mapping first, then standard aliases."""
    mapped_key = mapping.get(target)
    if mapped_key and mapped_key in row:
        return row[mapped_key]
    for alias in aliases:
        if alias in row and row[alias] not in (None, ""):
            return row[alias]
    return None


def _pick_source_or_cfg(source_val: str, cfg: dict[str, Any], cfg_keys: tuple[str, ...]) -> str:
    if source_val and source_val != "unknown":
        return source_val
    for key in cfg_keys:
        val = cfg.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return source_val


def _build_tabular_records(
    source: SourceEntry,
    default_benchmark: str,
    extra_metadata_keys: tuple[str, ...] = (),
) -> list[RawRecord]:
    path = Path(source.source_path)
    rows = _load_tabular_rows(path)
    cfg = _load_config_metadata(source.config_source_path)
    mapping = source.field_mapping

    model_id = _pick_source_or_cfg(source.model_id, cfg, ("model_id", "model_name", "model_source"))
    model_name = _pick_source_or_cfg(source.model_name, cfg, ("model_name", "model_id", "model_key"))
    model_revision = _pick_source_or_cfg(
        source.model_revision,
        cfg,
        ("resolved_model_revision", "model_revision", "configured_model_revision"),
    )
    dataset_id = _pick_source_or_cfg(source.dataset_id, cfg, ("dataset", "dataset_name", "dataset_source"))
    dataset_version = _pick_source_or_cfg(source.dataset_version, cfg, ("dataset_revision", "dataset_version"))
    default_run_id = _pick_source_or_cfg(source.run_id, cfg, ("run_id", "subset_name", "experiment_id", "inference_timestamp_utc"))

    records: list[RawRecord] = []
    consumed_keys = set(mapping.values())
    base_aliases = {
        "sample_id": ("sample_id", "id", "question_id", "qid"),
        "image_id": ("image_id", "img_id", "image_source"),
        "image_ref": ("image_ref", "image_filename", "image_path", "filename", "image_source", "image", "image_src"),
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
        run_id = _pick_field(row, mapping, "run_id", base_aliases["run_id"]) or default_run_id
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
                sample_id=str(sample_id) if sample_id is not None else None,
                image_id=str(image_id) if image_id is not None else None,
                image_ref=str(image_ref) if image_ref is not None else None,
                question=str(question) if question is not None else None,
                response=str(response) if response is not None else None,
                reference=str(reference) if reference is not None else None,
                inference_status=inf_status,
                inference_error=str(inf_error) if inf_error is not None else None,
                dataset_id=dataset_id,
                dataset_name=source.dataset_name if source.dataset_name != "unknown" else bench_name,
                dataset_version=dataset_version,
                benchmark_name=bench_name,
                model_id=model_id,
                model_name=model_name,
                model_revision=model_revision,
                group_id=str(group_id) if group_id is not None else None,
                metadata=metadata,
            )
        )
    return records


def _index_aux_rows(path_str: str | None) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, ...], dict[str, Any]]]:
    """Index auxiliary benchmark rows by sample_id/id and composite structural keys."""
    if not path_str:
        return {}, {}
    rows = _load_tabular_rows(Path(path_str))
    by_id: dict[str, dict[str, Any]] = {}
    by_tuple: dict[tuple[str, ...], dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        for id_key in ("sample_id", "id"):
            val = row.get(id_key)
            if val is not None and str(val).strip():
                by_id[str(val).strip()] = row
        if all(row.get(k) is not None for k in ("category", "subcategory", "set_id", "figure_id", "question_id")):
            tkey = tuple(str(row[k]).strip() for k in ("category", "subcategory", "set_id", "figure_id", "question_id"))
            by_tuple[tkey] = row
        elif row.get("category") is not None and row.get("question_id") is not None:
            tkey = (str(row["category"]).strip(), str(row["question_id"]).strip())
            by_tuple[tkey] = row
    return by_id, by_tuple


@register_adapter("pope")
class PopeAdapter(BaseAdapter):
    """Ingest POPE benchmark datasets/inference outputs (JSON/JSONL/CSV)."""

    def load(self, source: SourceEntry) -> list[RawRecord]:
        records = _build_tabular_records(
            source,
            default_benchmark="POPE",
            extra_metadata_keys=("category", "strategy", "pope_strategy", "split", "question_id"),
        )
        by_id, by_tuple = _index_aux_rows(source.dataset_source_path)
        if by_id or by_tuple:
            for rec in records:
                aux = by_id.get(str(rec.sample_id))
                if aux is None and rec.metadata.get("category") and rec.metadata.get("question_id"):
                    aux = by_tuple.get((str(rec.metadata["category"]).strip(), str(rec.metadata["question_id"]).strip()))
                if aux:
                    if rec.reference is None:
                        ans = aux.get("answer") or aux.get("gt_answer") or aux.get("label")
                        if ans is not None and str(ans).strip():
                            rec.reference = str(ans).strip()
                    if not rec.image_ref and aux.get("image_source"):
                        rec.image_ref = str(aux["image_source"]).strip()
                    if not rec.image_id and aux.get("image_source"):
                        rec.image_id = str(aux["image_source"]).strip()
        return records


@register_adapter("hallusion_bench")
class HallusionBenchAdapter(BaseAdapter):
    """Ingest HallusionBench datasets/inference outputs while preserving pair/set grouping."""

    def load(self, source: SourceEntry) -> list[RawRecord]:
        records = _build_tabular_records(
            source,
            default_benchmark="HallusionBench",
            extra_metadata_keys=("category", "subcategory", "visual_input", "visual_input_raw", "set_id", "figure_id", "question_id"),
        )
        by_id, by_tuple = _index_aux_rows(source.dataset_source_path)
        for rec in records:
            if rec.group_id is None:
                cat = rec.metadata.get("category")
                sub = rec.metadata.get("subcategory")
                set_id = rec.metadata.get("set_id") or rec.metadata.get("figure_id")
                if set_id is not None:
                    rec.group_id = f"hallusion::{cat or 'na'}::{sub or 'na'}::{set_id}"

            vis = rec.metadata.get("visual_input")
            if vis in (False, 0, "0", "false", "False"):
                rec.metadata["modality"] = "text_only"

            aux = by_id.get(str(rec.sample_id))
            if aux is None and all(rec.metadata.get(k) is not None for k in ("category", "subcategory", "set_id", "figure_id", "question_id")):
                tkey = tuple(str(rec.metadata[k]).strip() for k in ("category", "subcategory", "set_id", "figure_id", "question_id"))
                aux = by_tuple.get(tkey)
            if aux:
                if rec.reference is None:
                    gt = aux.get("gt_answer")
                    if gt in ("0", 0):
                        gt = "no"
                    elif gt in ("1", 1):
                        gt = "yes"
                    if gt is not None and str(gt).strip():
                        rec.reference = str(gt).strip()
                if aux.get("gt_answer_details") and "gt_answer_details" not in rec.metadata:
                    rec.metadata["gt_answer_details"] = aux["gt_answer_details"]
                if aux.get("difficulty") and "difficulty" not in rec.metadata:
                    rec.metadata["difficulty"] = aux["difficulty"]
                if not rec.image_ref and (aux.get("image_path") or aux.get("filename")):
                    rec.image_ref = str(aux.get("image_path") or aux.get("filename")).strip()
                if rec.benchmark_evaluation is None and "is_correct" in aux:
                    rec.benchmark_evaluation = {
                        "protocol": "HallusionBench",
                        "result": {
                            k: aux[k]
                            for k in ("is_correct", "parsed_prediction", "error_type")
                            if k in aux
                        },
                    }
        return records


@register_adapter("tabular")
class TabularAdapter(BaseAdapter):
    """Generic extensible adapter for custom JSON/JSONL/CSV sources using field_mapping."""

    def load(self, source: SourceEntry) -> list[RawRecord]:
        return _build_tabular_records(source, default_benchmark=source.benchmark_name)
