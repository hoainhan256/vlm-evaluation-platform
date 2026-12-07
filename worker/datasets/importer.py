"""Run-bundle builder and historical inference response importer for B05."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from .base import DatasetInfo, DatasetSample, DatasetValidationError, _require_nonempty_str
from .hallusionbench import try_derive_hb_sample_id
from .io import read_records_utf8, validate_run_bundle
from .mmhal import _derive_mmhal_sample_ids, _parse_int_id
from .pope import (
    _detect_filename_strategy,
    _discover_pope_files,
    _infer_strategies_from_sample_ids,
    _normalize_strategies,
    try_derive_pope_sample_id,
)
from .registry import get_dataset_adapter

_RESPONSE_KEYS = ("raw_prediction", "raw_output", "raw_response", "response", "model_answer", "prediction", "output", "model_output")
_STATUS_MAP = {
    "completed": "completed",
    "success": "completed",
    "succeeded": "completed",
    "ok": "completed",
    "done": "completed",
    "failed": "failed",
    "fail": "failed",
    "error": "failed",
    "running": "running",
    "in_progress": "running",
    "queued": "queued",
    "pending": "queued",
}


def build_queued_bundle(
    *,
    run_id: str,
    model_id: str,
    model_label: str,
    dataset_info: DatasetInfo,
    samples: Sequence[DatasetSample],
    model_revision: str | None = None,
    include_reference: bool = True,
) -> dict[str, Any]:
    """Construct a schema-valid queued run-bundle v1.0 for B03 Runner initialization."""
    _require_nonempty_str(run_id, "run_id")
    _require_nonempty_str(model_id, "model_id")
    _require_nonempty_str(model_label, "model_label")
    if model_revision is not None:
        _require_nonempty_str(model_revision, "model_revision")
    if not samples:
        raise DatasetValidationError("Cannot build a run-bundle with zero samples")

    bundle: dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": run_id,
        "source": "worker",
        "model": {
            "id": model_id,
            "label": model_label,
            "revision": model_revision,
        },
        "dataset": dataset_info.to_component(),
        "status": "queued",
        "progress": {
            "requested": len(samples),
            "outputs": 0,
        },
        "benchmark": None,
        "samples": [
            sample.to_bundle_sample(include_reference=include_reference) for sample in samples
        ],
    }
    return validate_run_bundle(bundle)


def _extract_raw_response(row: dict[str, Any]) -> str | None:
    for key in _RESPONSE_KEYS:
        val = row.get(key)
        if val is not None:
            if isinstance(val, bool):
                raise DatasetValidationError(f"Boolean value is invalid for {key!r}")
            return str(val)
    return None


def _normalize_status(row: dict[str, Any], raw_response: str | None, sample_id: str) -> str:
    raw_status = row.get("status")
    if raw_status is None:
        raw_status = row.get("inference_status")

    if raw_status is not None and str(raw_status).strip() != "":
        key = str(raw_status).strip().lower()
        mapped = _STATUS_MAP.get(key)
        if mapped is None:
            raise DatasetValidationError(
                f"Unsupported inference status {raw_status!r} in sample {sample_id}"
            )
        return mapped

    if raw_response is not None:
        return "completed"
    return "queued"


def _has_explicit_mmhal_id(row: dict[str, Any]) -> bool:
    raw_sid = row.get("sample_id")
    if raw_sid is not None and str(raw_sid).strip():
        return True
    raw_id = row.get("id")
    if _parse_int_id(raw_id) is not None:
        return True
    return isinstance(raw_id, str) and bool(raw_id.strip())


def _index_response_rows(
    dataset_id: str,
    responses_path: Path,
    *,
    strategies: Sequence[str] | None = None,
    sample_ids: Sequence[str] | None = None,
    default_strategy: str | None = None,
) -> tuple[list[dict[str, Any]], list[str], dict[str, dict[str, Any]]]:
    ds_key = dataset_id.strip().lower()
    if ds_key == "pope":
        explicit_strategies = _normalize_strategies(strategies)
        inferred_strategies = (
            explicit_strategies
            if explicit_strategies is not None
            else _infer_strategies_from_sample_ids(sample_ids)
        )
        files = _discover_pope_files(responses_path, inferred_strategies)
        all_rows: list[dict[str, Any]] = []
        row_sids: list[str] = []
        by_sid: dict[str, dict[str, Any]] = {}
        for fpath in files:
            fstrat = _detect_filename_strategy(fpath)
            for row in read_records_utf8(fpath):
                sid, strat = try_derive_pope_sample_id(
                    row,
                    file_strategy=fstrat,
                    default_strategy=default_strategy,
                )
                if explicit_strategies is not None and strat is not None and strat not in explicit_strategies:
                    continue
                all_rows.append(row)
                row_sids.append(sid)
                if sid:
                    if sid in by_sid:
                        raise DatasetValidationError(f"Duplicate sample_id in responses: {sid}")
                    by_sid[sid] = row
        return all_rows, row_sids, by_sid

    rows = read_records_utf8(responses_path)
    row_sids = []
    by_sid = {}

    if ds_key == "mmhal":
        derived_ids = _derive_mmhal_sample_ids(rows)
        for derived_sid, row in zip(derived_ids, rows):
            sid = derived_sid if _has_explicit_mmhal_id(row) else ""
            row_sids.append(sid)
            if sid:
                if sid in by_sid:
                    raise DatasetValidationError(f"Duplicate sample_id in responses: {sid}")
                by_sid[sid] = row
        return rows, row_sids, by_sid

    for row in rows:
        if ds_key == "hallusionbench":
            sid = try_derive_hb_sample_id(row)
        else:
            raw_sid = row.get("sample_id")
            sid = str(raw_sid).strip() if raw_sid is not None and str(raw_sid).strip() else ""
        row_sids.append(sid)
        if sid:
            if sid in by_sid:
                raise DatasetValidationError(f"Duplicate sample_id in responses: {sid}")
            by_sid[sid] = row
    return rows, row_sids, by_sid


def import_historical_run(
    *,
    dataset_id: str,
    responses_path: Path,
    run_id: str,
    model_id: str,
    model_label: str,
    model_revision: str | None = None,
    template_path: Path | None = None,
    artifact_root: Path | None = None,
    dataset_revision: str | None = None,
    **adapter_kwargs: Any,
) -> dict[str, Any]:
    """Import historical model responses into a schema-validated run-bundle v1.0 (source='imported')."""
    _require_nonempty_str(run_id, "run_id")
    _require_nonempty_str(model_id, "model_id")
    _require_nonempty_str(model_label, "model_label")
    if model_revision is not None:
        _require_nonempty_str(model_revision, "model_revision")

    resp_path = Path(responses_path)
    canonical_src = Path(template_path) if template_path is not None else resp_path

    adapter = get_dataset_adapter(dataset_id)
    loaded = adapter.load_dataset(
        canonical_src,
        artifact_root=artifact_root,
        revision=dataset_revision,
        **adapter_kwargs,
    )
    if not loaded.samples:
        raise DatasetValidationError("Dataset source yielded zero samples")

    resp_rows, row_sids, resp_by_sid = _index_response_rows(
        adapter.descriptor.id,
        resp_path,
        strategies=adapter_kwargs.get("strategies"),
        sample_ids=adapter_kwargs.get("sample_ids"),
        default_strategy=adapter_kwargs.get("default_strategy"),
    )

    has_scope_narrowing = (
        adapter_kwargs.get("sample_ids") is not None
        or adapter_kwargs.get("offset", 0) != 0
        or adapter_kwargs.get("limit") is not None
    )
    total_canonical_rows: int | None = None

    def _matches_question(candidate: dict[str, Any], expected_question: str) -> bool:
        cand_q = candidate.get("question")
        if cand_q is None:
            cand_q = candidate.get("text")
        return cand_q is None or not str(cand_q).strip() or str(cand_q).strip() == expected_question

    matched_pairs: list[tuple[DatasetSample, dict[str, Any]]] = []
    for idx, sample in enumerate(loaded.samples):
        row = resp_by_sid.get(sample.sample_id)
        # Positional / source_index fallback is allowed ONLY when the response row carries no explicit/derived ID
        if row is None:
            source_idx = sample.metadata.get("source_index")
            if isinstance(source_idx, int) and not isinstance(source_idx, bool):
                if 0 <= source_idx < len(resp_rows) and row_sids[source_idx] == "":
                    can_align = template_path is None
                    if not can_align:
                        if total_canonical_rows is None:
                            total_canonical_rows = len(read_records_utf8(canonical_src))
                        can_align = len(resp_rows) == total_canonical_rows
                    if can_align and _matches_question(resp_rows[source_idx], sample.question):
                        row = resp_rows[source_idx]
            elif (
                not has_scope_narrowing
                and len(resp_rows) == len(loaded.samples)
                and row_sids[idx] == ""
                and _matches_question(resp_rows[idx], sample.question)
            ):
                row = resp_rows[idx]

        if row is None:
            raise DatasetValidationError(
                f"Missing response record for canonical sample {sample.sample_id} in {resp_path}"
            )
        if not _matches_question(row, sample.question):
            raise DatasetValidationError(f"Response question does not match canonical sample {sample.sample_id}")
        matched_pairs.append((sample, row))

    if all(
        not str(r.get("status") or r.get("inference_status") or "").strip()
        and (_extract_raw_response(r) or "").strip() == ""
        for _, r in matched_pairs
    ):
        raise DatasetValidationError(
            f"All response fields in {resp_path} are empty with no explicit status; "
            "refusing to import an unfilled dataset template as a completed run"
        )

    bundle_samples: list[dict[str, Any]] = []
    for sample, row in matched_pairs:
        raw_response = _extract_raw_response(row)
        status = _normalize_status(row, raw_response, sample.sample_id)
        entry = sample.to_bundle_sample(include_reference=True)
        entry["status"] = status

        if status == "completed":
            if raw_response is None:
                raise DatasetValidationError(
                    f"Completed sample {sample.sample_id} is missing a response string"
                )
            entry["response"] = raw_response
        else:
            entry["response"] = None
            raw_error = row.get("error")
            if raw_error is None:
                raw_error = row.get("inference_error")
            if raw_error is not None and str(raw_error).strip():
                entry["error"] = str(raw_error).strip()
            elif status == "failed":
                entry["error"] = "Historical inference failed"

        bundle_samples.append(entry)

    statuses = {s["status"] for s in bundle_samples}
    completed_count = sum(s["status"] == "completed" for s in bundle_samples)
    if completed_count == len(bundle_samples):
        bundle_status = "completed"
    elif "failed" in statuses:
        bundle_status = "failed"
    elif "running" in statuses or completed_count > 0:
        bundle_status = "running"
    else:
        bundle_status = "queued"

    bundle: dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": run_id,
        "source": "imported",
        "model": {
            "id": model_id,
            "label": model_label,
            "revision": model_revision,
        },
        "dataset": loaded.info.to_component(),
        "status": bundle_status,
        "progress": {
            "requested": len(bundle_samples),
            "outputs": completed_count,
        },
        "benchmark": None,
        "samples": bundle_samples,
    }
    return validate_run_bundle(bundle)
