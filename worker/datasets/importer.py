"""Run-bundle builder and historical inference response importer for B05."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from .base import DatasetInfo, DatasetSample, DatasetValidationError, _require_nonempty_str
from .io import read_records_utf8, validate_run_bundle
from .mmhal import _derive_mmhal_sample_ids
from .pope import _detect_filename_strategy, _discover_pope_files
from .registry import get_dataset_adapter

_RESPONSE_KEYS = ("response", "model_answer", "prediction", "output", "model_output")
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


def _index_response_rows(
    dataset_id: str,
    responses_path: Path,
    *,
    default_strategy: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    ds_key = dataset_id.strip().lower()
    if ds_key == "pope" and responses_path.is_dir():
        files = _discover_pope_files(responses_path, None)
        all_rows: list[dict[str, Any]] = []
        by_sid: dict[str, dict[str, Any]] = {}
        for fpath in files:
            fstrat = _detect_filename_strategy(fpath)
            for row in read_records_utf8(fpath):
                all_rows.append(row)
                sid = row.get("sample_id")
                if sid is None or not str(sid).strip():
                    strat = (
                        row.get("strategy")
                        or row.get("category")
                        or row.get("pope_strategy")
                        or fstrat
                        or default_strategy
                    )
                    qid = row.get("question_id") if row.get("question_id") is not None else row.get("id")
                    if strat and qid is not None:
                        sid = f"pope-{str(strat).strip().lower()}-{str(qid).strip()}"
                if sid is not None and str(sid).strip():
                    by_sid[str(sid).strip()] = row
        return all_rows, by_sid

    rows = read_records_utf8(responses_path)
    by_sid = {}
    if ds_key == "mmhal":
        derived_ids = _derive_mmhal_sample_ids(rows)
        for sid, row in zip(derived_ids, rows):
            if sid in by_sid:
                raise DatasetValidationError(f"Duplicate sample_id in responses: {sid}")
            by_sid[sid] = row
        return rows, by_sid

    fstrat = _detect_filename_strategy(responses_path) if ds_key == "pope" else None
    for row in rows:
        raw_sid = row.get("sample_id")
        if raw_sid is not None and str(raw_sid).strip():
            sid = str(raw_sid).strip()
        elif ds_key == "pope":
            strat = (
                row.get("strategy")
                or row.get("category")
                or row.get("pope_strategy")
                or fstrat
                or default_strategy
            )
            qid = row.get("question_id") if row.get("question_id") is not None else row.get("id")
            sid = f"pope-{str(strat).strip().lower()}-{str(qid).strip()}" if strat and qid is not None else ""
        else:
            sid = ""
        if sid:
            if sid in by_sid:
                raise DatasetValidationError(f"Duplicate sample_id in responses: {sid}")
            by_sid[sid] = row
    return rows, by_sid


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

    resp_rows, resp_by_sid = _index_response_rows(
        adapter.descriptor.id,
        resp_path,
        default_strategy=adapter_kwargs.get("default_strategy"),
    )

    matched_pairs: list[tuple[DatasetSample, dict[str, Any]]] = []
    for idx, sample in enumerate(loaded.samples):
        row = resp_by_sid.get(sample.sample_id)
        if row is None and len(resp_rows) == len(loaded.samples):
            row = resp_rows[idx]
        if row is None:
            raise DatasetValidationError(
                f"Missing response record for canonical sample {sample.sample_id} in {resp_path}"
            )
        matched_pairs.append((sample, row))

    # Guard against accidentally importing an unfilled template (all blank strings with no explicit status)
    if all(
        (r.get("status") is None and r.get("inference_status") is None)
        and (_extract_raw_response(r) or "") == ""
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
