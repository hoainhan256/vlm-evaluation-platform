"""Run-bundle construction helpers for B06 evaluator outputs."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping, Sequence

from worker.datasets.io import validate_run_bundle


def build_evaluated_bundle(
    *,
    run_id: str,
    model_id: str,
    model_label: str,
    model_revision: str | None,
    dataset_id: str,
    dataset_label: str,
    dataset_revision: str | None,
    protocol: str,
    samples: Sequence[Mapping[str, Any]],
    metrics: Sequence[Mapping[str, Any]],
    evaluated_samples: int,
) -> dict[str, Any]:
    """Build a validated imported bundle without changing its source records."""
    statuses = {row.get("status") for row in samples}
    if statuses == {"completed"}:
        run_status = "completed"
    elif "running" in statuses or ("completed" in statuses and "queued" in statuses):
        run_status = "running"
    elif "failed" in statuses:
        run_status = "failed"
    elif statuses == {"queued"}:
        run_status = "queued"
    else:
        run_status = "failed"
    bundle = {
        "schema_version": "1.0",
        "run_id": run_id,
        "source": "imported",
        "model": {"id": model_id, "label": model_label, "revision": model_revision},
        "dataset": {"id": dataset_id, "label": dataset_label, "revision": dataset_revision},
        "status": run_status,
        "progress": {
            "requested": len(samples),
            "outputs": sum(row.get("status") == "completed" for row in samples),
        },
        "benchmark": {
            "protocol": protocol,
            "evaluated_samples": evaluated_samples,
            "metrics": [dict(metric) for metric in metrics],
        },
        "samples": [dict(row) for row in samples],
    }
    return validate_run_bundle(bundle)


def update_run_bundle_evaluations(
    source_bundle: Mapping[str, Any],
    sample_results: Sequence[Mapping[str, Any]],
    *,
    protocol: str,
    metrics: Sequence[Mapping[str, Any]],
    evaluated_samples: int,
) -> dict[str, Any]:
    """Return a schema-validated evaluated copy while retaining source, progress and findings."""
    bundle = deepcopy(dict(source_bundle))
    source_samples = bundle.get("samples")
    if not isinstance(source_samples, list):
        raise ValueError("source bundle samples must be a list")
    by_id: dict[str, Mapping[str, Any]] = {}
    for result in sample_results:
        sid = result.get("sample_id")
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError("evaluation result has no sample_id")
        if sid in by_id:
            raise ValueError(f"duplicate evaluation result sample_id: {sid}")
        by_id[sid] = result
    source_by_id = {sample.get("sample_id"): sample for sample in source_samples if isinstance(sample, dict)}
    unknown = sorted(set(by_id) - set(source_by_id))
    if unknown:
        raise ValueError(f"evaluation results contain unknown sample_id(s): {unknown}")
    for sid, result in by_id.items():
        source_by_id[sid]["evaluation"] = deepcopy(result.get("evaluation"))
    bundle["benchmark"] = {
        "protocol": protocol,
        "evaluated_samples": evaluated_samples,
        "metrics": [dict(metric) for metric in metrics],
    }
    return validate_run_bundle(bundle)


def make_sample(
    *,
    sample_id: str,
    question: str,
    image_ref: str | None,
    reference: str | None,
    metadata: Mapping[str, Any],
    response: str | None,
    status: str,
    evaluation: Mapping[str, Any] | None,
    error: str | None = None,
) -> dict[str, Any]:
    sample: dict[str, Any] = {
        "sample_id": sample_id,
        "question": question,
        "image_ref": image_ref,
        "reference": reference,
        "metadata": dict(metadata),
        "status": status,
        "response": response,
        "evaluation": dict(evaluation) if evaluation is not None else None,
        "findings": [],
    }
    if error:
        sample["error"] = error
    return sample


def ratio_metric(key: str, label: str, value: float) -> dict[str, Any]:
    return {"key": key, "label": label, "value": value, "unit": "ratio"}


def count_metric(key: str, label: str, value: int) -> dict[str, Any]:
    return {"key": key, "label": label, "value": value, "unit": "count"}
