"""Protocol-neutral sample joining and evaluation helpers for B06."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from worker.datasets.base import EvaluationInput


class EvaluationError(ValueError):
    """Raised for malformed or ambiguously joined evaluation inputs."""


@dataclass(frozen=True, slots=True)
class EvaluationRecord:
    """Reference-bearing evaluator view; never pass this object to model inference."""

    sample_id: str
    question: str
    response: str | None
    reference: str | None
    metadata: Mapping[str, Any]
    reference_details: str | None = None
    status: str = "completed"
    error: str | None = None
    existing_evaluation: Mapping[str, Any] | None = None


def _index_unique(rows: Sequence[Mapping[str, Any]], label: str) -> dict[str, Mapping[str, Any]]:
    index: dict[str, Mapping[str, Any]] = {}
    for position, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise EvaluationError(f"{label}[{position}] must be an object")
        sid = row.get("sample_id")
        if not isinstance(sid, str) or not sid.strip():
            raise EvaluationError(f"{label}[{position}].sample_id must be a non-empty string")
        if sid in index:
            raise EvaluationError(f"Duplicate sample_id in {label}: {sid}")
        index[sid] = row
    return index


def join_worker_outputs(
    worker_outputs: Sequence[Mapping[str, Any]],
    evaluation_inputs: Mapping[str, EvaluationInput],
) -> list[EvaluationRecord]:
    """Join direct worker outputs with adapter references by exact sample_id."""
    if not isinstance(evaluation_inputs, Mapping):
        raise EvaluationError("evaluation_inputs must map sample_id to EvaluationInput")
    outputs = _index_unique(worker_outputs, "worker_outputs")
    for sid, item in evaluation_inputs.items():
        if not isinstance(sid, str) or not sid.strip() or not isinstance(item, EvaluationInput):
            raise EvaluationError("evaluation_inputs entries must be sample_id: EvaluationInput")
        if item.sample_id != sid:
            raise EvaluationError(f"EvaluationInput key {sid!r} does not match its sample_id")
    unknown = sorted(set(outputs) - set(evaluation_inputs))
    missing = sorted(set(evaluation_inputs) - set(outputs))
    if unknown or missing:
        details = []
        if missing:
            details.append(f"missing worker outputs for {missing}")
        if unknown:
            details.append(f"worker outputs without reference inputs {unknown}")
        raise EvaluationError("; ".join(details))

    records: list[EvaluationRecord] = []
    for sid, eval_input in evaluation_inputs.items():
        row = outputs[sid]
        status = row.get("status", "completed" if row.get("response") is not None else "queued")
        if status not in {"queued", "running", "completed", "failed"}:
            raise EvaluationError(f"Unsupported status {status!r} for {sid}")
        response = row.get("response")
        if response is not None and not isinstance(response, str):
            raise EvaluationError(f"response for {sid} must be a string or null")
        if status == "completed" and response is None:
            raise EvaluationError(f"Completed sample {sid} has no response")
        error = row.get("error")
        if error is not None and not isinstance(error, str):
            raise EvaluationError(f"error for {sid} must be a string")
        records.append(EvaluationRecord(
            sample_id=sid,
            question=eval_input.question,
            response=response,
            reference=eval_input.reference,
            metadata=dict(eval_input.metadata),
            reference_details=eval_input.reference_details,
            status=status,
            error=error,
            existing_evaluation=row.get("evaluation") if isinstance(row.get("evaluation"), Mapping) else None,
        ))
    return records


def evaluate_records(
    records: Sequence[EvaluationRecord],
    *,
    protocol: str,
    scorer: Callable[[EvaluationRecord], Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Apply one dataset protocol, preserving unfinished/failed samples without invented scores."""
    if not isinstance(protocol, str) or not protocol.strip():
        raise EvaluationError("protocol must be a non-empty string")
    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    for record in records:
        if record.sample_id in seen:
            raise EvaluationError(f"Duplicate sample_id in records: {record.sample_id}")
        seen.add(record.sample_id)
        entry: dict[str, Any] = {"sample_id": record.sample_id, "status": record.status, "evaluation": None}
        if record.status == "completed":
            if record.reference is None:
                raise EvaluationError(f"Completed sample {record.sample_id} has no reference")
            if record.response is None:
                raise EvaluationError(f"Completed sample {record.sample_id} has no response")
            scored = scorer(record)
            if not isinstance(scored, Mapping):
                raise EvaluationError(f"Scorer returned a non-object for {record.sample_id}")
            entry["evaluation"] = {"protocol": protocol, "result": dict(scored)}
        results.append(entry)
    return results
