"""Loaders for D02 ground truth (JSONL) and D03/D04 detector outputs (run_bundle JSON or JSONL)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .schema import (
    DetectorPrediction,
    Finding,
    GroundTruthSample,
    normalize_gt_label,
    normalize_verdict,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            records.append(obj)
    return records


def resolve_ground_truth_paths(inputs: list[Path]) -> list[Path]:
    """Expand files or D02 workspace directories into concrete JSONL file paths."""
    resolved: list[Path] = []
    for path in inputs:
        if not path.exists():
            raise FileNotFoundError(f"Ground-truth path does not exist: {path}")
        if path.is_file():
            resolved.append(path)
            continue
        # If directory is a D02 workspace containing splits/evaluation.jsonl
        direct_eval = path / "splits" / "evaluation.jsonl"
        if direct_eval.is_file():
            resolved.append(direct_eval)
            continue
        # If directory is a root containing multiple D02 workspaces (e.g. d02/data)
        nested = sorted(path.glob("*/splits/evaluation.jsonl"))
        if nested:
            resolved.extend(nested)
            continue
        raise FileNotFoundError(
            f"No splits/evaluation.jsonl found under directory: {path}"
        )
    return resolved


def load_ground_truth(
    inputs: Path | list[Path],
    *,
    only_approved: bool = True,
    split_filter: str | None = None,
) -> list[GroundTruthSample]:
    """Load normalized D02 ground-truth samples from one or more JSONL files/workspaces."""
    paths = resolve_ground_truth_paths([inputs] if isinstance(inputs, Path) else list(inputs))
    samples: list[GroundTruthSample] = []
    seen_uids: set[str] = set()

    for path in paths:
        for raw in _read_jsonl(path):
            review_status = str(raw.get("review_status") or "").strip().upper()
            if only_approved and review_status != "APPROVED":
                continue

            split_val = str(raw.get("split") or "").strip()
            if split_filter and split_val != split_filter:
                continue

            sample_id = str(raw.get("sample_id") or "").strip()
            run_id = str(raw.get("run_id") or "").strip()
            record_uid = str(raw.get("record_uid") or "").strip()
            if not record_uid:
                if not sample_id:
                    raise ValueError(f"Missing record_uid and sample_id in {path}")
                record_uid = f"{run_id}::{sample_id}" if run_id else sample_id

            if record_uid in seen_uids:
                raise ValueError(f"Duplicate ground-truth record_uid: {record_uid}")
            seen_uids.add(record_uid)

            gt_label = normalize_gt_label(raw.get("label"))
            dataset_name = str(
                raw.get("dataset_name") or raw.get("benchmark_name") or raw.get("dataset_id") or "unknown"
            ).strip()
            model_id = str(raw.get("model_id") or raw.get("model_name") or "unknown").strip()

            samples.append(
                GroundTruthSample(
                    record_uid=record_uid,
                    run_id=run_id,
                    sample_id=sample_id,
                    dataset_name=dataset_name,
                    model_id=model_id,
                    question=str(raw.get("question") or ""),
                    response=str(raw.get("response") or ""),
                    gt_label=gt_label,
                    gt_reason=str(raw.get("reason") or ""),
                    gt_evidence=str(raw.get("evidence") or ""),
                    review_status=review_status or "UNKNOWN",
                    split=split_val or "unknown",
                    image_ref=raw.get("image_ref"),
                    reference=raw.get("reference"),
                    metadata=raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {},
                    source_path=str(path),
                )
            )

    return samples


def _parse_findings(raw_findings: Any, default_detector_id: str = "detector") -> tuple[Finding, ...]:
    if raw_findings is None:
        return ()
    if not isinstance(raw_findings, list):
        raise ValueError(f"Expected findings to be a list, got {type(raw_findings).__name__}")
    parsed: list[Finding] = []
    for item in raw_findings:
        if not isinstance(item, dict):
            raise ValueError(f"Each finding must be a JSON object, got {type(item).__name__}")
        detector_id = str(item.get("detector_id") or default_detector_id).strip() or default_detector_id
        claim = str(item.get("claim") or "").strip()
        verdict = normalize_verdict(item.get("verdict"))
        evidence = str(item.get("evidence") or "").strip()
        parsed.append(
            Finding(
                detector_id=detector_id,
                claim=claim,
                verdict=verdict,
                evidence=evidence,
            )
        )
    return tuple(parsed)


def _load_predictions_from_file(path: Path) -> tuple[list[DetectorPrediction], dict[str, Any]]:
    """Load detector predictions from either a run_bundle JSON or a JSONL file."""
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return [], {"source_path": str(path), "format": "empty"}

    # Try full JSON first (run_bundle or JSON array)
    if path.suffix.lower() == ".json":
        payload = json.loads(text)
        if isinstance(payload, dict) and "samples" in payload:
            run_id = str(payload.get("run_id") or "").strip() or None
            predictions: list[DetectorPrediction] = []
            for sample in payload.get("samples", []):
                if not isinstance(sample, dict):
                    raise ValueError(f"Invalid sample entry in {path}")
                sample_id = str(sample.get("sample_id") or "").strip()
                if not sample_id:
                    raise ValueError(f"Missing sample_id in run_bundle {path}")
                record_uid = f"{run_id}::{sample_id}" if run_id else None
                status = str(sample.get("status") or "completed").strip().lower()
                error = sample.get("error")
                findings = _parse_findings(sample.get("findings"))
                detector_id = findings[0].detector_id if findings else None
                predictions.append(
                    DetectorPrediction(
                        record_uid=record_uid,
                        run_id=run_id,
                        sample_id=sample_id,
                        status=status,
                        findings=findings,
                        error=str(error) if error else None,
                        detector_id=detector_id,
                        metadata=sample.get("metadata") if isinstance(sample.get("metadata"), dict) else {},
                    )
                )
            bundle_meta = {
                "source_path": str(path),
                "format": "run_bundle_json",
                "run_id": run_id,
                "schema_version": payload.get("schema_version"),
                "source": payload.get("source"),
                "model": payload.get("model"),
                "dataset": payload.get("dataset"),
            }
            return predictions, bundle_meta

        if isinstance(payload, list):
            rows = payload
        else:
            raise ValueError(
                f"Unsupported JSON structure in {path}. Expected run_bundle object with 'samples' or a list."
            )
    else:
        rows = _read_jsonl(path)

    predictions = []
    for row in rows:
        sample_id = str(row.get("sample_id") or "").strip()
        run_id = str(row.get("run_id") or "").strip() or None
        record_uid = str(row.get("record_uid") or "").strip() or None
        if not sample_id and record_uid and "::" in record_uid:
            run_id_part, sample_id = record_uid.split("::", 1)
            run_id = run_id or run_id_part
        if not sample_id:
            raise ValueError(f"Prediction row missing sample_id in {path}")
        if not record_uid and run_id:
            record_uid = f"{run_id}::{sample_id}"

        status = str(row.get("status") or "completed").strip().lower()
        error = row.get("error")
        default_det = str(row.get("detector_id") or "detector").strip() or "detector"

        if "findings" in row and row["findings"] is not None:
            findings = _parse_findings(row["findings"], default_detector_id=default_det)
        elif "verdict" in row and row["verdict"] is not None:
            findings = (
                Finding(
                    detector_id=default_det,
                    claim=str(row.get("claim") or "").strip(),
                    verdict=normalize_verdict(row["verdict"]),
                    evidence=str(row.get("evidence") or "").strip(),
                ),
            )
        else:
            findings = ()

        predictions.append(
            DetectorPrediction(
                record_uid=record_uid,
                run_id=run_id,
                sample_id=sample_id,
                status=status,
                findings=findings,
                error=str(error) if error else None,
                detector_id=findings[0].detector_id if findings else default_det,
                metadata=row.get("metadata") if isinstance(row.get("metadata"), dict) else {},
            )
        )

    return predictions, {"source_path": str(path), "format": "jsonl_predictions"}


def load_predictions(
    inputs: Path | list[Path],
) -> tuple[list[DetectorPrediction], list[dict[str, Any]]]:
    """Load detector predictions from one or more run_bundle JSON or JSONL files."""
    paths = [inputs] if isinstance(inputs, Path) else list(inputs)
    all_predictions: list[DetectorPrediction] = []
    sources_meta: list[dict[str, Any]] = []

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Prediction file does not exist: {path}")
        preds, meta = _load_predictions_from_file(path)
        all_predictions.extend(preds)
        sources_meta.append(meta)

    return all_predictions, sources_meta
