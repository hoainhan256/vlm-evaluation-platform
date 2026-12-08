"""D04 integration for running D03 on completed samples in a run bundle.

D03 currently reasons from text fields and does not inspect ``image_ref``.
This module preserves that limitation and does not claim visual verification.
"""

from __future__ import annotations

import copy
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from d03.detector import DEFAULT_DETECTOR_ID, detect_false_premise_sample

Finding = dict[str, str]
Detector = Callable[..., list[Finding]]
_VERDICTS = {"supported", "contradicted", "uncertain"}
_FINDING_FIELDS = {"detector_id", "claim", "verdict", "evidence"}


class D04Error(ValueError):
    """Raised when a bundle, detector result, or D04 operation is invalid."""


class DetectorExecutionError(RuntimeError):
    """Raised when D03 fails or returns findings outside the bundle contract."""


@dataclass(frozen=True)
class DetectionResult:
    """Processed bundle and sample IDs classified by D04."""

    bundle: dict[str, Any]
    processed_sample_ids: list[str]
    missing_inference_sample_ids: list[str]
    skipped_sample_ids: list[str]
    not_selected_sample_ids: list[str]


def _validate_bundle(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(bundle, dict):
        raise D04Error("Bundle must be a dictionary")
    run_id = bundle.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise D04Error("Bundle run_id must be a non-empty string")
    samples = bundle.get("samples")
    if not isinstance(samples, list):
        raise D04Error("Bundle samples must be a list")

    seen: set[str] = set()
    for index, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise D04Error(f"samples[{index}] must be an object")
        sample_id = sample.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise D04Error(f"samples[{index}] is missing a valid sample_id")
        if sample_id in seen:
            raise D04Error(f"Duplicate sample_id: {sample_id}")
        seen.add(sample_id)
        if "status" not in sample:
            raise D04Error(f"Sample {sample_id} is missing status")
        findings = sample.get("findings", [])
        if not isinstance(findings, list):
            raise D04Error(f"Sample {sample_id} findings must be a list")
        for finding in findings:
            _validate_finding(finding, sample_id=sample_id)
    return samples


def _validate_finding(finding: Any, *, sample_id: str) -> None:
    if not isinstance(finding, dict) or set(finding) != _FINDING_FIELDS:
        raise D04Error(f"Sample {sample_id} contains a finding that does not match the contract")
    if any(not isinstance(finding[field], str) or not finding[field].strip() for field in ("detector_id", "claim", "evidence")):
        raise D04Error(f"Sample {sample_id} contains a finding with an empty or invalid text field")
    if not isinstance(finding["verdict"], str) or finding["verdict"] not in _VERDICTS:
        raise D04Error(f"Sample {sample_id} contains an invalid finding verdict")


def process_bundle(
    bundle: dict[str, Any],
    sample_ids: Sequence[str] | None = None,
    *,
    detector_id: str = DEFAULT_DETECTOR_ID,
    detector: Detector | None = None,
) -> DetectionResult:
    """Run D03 on selected completed samples and return a deep-copied bundle.

    Selected samples without completed, non-empty string responses are returned
    as missing inference. Their sample IDs are also included in skipped IDs.
    No inference jobs are created or submitted by this function.
    """
    samples = _validate_bundle(bundle)
    if not isinstance(detector_id, str) or not detector_id.strip():
        raise D04Error("detector_id must be a non-empty string")

    all_ids = [sample["sample_id"] for sample in samples]
    if sample_ids is None:
        selected = set(all_ids)
    else:
        if isinstance(sample_ids, (str, bytes)):
            raise D04Error("sample_ids must be a sequence of sample ID strings")
        selected = set()
        available_ids = set(all_ids)
        for sample_id in sample_ids:
            if not isinstance(sample_id, str) or not sample_id.strip():
                raise D04Error("Each selected sample_id must be a non-empty string")
            if sample_id not in available_ids:
                raise D04Error(f"Selected sample_id does not exist in run {bundle['run_id']}: {sample_id}")
            selected.add(sample_id)

    chosen = [sample for sample in samples if sample["sample_id"] in selected]
    not_selected = [sample_id for sample_id in all_ids if sample_id not in selected]
    ready: list[dict[str, Any]] = []
    missing: list[str] = []
    for sample in chosen:
        response = sample.get("response")
        if sample.get("status") != "completed" or not isinstance(response, str) or not response.strip():
            missing.append(sample["sample_id"])
        else:
            ready.append(sample)

    run = detector or detect_false_premise_sample
    replacements: dict[str, list[Finding]] = {}
    for sample in ready:
        sample_id = sample["sample_id"]
        try:
            findings = run(sample, detector_id=detector_id)
            if not isinstance(findings, list):
                raise ValueError("detector result must be a list")
            for finding in findings:
                _validate_finding(finding, sample_id=sample_id)
                if finding["detector_id"] != detector_id:
                    raise ValueError("detector returned a finding with a different detector_id")
            replacements[sample_id] = copy.deepcopy(findings)
        except Exception as exc:
            raise DetectorExecutionError(f"D03 failed for run {bundle['run_id']}, sample {sample_id}: {exc}") from exc

    output = copy.deepcopy(bundle)
    output_by_id = {sample["sample_id"]: sample for sample in output["samples"]}
    for sample_id, new_findings in replacements.items():
        existing = output_by_id[sample_id].get("findings", [])
        output_by_id[sample_id]["findings"] = [
            finding for finding in existing if finding["detector_id"] != detector_id
        ] + new_findings

    return DetectionResult(
        bundle=output,
        processed_sample_ids=list(replacements),
        missing_inference_sample_ids=missing,
        skipped_sample_ids=list(missing),
        not_selected_sample_ids=not_selected,
    )


def process_bundle_file(
    input_path: str | Path,
    output_path: str | Path,
    sample_ids: Sequence[str] | None = None,
    *,
    detector_id: str = DEFAULT_DETECTOR_ID,
    detector: Detector | None = None,
) -> DetectionResult:
    """Process a JSON bundle and atomically write to a distinct output path."""
    source = Path(input_path)
    destination = Path(output_path)
    if source.resolve() == destination.resolve():
        raise D04Error("Output path must be different from the input bundle path")
    try:
        bundle = json.loads(source.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise D04Error(f"Cannot read input bundle {source}: {exc}") from exc

    result = process_bundle(bundle, sample_ids, detector_id=detector_id, detector=detector)
    temp_name: str | None = None
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=destination.parent,
            prefix=f".{destination.name}.", suffix=".tmp", delete=False,
        ) as temporary:
            temp_name = temporary.name
            json.dump(result.bundle, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temp_name, destination)
        temp_name = None
    except OSError as exc:
        raise D04Error(f"Cannot safely write output bundle {destination}: {exc}") from exc
    finally:
        if temp_name is not None:
            try:
                os.unlink(temp_name)
            except FileNotFoundError:
                pass
    return result
