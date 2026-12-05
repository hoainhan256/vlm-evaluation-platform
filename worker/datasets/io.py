"""Streaming UTF-8-SIG JSON/JSONL readers and strict run-bundle v1.0 schema validator."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterator

from .base import DatasetValidationError

_WRAPPER_KEYS = ("samples", "records", "results", "data")

_BUNDLE_KEYS = frozenset(
    {
        "schema_version",
        "run_id",
        "source",
        "model",
        "dataset",
        "status",
        "progress",
        "benchmark",
        "samples",
    }
)
_COMPONENT_REQUIRED = frozenset({"id", "label"})
_COMPONENT_ALLOWED = frozenset({"id", "label", "revision"})
_PROGRESS_KEYS = frozenset({"requested", "outputs"})
_BENCHMARK_KEYS = frozenset({"protocol", "evaluated_samples", "metrics"})
_METRIC_REQUIRED = frozenset({"key", "label", "value", "unit"})
_METRIC_ALLOWED = frozenset({"key", "label", "value", "unit", "maximum"})
_SAMPLE_REQUIRED = frozenset(
    {
        "sample_id",
        "question",
        "image_ref",
        "reference",
        "metadata",
        "status",
        "response",
        "evaluation",
        "findings",
    }
)
_SAMPLE_ALLOWED = _SAMPLE_REQUIRED | frozenset({"error"})
_EVALUATION_KEYS = frozenset({"protocol", "result"})
_FINDING_KEYS = frozenset({"detector_id", "claim", "verdict", "evidence"})

_VALID_SOURCES = frozenset({"synthetic_demo", "imported", "worker"})
_VALID_STATUSES = frozenset({"queued", "running", "completed", "failed"})
_VALID_UNITS = frozenset({"ratio", "score", "count"})
_VALID_VERDICTS = frozenset({"supported", "contradicted", "uncertain"})


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and len(value) >= 1


def read_json_utf8(path: Path) -> Any:
    """Parse a JSON file using utf-8-sig so Windows BOM files work seamlessly."""
    target = Path(path)
    try:
        return json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(f"Cannot parse JSON file {target}: {exc}") from exc


def _extract_wrapped_list(obj: dict[str, Any], path: Path) -> list[Any] | None:
    for key in _WRAPPER_KEYS:
        candidate = obj.get(key)
        if isinstance(candidate, list):
            return candidate
    return None


def iter_records_utf8(path: Path) -> Iterator[dict[str, Any]]:
    """Stream dict records from JSON array, wrapped JSON object, or JSONL (even with .json suffix)."""
    target = Path(path)
    try:
        handle = target.open("r", encoding="utf-8-sig")
    except OSError as exc:
        raise DatasetValidationError(f"Cannot open dataset file {target}: {exc}") from exc

    with handle:
        # Find the first non-empty line without reading the entire file into RAM
        first_line = ""
        first_line_no = 0
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if stripped:
                first_line = stripped
                first_line_no = line_no
                break

        if not first_line:
            raise DatasetValidationError(f"Dataset file is empty: {target}")

        first_char = first_line[0]
        if first_char == "[":
            handle.seek(0)
            try:
                payload = json.load(handle)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(f"Invalid JSON array in {target}: {exc}") from exc
            if not isinstance(payload, list):
                raise DatasetValidationError(f"Expected JSON array in {target}")
            for idx, item in enumerate(payload):
                if not isinstance(item, dict):
                    raise DatasetValidationError(f"Expected JSON object at index {idx} in {target}")
                yield item
            return

        if first_char != "{":
            raise DatasetValidationError(
                f"Unsupported JSON content at {target}:{first_line_no} (expected '[' or '{{')"
            )

        # Try parsing first_line as standalone JSON object (JSONL fast path)
        try:
            first_obj = json.loads(first_line)
        except json.JSONDecodeError:
            first_obj = None

        if isinstance(first_obj, dict):
            second_line = ""
            second_line_no = 0
            for offset_no, raw_line in enumerate(handle, start=first_line_no + 1):
                stripped = raw_line.strip()
                if stripped:
                    second_line = stripped
                    second_line_no = offset_no
                    break

            if not second_line:
                wrapped = _extract_wrapped_list(first_obj, target)
                if wrapped is not None:
                    for idx, item in enumerate(wrapped):
                        if not isinstance(item, dict):
                            raise DatasetValidationError(
                                f"Expected JSON object at index {idx} in {target}"
                            )
                        yield item
                else:
                    yield first_obj
                return

            # Multi-line JSONL stream: yield first, second, then stream remainder in O(1) RAM
            yield first_obj
            try:
                second_obj = json.loads(second_line)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(
                    f"Invalid JSONL at {target}:{second_line_no}: {exc}"
                ) from exc
            if not isinstance(second_obj, dict):
                raise DatasetValidationError(
                    f"Expected JSON object at {target}:{second_line_no}"
                )
            yield second_obj

            for line_no, raw_line in enumerate(handle, start=second_line_no + 1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise DatasetValidationError(
                        f"Invalid JSONL at {target}:{line_no}: {exc}"
                    ) from exc
                if not isinstance(obj, dict):
                    raise DatasetValidationError(f"Expected JSON object at {target}:{line_no}")
                yield obj
            return

        # Fallback: pretty-printed multi-line JSON object wrapper
        handle.seek(0)
        try:
            payload = json.load(handle)
        except json.JSONDecodeError as exc:
            raise DatasetValidationError(f"Invalid JSON object in {target}: {exc}") from exc
        if not isinstance(payload, dict):
            raise DatasetValidationError(f"Expected JSON object in {target}")
        wrapped = _extract_wrapped_list(payload, target)
        if wrapped is None:
            raise DatasetValidationError(
                f"JSON object in {target} does not contain any of {_WRAPPER_KEYS}"
            )
        for idx, item in enumerate(wrapped):
            if not isinstance(item, dict):
                raise DatasetValidationError(f"Expected JSON object at index {idx} in {target}")
            yield item


def read_records_utf8(path: Path) -> list[dict[str, Any]]:
    """Materialize all dict records from a JSON/JSONL dataset file."""
    return list(iter_records_utf8(path))


def _check_keys(
    obj: Any,
    *,
    required: frozenset[str],
    allowed: frozenset[str],
    context: str,
) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise DatasetValidationError(f"{context} must be a JSON object")
    keys = set(obj.keys())
    missing = sorted(required - keys)
    if missing:
        raise DatasetValidationError(f"{context} missing required field(s): {missing}")
    extra = sorted(keys - allowed)
    if extra:
        raise DatasetValidationError(f"Unexpected field(s) in {context}: {extra}")
    return obj


def _validate_component(comp: Any, context: str) -> None:
    obj = _check_keys(comp, required=_COMPONENT_REQUIRED, allowed=_COMPONENT_ALLOWED, context=context)
    if not _is_nonempty_str(obj["id"]):
        raise DatasetValidationError(f"{context}.id must be a non-empty string")
    if not _is_nonempty_str(obj["label"]):
        raise DatasetValidationError(f"{context}.label must be a non-empty string")
    if "revision" in obj and obj["revision"] is not None and not isinstance(obj["revision"], str):
        raise DatasetValidationError(f"{context}.revision must be a string or null")


def validate_run_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """Validate a run-bundle dict against contracts/run-bundle.schema.json and contracts.js rules."""
    root = _check_keys(bundle, required=_BUNDLE_KEYS, allowed=_BUNDLE_KEYS, context="bundle")
    if root["schema_version"] != "1.0":
        raise DatasetValidationError(f"Unsupported schema_version: {root['schema_version']!r}")
    if not _is_nonempty_str(root["run_id"]):
        raise DatasetValidationError("bundle.run_id must be a non-empty string")
    if root["source"] not in _VALID_SOURCES:
        raise DatasetValidationError(f"Invalid bundle.source: {root['source']!r}")
    if root["status"] not in _VALID_STATUSES:
        raise DatasetValidationError(f"Invalid bundle.status: {root['status']!r}")

    _validate_component(root["model"], "bundle.model")
    _validate_component(root["dataset"], "bundle.dataset")

    progress = _check_keys(
        root["progress"],
        required=_PROGRESS_KEYS,
        allowed=_PROGRESS_KEYS,
        context="bundle.progress",
    )
    if not _is_int(progress["requested"]) or progress["requested"] < 1:
        raise DatasetValidationError("bundle.progress.requested must be an integer >= 1")
    if not _is_int(progress["outputs"]) or progress["outputs"] < 0:
        raise DatasetValidationError("bundle.progress.outputs must be an integer >= 0")

    benchmark = root["benchmark"]
    if benchmark is not None:
        b_obj = _check_keys(
            benchmark,
            required=_BENCHMARK_KEYS,
            allowed=_BENCHMARK_KEYS,
            context="bundle.benchmark",
        )
        if not _is_nonempty_str(b_obj["protocol"]):
            raise DatasetValidationError("bundle.benchmark.protocol must be a non-empty string")
        if not _is_int(b_obj["evaluated_samples"]) or b_obj["evaluated_samples"] < 0:
            raise DatasetValidationError("bundle.benchmark.evaluated_samples must be >= 0")
        if not isinstance(b_obj["metrics"], list):
            raise DatasetValidationError("bundle.benchmark.metrics must be an array")
        for idx, metric in enumerate(b_obj["metrics"]):
            m_obj = _check_keys(
                metric,
                required=_METRIC_REQUIRED,
                allowed=_METRIC_ALLOWED,
                context=f"bundle.benchmark.metrics[{idx}]",
            )
            if not _is_nonempty_str(m_obj["key"]) or not _is_nonempty_str(m_obj["label"]):
                raise DatasetValidationError(f"metric[{idx}] key and label must be non-empty strings")
            if not _is_number(m_obj["value"]):
                raise DatasetValidationError(f"metric[{idx}].value must be a number")
            if m_obj["unit"] not in _VALID_UNITS:
                raise DatasetValidationError(f"Invalid metric[{idx}].unit: {m_obj['unit']!r}")
            if "maximum" in m_obj:
                if not _is_number(m_obj["maximum"]) or m_obj["maximum"] <= 0:
                    raise DatasetValidationError(f"metric[{idx}].maximum must be > 0")

    samples = root["samples"]
    if not isinstance(samples, list):
        raise DatasetValidationError("bundle.samples must be an array")

    seen_ids: set[str] = set()
    completed_count = 0
    for idx, sample in enumerate(samples):
        ctx = f"bundle.samples[{idx}]"
        s_obj = _check_keys(sample, required=_SAMPLE_REQUIRED, allowed=_SAMPLE_ALLOWED, context=ctx)
        sid = s_obj["sample_id"]
        if not _is_nonempty_str(sid):
            raise DatasetValidationError(f"{ctx}.sample_id must be a non-empty string")
        if sid in seen_ids:
            raise DatasetValidationError(f"Duplicate sample_id in bundle: {sid}")
        seen_ids.add(sid)

        if not _is_nonempty_str(s_obj["question"]):
            raise DatasetValidationError(f"{ctx}.question must be a non-empty string")
        if s_obj["image_ref"] is not None and not isinstance(s_obj["image_ref"], str):
            raise DatasetValidationError(f"{ctx}.image_ref must be a string or null")
        if s_obj["reference"] is not None and not isinstance(s_obj["reference"], str):
            raise DatasetValidationError(f"{ctx}.reference must be a string or null")
        if not isinstance(s_obj["metadata"], dict):
            raise DatasetValidationError(f"{ctx}.metadata must be an object")
        if s_obj["status"] not in _VALID_STATUSES:
            raise DatasetValidationError(f"Invalid {ctx}.status: {s_obj['status']!r}")
        if s_obj["response"] is not None and not isinstance(s_obj["response"], str):
            raise DatasetValidationError(f"{ctx}.response must be a string or null")
        if "error" in s_obj and not isinstance(s_obj["error"], str):
            raise DatasetValidationError(f"{ctx}.error must be a string when present (not null)")

        if (s_obj["status"] == "completed") != (s_obj["response"] is not None):
            raise DatasetValidationError(
                f"Response does not match sample status for {sid} "
                f"(status={s_obj['status']!r}, response_is_null={s_obj['response'] is None})"
            )
        if s_obj["status"] == "completed":
            completed_count += 1

        ev = s_obj["evaluation"]
        if ev is not None:
            e_obj = _check_keys(
                ev,
                required=_EVALUATION_KEYS,
                allowed=_EVALUATION_KEYS,
                context=f"{ctx}.evaluation",
            )
            if not _is_nonempty_str(e_obj["protocol"]):
                raise DatasetValidationError(f"{ctx}.evaluation.protocol must be non-empty")
            if not isinstance(e_obj["result"], dict):
                raise DatasetValidationError(f"{ctx}.evaluation.result must be an object")

        findings = s_obj["findings"]
        if not isinstance(findings, list):
            raise DatasetValidationError(f"{ctx}.findings must be an array")
        for f_idx, finding in enumerate(findings):
            f_ctx = f"{ctx}.findings[{f_idx}]"
            f_obj = _check_keys(
                finding,
                required=_FINDING_KEYS,
                allowed=_FINDING_KEYS,
                context=f_ctx,
            )
            for str_field in ("detector_id", "claim", "evidence"):
                if not _is_nonempty_str(f_obj[str_field]):
                    raise DatasetValidationError(f"{f_ctx}.{str_field} must be non-empty")
            if f_obj["verdict"] not in _VALID_VERDICTS:
                raise DatasetValidationError(f"Invalid {f_ctx}.verdict: {f_obj['verdict']!r}")

    if (
        progress["outputs"] != completed_count
        or len(samples) > progress["requested"]
        or (root["status"] == "completed" and completed_count != progress["requested"])
    ):
        raise DatasetValidationError(
            "progress does not match sample records "
            f"(requested={progress['requested']}, outputs={progress['outputs']}, "
            f"completed={completed_count}, samples={len(samples)}, status={root['status']!r})"
        )

    return bundle
