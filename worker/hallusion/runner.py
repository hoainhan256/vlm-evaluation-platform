from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Mapping, Sequence

from worker.datasets import get_dataset_adapter
from worker.model_adapters import ModelAdapterError, ModelInputError

from .model_runtime import (
    HallusionModelRuntime,
    _bbox_xyxy,
    build_mirrored_prompt,
    build_pa2_ocr_grounded_prompt,
)
from .ocr_check import RapidOcrBackend
from .perturb import SWAP_SEED, build_swap_map, make_gray_image
from .probs import average_yes_no_probs
from .schemas import (
    HallusionSchemaError,
    atomic_write_json,
    get_model_spec,
    guard_distinct_paths,
    read_jsonl,
    validate_contract_a_record,
    validate_contract_b_record,
    validate_contract_d_record,
    validate_pa2_record,
    write_jsonl,
)
from .splits import load_splits_json
from .vcd import VCD_DEFAULT_ALPHA, VCD_DEFAULT_BETA, VCD_DEFAULT_NOISE_STEP, VCD_SCHEDULE_NAME

_MODE_VALIDATORS = {
    "baseline": validate_contract_a_record,
    "perturb": validate_contract_b_record,
    "vcd": validate_contract_d_record,
    "vcd_fast": validate_contract_d_record,
    "sym_pilot": validate_contract_d_record,
    "pa2_ocr_grounded": validate_pa2_record,
}
_DEFAULT_EXPECTED_TOTAL = {"baseline": 1129, "vcd": 1129, "perturb": 951}
_PA2_SUBCATEGORIES = frozenset({"ocr", "table"})
_RUN_MODES = ("baseline", "perturb", "vcd", "vcd_fast", "sym_pilot", "pa2")
_FSYNC_BATCH_ROWS = 25


def _visual_input(sample: Any) -> int:
    metadata = getattr(sample, "metadata", {}) or {}
    value = metadata.get("visual_input", 0)
    return int(value) if not isinstance(value, bool) else 0


def _subcategory(sample: Any) -> str:
    metadata = getattr(sample, "metadata", {}) or {}
    return str(metadata.get("subcategory", "") or "").strip().lower()


def _record_mode(mode: str) -> str:
    if mode == "pa2":
        return "pa2_ocr_grounded"
    if mode == "pa2_ocr_grounded":
        return "pa2_ocr_grounded"
    if mode in {"vcd_fast", "sym_pilot"}:
        # Fast/pilot mitigations stay Contract D compatible on disk.
        return "vcd"
    return mode


def _is_pa2_eligible(sample: Any) -> bool:
    return _visual_input(sample) in {1, 2} and _subcategory(sample) in _PA2_SUBCATEGORIES


def _load_sample_ids_file(path: Path) -> set[str]:
    """Load sample IDs from a JSON string array or newline-delimited text file."""
    source = Path(path)
    try:
        raw = source.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ValueError(f"Cannot read sample IDs file {source}: {exc}") from exc
    stripped = raw.strip()
    if not stripped:
        return set()
    if stripped.startswith("["):
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON sample IDs file {source}: {exc}") from exc
        if not isinstance(payload, list):
            raise ValueError(f"Sample IDs JSON file must contain an array: {source}")
        ids: set[str] = set()
        for item in payload:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(f"Sample IDs JSON array must contain non-empty strings: {source}")
            ids.add(item.strip())
        return ids
    ids = {line.strip() for line in raw.splitlines() if line.strip()}
    return ids


def _extract_pa2_ocr_lines(
    image_path: Path,
    backend: Any,
    cache_dir: Path,
) -> tuple[list[dict[str, Any]], tuple[int, int]]:
    """Extract/cache full-image unscaled OCR lines keyed by image sha256."""
    image_path = Path(image_path)
    digest = _sha256_file(image_path)
    cache_root = Path(cache_dir)
    cache_path = cache_root / f"{digest}.json"
    if cache_path.is_file():
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid PA-2 OCR cache file {cache_path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"Invalid PA-2 OCR cache payload: {cache_path}")
        width = int(payload["width"])
        height = int(payload["height"])
        raw_lines = payload.get("lines")
        if not isinstance(raw_lines, list):
            raise ValueError(f"Invalid PA-2 OCR cache lines: {cache_path}")
        return [dict(line) for line in raw_lines], (width, height)
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required for PA-2 OCR cache dimensions") from exc
    with Image.open(image_path) as image:
        width, height = int(image.width), int(image.height)
    extracted = backend.extract(image_path)
    lines: list[dict[str, Any]] = []
    for item in extracted or ():
        if isinstance(item, Mapping):
            text = item.get("text", "")
            conf = item.get("conf", item.get("confidence"))
            bbox = item.get("bbox", item.get("box"))
        else:
            text = getattr(item, "text", "")
            conf = getattr(item, "confidence", getattr(item, "conf", None))
            bbox = getattr(item, "bbox", getattr(item, "box", None))
        text_str = str(text if text is not None else "").strip()
        if not text_str:
            continue
        conf_value = float(conf)
        if not math.isfinite(conf_value):
            raise ValueError(f"OCR backend returned non-finite confidence: {conf!r}")
        x1, y1, x2, y2 = _bbox_xyxy(bbox)
        lines.append(
            {
                "text": text_str,
                "conf": round(conf_value, 4),
                "bbox": [x1, y1, x2, y2],
            }
        )
    payload = {"width": width, "height": height, "lines": lines}
    atomic_write_json(cache_path, payload)
    return [dict(line) for line in lines], (width, height)


@lru_cache(maxsize=4096)
def _sha256_file_cached(resolved_path: str, mtime_ns: int, ctime_ns: int, size: int) -> str:
    del mtime_ns, ctime_ns, size  # part of the cache key only
    return hashlib.sha256(Path(resolved_path).read_bytes()).hexdigest()


def _sha256_file(path: Path) -> str:
    target = Path(path)
    stat_result = target.stat()
    return _sha256_file_cached(
        str(target.resolve()),
        int(stat_result.st_mtime_ns),
        int(stat_result.st_ctime_ns),
        int(stat_result.st_size),
    )


_sha256_file.cache_info = _sha256_file_cached.cache_info  # type: ignore[attr-defined]
_sha256_file.cache_clear = _sha256_file_cached.cache_clear  # type: ignore[attr-defined]


def _error_text(exc: BaseException) -> str:
    message = " ".join(str(exc).split()) or type(exc).__name__
    return f"{type(exc).__name__}: {message}"[:1000]


def _elapsed_since(started: float) -> float:
    return round(max((perf_counter() - started) * 1000.0, 0.0), 3)


def _new_base_record(
    sample: Any,
    runtime: Any,
    run_id: str,
    dataset_revision: str,
    prompt_text: str,
    mode: str,
) -> dict[str, Any]:
    metadata = sample.metadata
    visual_input = _visual_input(sample)
    record: dict[str, Any] = {
        "run_id": run_id,
        "model_id": runtime.spec["repo_id"],
        "model_revision": runtime.spec["revision"],
        "dataset_revision": dataset_revision,
        "sample_id": sample.sample_id,
        "pair_key": metadata["pair_key"],
        "figure_key": metadata.get("figure_key"),
        "set_id": metadata["set_id"],
        "category": metadata["category"],
        "subcategory": metadata.get("subcategory", ""),
        "visual_input": visual_input,
        "difficulty": metadata.get("difficulty"),
        "question": sample.question,
        "image_ref": sample.image_ref,
        "image_sha256": None,
        "data_quality_flag": metadata.get("data_quality_flag"),
        "status": "completed",
        "error": None,
        "prompt": prompt_text,
        "raw_response": None,
        "yes_no_probs": None,
        "runtime": dict(runtime.runtime_info()),
        "elapsed_ms": 0.0,
        "mode": mode,
    }
    for key in ("group_id", "figure_id", "question_id"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            record[key] = value.strip()
    return record


def _mark_failed(record: dict[str, Any], error: str, elapsed_ms: float) -> dict[str, Any]:
    record["status"] = "failed"
    record["error"] = error or "ModelAdapterError: unknown failure"
    record["raw_response"] = None
    record["yes_no_probs"] = None
    record["elapsed_ms"] = float(elapsed_ms)
    return record


def _complete_record(record: dict[str, Any], result: Mapping[str, Any], started: float) -> dict[str, Any]:
    raw = result.get("raw_response")
    if not isinstance(raw, str) or not raw.strip():
        raise ModelAdapterError("runtime returned an empty raw_response")
    probs = result.get("yes_no_probs")
    if not isinstance(probs, Mapping):
        raise ModelAdapterError("runtime returned no yes_no_probs")
    elapsed = result.get("elapsed_ms")
    if isinstance(elapsed, bool) or not isinstance(elapsed, (int, float)):
        elapsed = _elapsed_since(started)
    record["status"] = "completed"
    record["error"] = None
    record["raw_response"] = raw
    record["yes_no_probs"] = dict(probs)
    record["elapsed_ms"] = round(float(elapsed), 3)
    return record


def _condense_probs(probs: Mapping[str, Any]) -> dict[str, float]:
    try:
        return {
            "p_yes": float(probs["p_yes"]),
            "p_no": float(probs["p_no"]),
            "margin": float(probs["margin"]),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelAdapterError("runtime returned malformed perturbation probabilities") from exc


def _image_problem(sample: Any) -> str | None:
    if _visual_input(sample) == 0:
        return None
    image_path = getattr(sample, "image_path", None)
    if image_path is None:
        return f"ModelInputError: missing image path for sample {sample.sample_id}"
    if not Path(image_path).is_file():
        return f"ModelInputError: missing image file for sample {sample.sample_id}"
    return None


def _baseline_record(
    sample: Any,
    runtime: Any,
    run_id: str,
    dataset_revision: str,
) -> dict[str, Any]:
    prompt_text = runtime.build_prompt(sample.question)
    record = _new_base_record(sample, runtime, run_id, dataset_revision, prompt_text, "baseline")
    started = perf_counter()
    problem = _image_problem(sample)
    if problem is not None:
        record["image_sha256"] = None
        return _mark_failed(record, problem, _elapsed_since(started))
    visual_input = _visual_input(sample)
    image_path = None if visual_input == 0 else Path(sample.image_path)
    if image_path is not None:
        try:
            record["image_sha256"] = _sha256_file(image_path)
        except OSError as exc:
            return _mark_failed(record, _error_text(exc), _elapsed_since(started))
    try:
        result = runtime.generate_yesno(prompt_text, image_path)
        return _complete_record(record, result, started)
    except Exception as exc:
        return _mark_failed(record, _error_text(exc), _elapsed_since(started))


def _perturb_record(
    sample: Any,
    runtime: Any,
    swap_map: Mapping[str, Mapping[str, Any]],
    source_by_id: Mapping[str, Any],
    run_id: str,
) -> dict[str, Any]:
    prompt_text = runtime.build_prompt(sample.question)
    started = perf_counter()
    entry = swap_map.get(sample.sample_id)
    if entry is None:
        return {
            "run_id": run_id,
            "sample_id": sample.sample_id,
            "status": "failed",
            "error": f"ValueError: no swap mapping for sample {sample.sample_id}",
            "gray": None,
            "swap": None,
        }
    source = source_by_id.get(entry["swap_source_sample_id"])
    gray_probs: dict[str, float] | None = None
    try:
        problem = _image_problem(sample)
        if problem is not None:
            raise ModelInputError(problem)
        if source is None:
            raise ValueError("swap source sample is missing")
        problem = _image_problem(source)
        if problem is not None:
            raise ModelInputError(problem)
        gray_image = make_gray_image(sample.image_path)
        gray_probs = _condense_probs(runtime.score_yesno(prompt_text, image=gray_image))
        swap_probs = _condense_probs(runtime.score_yesno(prompt_text, image_path=Path(source.image_path)))
        swap_payload = dict(entry)
        swap_payload.update(swap_probs)
        return {
            "run_id": run_id,
            "sample_id": sample.sample_id,
            "status": "completed",
            "error": None,
            "gray": gray_probs,
            "swap": swap_payload,
        }
    except Exception as exc:
        return {
            "run_id": run_id,
            "sample_id": sample.sample_id,
            "status": "failed",
            "error": _error_text(exc),
            "gray": gray_probs,
            "swap": None,
        }


def _vcd_config(alpha: float, beta: float, noise_step: int, seed: int, applied: bool) -> dict[str, Any]:
    return {
        "alpha": float(alpha),
        "beta": float(beta),
        "noise_step": int(noise_step),
        "schedule": VCD_SCHEDULE_NAME,
        "seed": int(seed),
        "applied": bool(applied),
    }


def _vcd_record(
    sample: Any,
    runtime: Any,
    run_id: str,
    dataset_revision: str,
    baseline_by_id: Mapping[str, Mapping[str, Any]],
    *,
    alpha: float,
    beta: float,
    noise_step: int,
    seed: int,
) -> dict[str, Any]:
    prompt_text = runtime.build_prompt(sample.question)
    if _visual_input(sample) == 0:
        base = dict(baseline_by_id[sample.sample_id])
        base["run_id"] = run_id
        base["mode"] = "vcd"
        base["vcd_config"] = _vcd_config(alpha, beta, noise_step, seed, applied=False)
        return base
    record = _new_base_record(sample, runtime, run_id, dataset_revision, prompt_text, "vcd")
    record["vcd_config"] = _vcd_config(alpha, beta, noise_step, seed, applied=True)
    started = perf_counter()
    problem = _image_problem(sample)
    if problem is not None:
        return _mark_failed(record, problem, _elapsed_since(started))
    image_path = Path(sample.image_path)
    try:
        record["image_sha256"] = _sha256_file(image_path)
    except OSError as exc:
        return _mark_failed(record, _error_text(exc), _elapsed_since(started))
    try:
        result = runtime.vcd_generate(
            prompt_text,
            image_path,
            alpha=float(alpha),
            beta=float(beta),
            noise_step=int(noise_step),
            seed=int(seed),
            sample_id=sample.sample_id,
        )
        return _complete_record(record, result, started)
    except Exception as exc:
        return _mark_failed(record, _error_text(exc), _elapsed_since(started))


def _call_runtime_vcd_fast(
    runtime: Any,
    prompt_text: str,
    image_path: Path,
    *,
    alpha: float,
    beta: float,
    noise_step: int,
    seed: int,
    sample_id: str,
) -> Mapping[str, Any]:
    kwargs = {
        "alpha": float(alpha),
        "beta": float(beta),
        "noise_step": int(noise_step),
        "seed": int(seed),
        "sample_id": sample_id,
    }
    for name in ("vcd_fast_generate", "vcd_generate_fast"):
        method = getattr(runtime, name, None)
        if callable(method):
            return method(prompt_text, image_path, **kwargs)
    return runtime.vcd_generate(prompt_text, image_path, **kwargs)


def _call_runtime_sym_pilot(runtime: Any, prompt_text: str, image_path: Path) -> Mapping[str, Any]:
    for name in ("sym_pilot_yesno", "sym_pilot_generate", "sym_pilot_score", "symmetrize_yesno"):
        method = getattr(runtime, name, None)
        if callable(method):
            result = method(prompt_text, image_path)
            if isinstance(result, Mapping):
                return result
    # Fallback for runtimes that only implement score_yesno: average the
    # standard and answer-order mirrored prompts exactly like the native path.
    first = runtime.score_yesno(prompt_text, image_path)
    mirrored_prompt = build_mirrored_prompt(prompt_text)
    second = runtime.score_yesno(mirrored_prompt, image_path)
    combined = average_yes_no_probs((first, second))
    return {
        "raw_response": "Yes" if combined["p_yes"] >= 0.5 else "No",
        "yes_no_probs": combined,
        "prompt": mirrored_prompt,
        "finish_reason": "stop",
        "generated_tokens": 1,
    }


def _v0_vcd_copy(
    sample: Any,
    baseline_by_id: Mapping[str, Mapping[str, Any]],
    run_id: str,
    *,
    alpha: float,
    beta: float,
    noise_step: int,
    seed: int,
    engine: str,
) -> dict[str, Any]:
    base = dict(baseline_by_id[sample.sample_id])
    base["run_id"] = run_id
    base["mode"] = "vcd"
    base["vcd_config"] = _vcd_config(alpha, beta, noise_step, seed, applied=False)
    base["engine"] = engine
    return base


def _vcd_fast_record(
    sample: Any,
    runtime: Any,
    run_id: str,
    dataset_revision: str,
    baseline_by_id: Mapping[str, Mapping[str, Any]],
    *,
    alpha: float,
    beta: float,
    noise_step: int,
    seed: int,
) -> dict[str, Any]:
    prompt_text = runtime.build_prompt(sample.question)
    if _visual_input(sample) == 0:
        return _v0_vcd_copy(
            sample,
            baseline_by_id,
            run_id,
            alpha=alpha,
            beta=beta,
            noise_step=noise_step,
            seed=seed,
            engine="vcd_fast",
        )
    record = _new_base_record(sample, runtime, run_id, dataset_revision, prompt_text, "vcd")
    record["vcd_config"] = _vcd_config(alpha, beta, noise_step, seed, applied=True)
    record["engine"] = "vcd_fast"
    started = perf_counter()
    problem = _image_problem(sample)
    if problem is not None:
        return _mark_failed(record, problem, _elapsed_since(started))
    image_path = Path(sample.image_path)
    try:
        record["image_sha256"] = _sha256_file(image_path)
    except OSError as exc:
        return _mark_failed(record, _error_text(exc), _elapsed_since(started))
    try:
        result = _call_runtime_vcd_fast(
            runtime,
            prompt_text,
            image_path,
            alpha=alpha,
            beta=beta,
            noise_step=noise_step,
            seed=seed,
            sample_id=sample.sample_id,
        )
        return _complete_record(record, result, started)
    except Exception as exc:
        return _mark_failed(record, _error_text(exc), _elapsed_since(started))


def _sym_pilot_record(
    sample: Any,
    runtime: Any,
    run_id: str,
    dataset_revision: str,
    baseline_by_id: Mapping[str, Mapping[str, Any]],
    *,
    alpha: float,
    beta: float,
    noise_step: int,
    seed: int,
) -> dict[str, Any]:
    prompt_text = runtime.build_prompt(sample.question)
    sym_config = {
        "prompt_variants": ["standard", "mirrored"],
        "aggregation": "mean",
    }
    if _visual_input(sample) == 0:
        record = _v0_vcd_copy(
            sample,
            baseline_by_id,
            run_id,
            alpha=alpha,
            beta=beta,
            noise_step=noise_step,
            seed=seed,
            engine="sym_pilot",
        )
        record["sym_pilot_config"] = dict(sym_config)
        return record
    record = _new_base_record(sample, runtime, run_id, dataset_revision, prompt_text, "vcd")
    record["vcd_config"] = _vcd_config(alpha, beta, noise_step, seed, applied=True)
    record["engine"] = "sym_pilot"
    record["sym_pilot_config"] = dict(sym_config)
    started = perf_counter()
    problem = _image_problem(sample)
    if problem is not None:
        return _mark_failed(record, problem, _elapsed_since(started))
    image_path = Path(sample.image_path)
    try:
        record["image_sha256"] = _sha256_file(image_path)
    except OSError as exc:
        return _mark_failed(record, _error_text(exc), _elapsed_since(started))
    try:
        result = _call_runtime_sym_pilot(runtime, prompt_text, image_path)
        return _complete_record(record, result, started)
    except Exception as exc:
        return _mark_failed(record, _error_text(exc), _elapsed_since(started))


def _pa2_record(
    sample: Any,
    runtime: Any,
    run_id: str,
    dataset_revision: str,
    *,
    ocr_backend: Any,
    ocr_cache_dir: Path,
) -> dict[str, Any]:
    prompt_text = runtime.build_prompt(sample.question)
    record = _new_base_record(sample, runtime, run_id, dataset_revision, prompt_text, "pa2_ocr_grounded")
    record["ocr_lines_count"] = 0
    record["ocr_tags"] = []
    started = perf_counter()
    problem = _image_problem(sample)
    if problem is not None:
        return _mark_failed(record, problem, _elapsed_since(started))
    image_path = Path(sample.image_path)
    try:
        record["image_sha256"] = _sha256_file(image_path)
        ocr_lines, image_size = _extract_pa2_ocr_lines(image_path, ocr_backend, ocr_cache_dir)
        prompt_text, ocr_tags, ocr_count = build_pa2_ocr_grounded_prompt(
            sample.question, ocr_lines, image_size
        )
        record["prompt"] = prompt_text
        record["ocr_tags"] = list(ocr_tags)
        record["ocr_lines_count"] = int(ocr_count)
        result = runtime.generate_yesno(prompt_text, image_path)
        return _complete_record(record, result, started)
    except Exception as exc:
        return _mark_failed(record, _error_text(exc), _elapsed_since(started))


def _load_existing_records(path: Path, validator: Any) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8-sig", newline="\n") as handle:
        lines = list(handle)
    for index, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            record = validator(json.loads(stripped))
        except Exception as exc:
            if index == len(lines) - 1:
                break
            raise HallusionSchemaError(f"Invalid JSONL record at {path}:{index + 1}: {exc}") from exc
        records[record["sample_id"]] = record
    return records


def _validate_baseline_matches(
    baseline_records: Sequence[Mapping[str, Any]],
    runtime: Any,
    dataset_revision: str,
) -> None:
    for record in baseline_records:
        sample_id = record["sample_id"]
        if record["model_id"] != runtime.spec["repo_id"] or record["model_revision"] != runtime.spec["revision"]:
            raise ValueError(
                f"Baseline record {sample_id} model_id/model_revision does not match runtime"
            )
        if record["dataset_revision"] != dataset_revision:
            raise ValueError(
                f"Baseline record {sample_id} dataset_revision does not match dataset"
            )


def _validate_resume_records(
    mode: str,
    records: Sequence[Mapping[str, Any]],
    runtime: Any,
    run_id: str,
    dataset_revision: str,
    *,
    alpha: float,
    beta: float,
    noise_step: int,
    seed: int,
) -> None:
    expected_mode = _record_mode(mode)
    for record in records:
        sample_id = record["sample_id"]
        if record["run_id"] != run_id:
            raise ValueError(f"Resume record {sample_id} run_id does not match {run_id}")
        if mode == "perturb":
            continue
        if record["model_id"] != runtime.spec["repo_id"] or record["model_revision"] != runtime.spec["revision"]:
            raise ValueError(f"Resume record {sample_id} model_id/model_revision does not match runtime")
        if record["dataset_revision"] != dataset_revision:
            raise ValueError(f"Resume record {sample_id} dataset_revision does not match dataset")
        if record["mode"] != expected_mode:
            raise ValueError(f"Resume record {sample_id} mode does not match {mode}")
        if mode in {"vcd", "vcd_fast", "sym_pilot"}:
            config = record["vcd_config"]
            actual = (
                config["alpha"],
                config["beta"],
                config["noise_step"],
                config["schedule"],
                config["seed"],
            )
            expected = (float(alpha), float(beta), int(noise_step), VCD_SCHEDULE_NAME, int(seed))
            if actual != expected:
                raise ValueError(f"Resume record {sample_id} vcd_config does not match requested hyperparameters")
        if mode in {"vcd_fast", "sym_pilot"} and record.get("engine") != mode:
            raise ValueError(f"Resume record {sample_id} engine does not match {mode}")
        if mode == "sym_pilot" and record.get("sym_pilot_config") != {
            "prompt_variants": ["standard", "mirrored"],
            "aggregation": "mean",
        }:
            raise ValueError(f"Resume record {sample_id} sym_pilot_config does not match requested pilot")


def run_inference(
    runtime: Any,
    *,
    dataset_path: Path | str,
    output_path: Path | str,
    image_dir: Path | str | None = None,
    mode: str = "baseline",
    run_id: str | None = None,
    offset: int = 0,
    limit: int | None = None,
    resume: bool = False,
    baseline_path: Path | str | None = None,
    alpha: float = VCD_DEFAULT_ALPHA,
    beta: float = VCD_DEFAULT_BETA,
    noise_step: int = VCD_DEFAULT_NOISE_STEP,
    seed: int = 42,
    split: str | None = None,
    splits_path: Path | str | None = None,
    sample_ids_file: Path | str | None = None,
    ocr_cache_dir: Path | str | None = None,
    ocr_backend: Any = None,
) -> dict[str, Any]:
    if mode == "pa2_ocr_grounded":
        mode = "pa2"
    if mode not in _RUN_MODES:
        raise ValueError(f"Unsupported mode: {mode!r}")
    record_mode = _record_mode(mode)
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be a non-negative integer")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 0):
        raise ValueError("limit must be a non-negative integer or None")
    if split not in {None, "dev", "test"}:
        raise ValueError(f"Unsupported split: {split!r}")
    if split is None and splits_path is not None:
        raise ValueError("splits_path requires split='dev' or split='test'")
    if split is not None and splits_path is None:
        raise ValueError(f"split={split!r} requires splits_path with a splits JSON file")
    dataset_path = Path(dataset_path)
    output_path = Path(output_path)
    baseline_input = Path(baseline_path) if baseline_path is not None else None
    sample_ids_input = Path(sample_ids_file) if sample_ids_file is not None else None
    image_root = Path(image_dir) if image_dir is not None else None
    guard_distinct_paths([dataset_path, baseline_input, sample_ids_input], [output_path])
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"Output path is a directory: {output_path}")
    adapter = get_dataset_adapter("hallusionbench")
    if run_id is None:
        run_id = f"hb-{runtime.spec['slug']}"
    if split is not None:
        loaded = adapter.load_dataset(dataset_path, image_dir=image_root)
        dataset_revision = loaded.info.revision
        assignment = load_splits_json(Path(splits_path))
        unknown_split_ids = [
            sample.sample_id for sample in loaded.samples if assignment.split_for_sample(sample.sample_id) is None
        ]
        if unknown_split_ids:
            raise ValueError(
                "Splits JSON does not cover dataset sample(s): " + ", ".join(unknown_split_ids[:5])
            )
        split_samples = [
            sample for sample in loaded.samples if assignment.split_for_sample(sample.sample_id) == split
        ]
    else:
        loaded = adapter.load_dataset(dataset_path, image_dir=image_root)
        dataset_revision = loaded.info.revision
        split_samples = loaded.samples
    if mode == "perturb":
        visual_samples = [sample for sample in split_samples if _visual_input(sample) in {1, 2}]
        source_by_id = {sample.sample_id: sample for sample in visual_samples}
        swap_map = build_swap_map(visual_samples, seed=SWAP_SEED)
        target_samples = visual_samples
    else:
        source_by_id = {}
        swap_map = {}
        target_samples = list(split_samples)
    if mode == "pa2":
        target_samples = [sample for sample in target_samples if _is_pa2_eligible(sample)]
    if sample_ids_input is not None:
        wanted_ids = _load_sample_ids_file(sample_ids_input)
        target_samples = [sample for sample in target_samples if sample.sample_id in wanted_ids]
    end = None if limit is None else offset + limit
    samples = target_samples[offset:end]
    baseline_by_id: dict[str, dict[str, Any]] = {}
    if mode in {"vcd", "vcd_fast", "sym_pilot"}:
        if baseline_input is None:
            raise ValueError(f"{mode} mode requires baseline_path with Contract A records")
        baseline_records = read_jsonl(baseline_input, validator=validate_contract_a_record)
        _validate_baseline_matches(baseline_records, runtime, dataset_revision)
        baseline_by_id = {record["sample_id"]: record for record in baseline_records}
        missing_baseline = [
            sample.sample_id
            for sample in samples
            if _visual_input(sample) == 0 and sample.sample_id not in baseline_by_id
        ]
        if missing_baseline:
            raise ValueError(
                f"Baseline records are missing text-only sample(s): {missing_baseline[:5]}"
            )
    pa2_cache_dir: Path | None = None
    if mode == "pa2":
        pa2_cache_dir = (
            Path(ocr_cache_dir)
            if ocr_cache_dir is not None
            else output_path.parent / "pa2_ocr_cache"
        )
        if ocr_backend is None:
            ocr_backend = RapidOcrBackend()
    validator = _MODE_VALIDATORS[record_mode]
    completed_ids: set[str] = set()
    if resume and output_path.exists():
        existing = _load_existing_records(output_path, validator)
        if split is not None:
            selected_ids = {sample.sample_id for sample in samples}
            out_of_split = sorted(sample_id for sample_id in existing if sample_id not in selected_ids)
            if out_of_split:
                raise ValueError(
                    f"Resume output contains sample_id(s) outside split {split!r}: "
                    + ", ".join(out_of_split[:5])
                )
        _validate_resume_records(
            mode,
            list(existing.values()),
            runtime,
            run_id,
            dataset_revision,
            alpha=alpha,
            beta=beta,
            noise_step=noise_step,
            seed=seed,
        )
        retained = [record for record in existing.values() if record["status"] == "completed"]
        completed_ids = {record["sample_id"] for record in retained}
        write_jsonl(output_path, retained, validator=validator)
    else:
        write_jsonl(output_path, [], validator=validator)
    summary = {
        "run_id": run_id,
        "mode": mode,
        "total": len(samples),
        "expected_total": len(samples),
        "completed": 0,
        "failed": 0,
        "skipped": 0,
        "output": str(output_path),
        "split": split,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written_since_sync = 0
    with output_path.open("a", encoding="utf-8", newline="\n") as handle:
        for sample in samples:
            if sample.sample_id in completed_ids:
                summary["skipped"] += 1
                continue
            if mode == "baseline":
                candidate = _baseline_record(sample, runtime, run_id, dataset_revision)
            elif mode == "perturb":
                candidate = _perturb_record(sample, runtime, swap_map, source_by_id, run_id)
            elif mode == "vcd":
                candidate = _vcd_record(
                    sample,
                    runtime,
                    run_id,
                    dataset_revision,
                    baseline_by_id,
                    alpha=alpha,
                    beta=beta,
                    noise_step=noise_step,
                    seed=seed,
                )
            elif mode == "vcd_fast":
                candidate = _vcd_fast_record(
                    sample,
                    runtime,
                    run_id,
                    dataset_revision,
                    baseline_by_id,
                    alpha=alpha,
                    beta=beta,
                    noise_step=noise_step,
                    seed=seed,
                )
            elif mode == "sym_pilot":
                candidate = _sym_pilot_record(
                    sample,
                    runtime,
                    run_id,
                    dataset_revision,
                    baseline_by_id,
                    alpha=alpha,
                    beta=beta,
                    noise_step=noise_step,
                    seed=seed,
                )
            else:
                candidate = _pa2_record(
                    sample,
                    runtime,
                    run_id,
                    dataset_revision,
                    ocr_backend=ocr_backend,
                    ocr_cache_dir=pa2_cache_dir,
                )
            record = validator(candidate)
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            written_since_sync += 1
            if written_since_sync >= _FSYNC_BATCH_ROWS:
                handle.flush()
                os.fsync(handle.fileno())
                written_since_sync = 0
            if record["status"] == "completed":
                summary["completed"] += 1
            else:
                summary["failed"] += 1
        if written_since_sync:
            handle.flush()
            os.fsync(handle.fileno())
    return summary


def _detect_mode(raw: Mapping[str, Any]) -> str:
    if raw.get("mode") == "pa2_ocr_grounded" or raw.get("method") == "pa2_ocr_grounded_prompt":
        return "pa2_ocr_grounded"
    if "vcd_config" in raw:
        return "vcd"
    if "gray" in raw and "swap" in raw and "question" not in raw:
        return "perturb"
    return "baseline"


def _validate_merge_consistency(mode: str, records: Sequence[Mapping[str, Any]]) -> None:
    run_id = records[0]["run_id"]
    if mode == "perturb":
        for record in records:
            if record["run_id"] != run_id:
                raise ValueError(f"Inconsistent run_id between merged inputs: {record['sample_id']}")
        return
    model_id = records[0]["model_id"]
    revision = records[0]["model_revision"]
    dataset_revision = records[0]["dataset_revision"]
    expected_mode = records[0]["mode"]
    expected_engine = records[0].get("engine") if mode == "vcd" else None
    expected_sym_config = records[0].get("sym_pilot_config") if mode == "vcd" else None
    vcd_cfg = records[0]["vcd_config"] if mode == "vcd" else None
    expected_vcd = (
        (vcd_cfg["alpha"], vcd_cfg["beta"], vcd_cfg["noise_step"], vcd_cfg["schedule"], vcd_cfg["seed"])
        if vcd_cfg is not None
        else None
    )
    for record in records:
        if record["run_id"] != run_id:
            raise ValueError(f"Inconsistent run_id between merged inputs: {record['sample_id']}")
        if record["model_id"] != model_id or record["model_revision"] != revision:
            raise ValueError(
                f"model_id/model_revision mismatch in merged inputs at {record['sample_id']}"
            )
        if record["dataset_revision"] != dataset_revision:
            raise ValueError(f"dataset_revision mismatch in merged inputs at {record['sample_id']}")
        if record["mode"] != expected_mode:
            raise ValueError(f"mode mismatch in merged inputs at {record['sample_id']}")
        if mode == "vcd":
            cfg = record["vcd_config"]
            actual = (cfg["alpha"], cfg["beta"], cfg["noise_step"], cfg["schedule"], cfg["seed"])
            if actual != expected_vcd:
                raise ValueError(
                    f"Inconsistent vcd_config hyperparameters in merged inputs at {record['sample_id']}"
                )
            if record.get("engine") != expected_engine:
                raise ValueError(f"engine mismatch in merged inputs at {record['sample_id']}")
            if record.get("sym_pilot_config") != expected_sym_config:
                raise ValueError(f"sym_pilot_config mismatch in merged inputs at {record['sample_id']}")


def merge_jsonl(
    inputs: Sequence[Path | str],
    output_path: Path | str,
    *,
    expected_total: int | None = None,
    dataset_path: Path | str | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    input_paths = [Path(item) for item in inputs]
    if not input_paths:
        raise ValueError("merge requires at least one input file")
    output = Path(output_path)
    guard_distinct_paths(input_paths, [output])
    records_by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    modes: set[str] = set()
    for path in input_paths:
        for raw in read_jsonl(path):
            mode = _detect_mode(raw)
            validator = _MODE_VALIDATORS[mode]
            record = validator(raw)
            modes.add(mode)
            if len(modes) > 1:
                raise ValueError("Cannot merge records from different modes/contracts")
            sample_id = record["sample_id"]
            if sample_id in records_by_id:
                raise ValueError(f"Duplicate sample_id across merge inputs: {sample_id}")
            records_by_id[sample_id] = record
            order.append(sample_id)
    if not order:
        raise ValueError("No records found in merge inputs")
    mode = modes.pop()
    records = [records_by_id[sample_id] for sample_id in order]
    _validate_merge_consistency(mode, records)
    if expected_total is None:
        expected_total = _DEFAULT_EXPECTED_TOTAL.get(mode, len(records))
    missing_sample_ids: list[str] = []
    if dataset_path is not None:
        loaded = get_dataset_adapter("hallusionbench").load_dataset(Path(dataset_path))
        if mode == "perturb":
            expected_ids = [sample.sample_id for sample in loaded.samples if _visual_input(sample) in {1, 2}]
        else:
            expected_ids = [sample.sample_id for sample in loaded.samples]
        missing_sample_ids = [sample_id for sample_id in expected_ids if sample_id not in records_by_id]
        expected_total = len(expected_ids)
    total = len(records)
    missing_count = len(missing_sample_ids) if dataset_path is not None else max(expected_total - total, 0)
    write_jsonl(output, records, validator=_MODE_VALIDATORS[mode])
    summary = {
        "mode": mode,
        "total": total,
        "expected_total": expected_total,
        "missing_count": missing_count,
        "missing_sample_ids": missing_sample_ids[:20],
        "output": str(output),
        "inputs": [str(path) for path in input_paths],
        "run_id": records[0]["run_id"],
    }
    if missing_count:
        print(
            f"Warning: merged {mode} output has {total}/{expected_total} records; missing {missing_count} samples",
            file=sys.stderr,
        )
        if strict:
            raise ValueError(f"Merged output is incomplete: missing {missing_count} of {expected_total} samples")
    return summary


_V0_COPY_FIELDS = (
    "prompt",
    "raw_response",
    "yes_no_probs",
    "question",
    "pair_key",
    "set_id",
    "category",
    "subcategory",
    "visual_input",
    "difficulty",
    "figure_key",
    "image_ref",
    "image_sha256",
    "data_quality_flag",
)


def _read_unique_mode_records(
    path: Path,
    mode: str,
    expected_total: int | None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    records = read_jsonl(path, validator=_MODE_VALIDATORS[mode])
    by_id: dict[str, dict[str, Any]] = {}
    for record in records:
        sample_id = record["sample_id"]
        if sample_id in by_id:
            raise ValueError(f"Duplicate sample_id in {mode} records: {sample_id}")
        by_id[sample_id] = record
    if expected_total is not None and len(records) != expected_total:
        raise ValueError(
            f"{mode} record count {len(records)} does not match expected {expected_total}: {path}"
        )
    failed = sorted(sample_id for sample_id, record in by_id.items() if record["status"] != "completed")
    if failed:
        raise ValueError(f"{mode} has {len(failed)} failed record(s): {failed[:5]}")
    return records, by_id


def _consistent_field(mode: str, records: Sequence[Mapping[str, Any]], field: str) -> Any:
    values = {record[field] for record in records}
    if len(values) != 1:
        preview = sorted(str(value) for value in values)[:5]
        raise ValueError(f"Inconsistent {field} values in {mode} records: {preview}")
    return next(iter(values))


def audit_outputs(
    baseline_path: Path | str,
    perturb_path: Path | str,
    vcd_path: Path | str,
    *,
    expected_baseline: int = _DEFAULT_EXPECTED_TOTAL["baseline"],
    expected_perturb: int = _DEFAULT_EXPECTED_TOTAL["perturb"],
    expected_vcd: int | None = None,
    allow_partial_vcd: bool = False,
) -> dict[str, Any]:
    """Verify baseline/perturb/VCD parity, coverage, and VCD invariants."""
    baseline, baseline_by_id = _read_unique_mode_records(Path(baseline_path), "baseline", expected_baseline)
    perturb, perturb_by_id = _read_unique_mode_records(Path(perturb_path), "perturb", expected_perturb)
    vcd_raw, _ = _read_unique_mode_records(Path(vcd_path), "vcd", None)
    if expected_vcd is None:
        expected_vcd = len(vcd_raw) if allow_partial_vcd else _DEFAULT_EXPECTED_TOTAL["vcd"]
    if len(vcd_raw) != expected_vcd:
        raise ValueError(
            f"vcd record count {len(vcd_raw)} does not match expected {expected_vcd}: {Path(vcd_path)}"
        )
    vcd, vcd_by_id = _read_unique_mode_records(Path(vcd_path), "vcd", expected_vcd)

    run_id = _consistent_field("baseline", baseline, "run_id")
    model_id = _consistent_field("baseline", baseline, "model_id")
    model_revision = _consistent_field("baseline", baseline, "model_revision")
    dataset_revision = _consistent_field("baseline", baseline, "dataset_revision")
    for mode, records in (("perturb", perturb), ("vcd", vcd)):
        actual_run_id = _consistent_field(mode, records, "run_id")
        if actual_run_id != run_id:
            raise ValueError(
                f"run_id mismatch between baseline and {mode}: {run_id!r} != {actual_run_id!r}"
            )
    for field, expected in (
        ("model_id", model_id),
        ("model_revision", model_revision),
        ("dataset_revision", dataset_revision),
    ):
        actual = _consistent_field("vcd", vcd, field)
        if actual != expected:
            raise ValueError(
                f"{field} mismatch between baseline and vcd: {expected!r} != {actual!r}"
            )

    baseline_ids = set(baseline_by_id)
    vcd_ids = set(vcd_by_id)
    if allow_partial_vcd:
        extra = sorted(vcd_ids - baseline_ids)[:5]
        if extra:
            raise ValueError(f"vcd sample_id set differs from baseline: missing=[] extra={extra}")
    elif vcd_ids != baseline_ids:
        missing = sorted(baseline_ids - vcd_ids)[:5]
        extra = sorted(vcd_ids - baseline_ids)[:5]
        raise ValueError(f"vcd sample_id set differs from baseline: missing={missing} extra={extra}")
    baseline_visual_ids = {
        sample_id
        for sample_id, record in baseline_by_id.items()
        if record["visual_input"] in {1, 2}
    }
    perturb_ids = set(perturb_by_id)
    if perturb_ids != baseline_visual_ids:
        missing = sorted(baseline_visual_ids - perturb_ids)[:5]
        extra = sorted(perturb_ids - baseline_visual_ids)[:5]
        raise ValueError(
            "perturb sample_id set differs from baseline visual_input in (1, 2): "
            f"missing={missing} extra={extra}"
        )

    config_fingerprints = {
        (
            record["vcd_config"]["alpha"],
            record["vcd_config"]["beta"],
            record["vcd_config"]["noise_step"],
            record["vcd_config"]["seed"],
            record["vcd_config"]["schedule"],
        )
        for record in vcd
    }
    if len(config_fingerprints) != 1:
        raise ValueError(f"Inconsistent vcd_config hyperparameters across records: {sorted(config_fingerprints)[:5]}")
    alpha, beta, noise_step, seed, schedule = next(iter(config_fingerprints))
    if schedule != VCD_SCHEDULE_NAME:
        raise ValueError(f"VCD schedule must be {VCD_SCHEDULE_NAME!r}, got {schedule!r}")

    v0_ids = {
        sample_id
        for sample_id in vcd_ids
        if baseline_by_id[sample_id]["visual_input"] == 0
    }
    mismatches: list[str] = []
    for sample_id in sorted(vcd_ids):
        base = baseline_by_id[sample_id]
        record = vcd_by_id[sample_id]
        config = record["vcd_config"]
        if record["visual_input"] == 0:
            if config["applied"]:
                mismatches.append(f"{sample_id}: v0 applied must be False")
            for field in _V0_COPY_FIELDS:
                if record[field] != base[field]:
                    mismatches.append(f"{sample_id}: v0 {field} differs from baseline")
        else:
            if not config["applied"]:
                mismatches.append(f"{sample_id}: visual applied must be True")
            if record["visual_input"] != base["visual_input"]:
                mismatches.append(f"{sample_id}: visual_input differs from baseline")
    if mismatches:
        raise ValueError(
            f"VCD parity check failed for {len(mismatches)} field(s): {mismatches[:5]}"
        )

    visual_input_counts = {"0": 0, "1": 0, "2": 0}
    for record in baseline:
        visual_input_counts[str(record["visual_input"])] += 1
    vcd_applied_counts = {"v0_false": 0, "v1_true": 0, "v2_true": 0}
    for record in vcd:
        key = "v0_false" if record["visual_input"] == 0 else f"v{record['visual_input']}_true"
        vcd_applied_counts[key] += 1
    return {
        "status": "passed",
        "counts": {"baseline": len(baseline), "perturb": len(perturb), "vcd": len(vcd)},
        "expected_totals": {
            "baseline": expected_baseline,
            "perturb": expected_perturb,
            "vcd": expected_vcd,
        },
        "partial_vcd": bool(allow_partial_vcd),
        "duplicates": {"baseline": 0, "perturb": 0, "vcd": 0},
        "run_id": run_id,
        "model_id": model_id,
        "model_revision": model_revision,
        "dataset_revision": dataset_revision,
        "visual_input_counts": visual_input_counts,
        "v0_copy_parity": {"checked": len(v0_ids), "mismatches": 0, "fields": list(_V0_COPY_FIELDS)},
        "vcd_applied_counts": vcd_applied_counts,
        "vcd_config": {
            "schedule": schedule,
            "alpha": alpha,
            "beta": beta,
            "noise_step": noise_step,
            "seed": seed,
        },
        "forbidden_gt_keys": 0,
    }


def write_kaggle_notebook(
    output_path: Path | str,
    *,
    model_slug: str = "smolvlm2-2.2b-instruct",
    mode: str = "baseline",
    offset: int = 0,
    limit: int = 300,
) -> Path:
    if mode not in _MODE_VALIDATORS:
        raise ValueError(f"Unsupported mode: {mode!r}")
    get_model_spec(model_slug)
    target = Path(output_path)
    setup_cell = [
        f'MODEL_SLUG = "{model_slug}"\n',
        f'MODE = "{mode}"\n',
        f"OFFSET = {int(offset)}\n",
        f"LIMIT = {int(limit)}\n",
        'DATASET = "/kaggle/input/hallusionbench/HallusionBench.json"\n',
        'IMAGE_DIR = "/kaggle/input/hallusionbench/data"\n',
        'OUTPUT = f"/kaggle/working/artifacts/hallusion/{MODEL_SLUG}/{MODE}_shard_{OFFSET}_{LIMIT}.jsonl"\n',
        'BASE = "/kaggle/input/hallusionbench-baseline/baseline_records.jsonl"\n',
        'BASELINE_ARG = f"--baseline {BASE}" if MODE == "vcd" or MODE in ("vcd_fast", "sym_pilot") else ""\n',
    ]
    run_cell = [
        "!pip install -q -r worker/requirements-smolvlm2.txt\n",
        "!python -m worker.hallusion.runner run \\\n",
        "  --model {MODEL_SLUG} --mode {MODE} --env kaggle \\\n",
        "  --dataset {DATASET} --image-dir {IMAGE_DIR} \\\n",
        "  --output {OUTPUT} --offset {OFFSET} --limit {LIMIT} --resume {BASELINE_ARG}\n",
    ]
    merge_cell = [
        "!python -m worker.hallusion.runner merge \\\n",
        "  --inputs /kaggle/working/artifacts/hallusion/{MODEL_SLUG}/{MODE}_shard_*.jsonl \\\n",
        "  --output /kaggle/working/artifacts/hallusion/{MODEL_SLUG}/{MODE}_records.jsonl \\\n",
        "  --dataset {DATASET}\n",
    ]
    notebook = {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# HallusionBench {model_slug} {mode} on Kaggle T4\n",
                    "\n",
                    "One-shot shard cell: edit MODEL_SLUG / MODE / OFFSET / LIMIT then run all cells.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": setup_cell,
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": run_cell,
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": merge_cell,
            },
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return target


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="HallusionBench inference runner and JSONL merge tools")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--model", required=True)
    run_parser.add_argument("--mode", choices=_RUN_MODES, default="baseline")
    run_parser.add_argument("--env", choices=("local", "kaggle"), default="local")
    run_parser.add_argument("--dataset", type=Path, required=True)
    run_parser.add_argument("--image-dir", type=Path, default=None)
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument("--offset", type=int, default=0)
    run_parser.add_argument("--limit", type=int, default=None)
    run_parser.add_argument("--resume", action="store_true")
    run_parser.add_argument("--run-id", default=None)
    run_parser.add_argument("--baseline", type=Path, default=None)
    run_parser.add_argument("--alpha", type=float, default=VCD_DEFAULT_ALPHA)
    run_parser.add_argument("--beta", type=float, default=VCD_DEFAULT_BETA)
    run_parser.add_argument("--noise-step", type=int, default=VCD_DEFAULT_NOISE_STEP)
    run_parser.add_argument("--seed", type=int, default=42)
    run_parser.add_argument("--split", choices=("dev", "test"), default=None)
    run_parser.add_argument("--splits", type=Path, default=None)
    run_parser.add_argument("--sample-ids-file", type=Path, default=None)
    run_parser.add_argument("--ocr-cache-dir", type=Path, default=None)
    run_parser.add_argument("--device", default=None)
    run_parser.add_argument("--cache-dir", type=Path, default=None)
    run_parser.add_argument("--allow-download", action="store_true")
    merge_parser = subparsers.add_parser("merge")
    merge_parser.add_argument("--inputs", nargs="+", required=True, type=Path)
    merge_parser.add_argument("--output", required=True, type=Path)
    merge_parser.add_argument("--expected-total", type=int, default=None)
    merge_parser.add_argument("--dataset", type=Path, default=None)
    merge_parser.add_argument("--strict", action="store_true")
    notebook_parser = subparsers.add_parser("kaggle-notebook")
    notebook_parser.add_argument("--output", required=True, type=Path)
    notebook_parser.add_argument("--model", default="smolvlm2-2.2b-instruct")
    notebook_parser.add_argument(
        "--mode",
        choices=("baseline", "perturb", "vcd", "vcd_fast", "sym_pilot", "pa2"),
        default="baseline",
    )
    notebook_parser.add_argument("--offset", type=int, default=0)
    notebook_parser.add_argument("--limit", type=int, default=300)
    audit_parser = subparsers.add_parser("audit")
    audit_parser.add_argument("--baseline", required=True, type=Path)
    audit_parser.add_argument("--perturb", required=True, type=Path)
    audit_parser.add_argument("--vcd", required=True, type=Path)
    audit_parser.add_argument("--expected-baseline", type=int, default=_DEFAULT_EXPECTED_TOTAL["baseline"])
    audit_parser.add_argument("--expected-perturb", type=int, default=_DEFAULT_EXPECTED_TOTAL["perturb"])
    audit_parser.add_argument("--expected-vcd", type=int, default=None)
    audit_parser.add_argument(
        "--allow-partial-vcd",
        "--partial-vcd",
        dest="allow_partial_vcd",
        action="store_true",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "run":
            runtime = HallusionModelRuntime(
                args.model,
                env=args.env,
                device=args.device,
                cache_dir=args.cache_dir,
                allow_download=args.allow_download,
            )
            try:
                summary = run_inference(
                    runtime,
                    dataset_path=args.dataset,
                    image_dir=args.image_dir,
                    output_path=args.output,
                    mode=args.mode,
                    run_id=args.run_id,
                    offset=args.offset,
                    limit=args.limit,
                    resume=args.resume,
                    baseline_path=args.baseline,
                    alpha=args.alpha,
                    beta=args.beta,
                    noise_step=args.noise_step,
                    seed=args.seed,
                    split=args.split,
                    splits_path=args.splits,
                    sample_ids_file=args.sample_ids_file,
                    ocr_cache_dir=args.ocr_cache_dir,
                )
            finally:
                runtime.close()
            print(f"run: {json.dumps(summary, ensure_ascii=False)}")
            return 0
        if args.command == "merge":
            summary = merge_jsonl(
                args.inputs,
                args.output,
                expected_total=args.expected_total,
                dataset_path=args.dataset,
                strict=args.strict,
            )
            print(f"merge: {json.dumps(summary, ensure_ascii=False)}")
            return 0
        if args.command == "kaggle-notebook":
            written = write_kaggle_notebook(
                args.output,
                model_slug=args.model,
                mode=args.mode,
                offset=args.offset,
                limit=args.limit,
            )
            print(f"kaggle-notebook: {written}")
            return 0
        if args.command == "audit":
            summary = audit_outputs(
                args.baseline,
                args.perturb,
                args.vcd,
                expected_baseline=args.expected_baseline,
                expected_perturb=args.expected_perturb,
                expected_vcd=args.expected_vcd,
                allow_partial_vcd=args.allow_partial_vcd,
            )
            print(f"audit: {json.dumps(summary, ensure_ascii=False)}")
            return 0
        raise ValueError(f"Unknown command: {args.command}")
    except (ValueError, OSError, HallusionSchemaError, ModelAdapterError) as exc:
        print(f"runner error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    raise SystemExit(main())
