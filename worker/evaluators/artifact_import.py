"""Import and verify the project's checked-in pilot result artifacts into Run Bundle v1.0."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any

from .core import EvaluationError
from .hallusionbench import build_hallusionbench_bundle
from .mmhal import audit_mmhal_bundle, build_mmhal_score_bundle
from .pope import build_pope_bundle

POPE_MODELS = {
    "Phi4": ("microsoft/Phi-4-multimodal-instruct", "Phi-4-multimodal"),
    "Qwen3": ("Qwen/Qwen3-VL-4B-Instruct", "Qwen3"),
    "SmolVLM2": ("HuggingFaceTB/SmolVLM2-2.2B-Instruct", "SmolVLM2"),
}
HB_MODELS = {
    "smolvlm2": ("HuggingFaceTB/SmolVLM2-2.2B-Instruct", "SmolVLM2"),
    "qwen3_vl": ("Qwen/Qwen3-VL-4B-Instruct", "Qwen3-VL"),
    "phi4_multimodal": ("microsoft/Phi-4-multimodal-instruct", "Phi-4-multimodal"),
}
MMHAL_MODELS = {
    "SmolVLM2": ("HuggingFaceTB/SmolVLM2-2.2B-Instruct", "SmolVLM2"),
    "Qwen3": ("Qwen/Qwen3-VL-4B-Instruct", "Qwen3-VL"),
    "Phi4": ("microsoft/Phi-4-multimodal-instruct", "Phi-4-multimodal"),
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_git_json(repo: Path, ref: str, relative_path: str) -> tuple[Any, str]:
    result = subprocess.run(
        ["git", "-c", f"safe.directory={repo}", "show", f"{ref}:{relative_path}"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return json.loads(result.stdout), result.stdout


def _write_bundle(path: Path, bundle: dict[str, Any], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing bundle: {path}; pass --overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _assert_close(actual: Any, expected: Any, where: str, failures: list[str]) -> None:
    if isinstance(expected, bool) or isinstance(actual, bool):
        if actual != expected:
            failures.append(f"{where}: {actual!r} != {expected!r}")
        return
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if abs(float(actual) - float(expected)) > 1e-6:
            failures.append(f"{where}: {actual!r} != {expected!r}")
        return
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key, value in expected.items():
            if key not in actual:
                failures.append(f"{where}.{key}: missing")
            else:
                _assert_close(actual[key], value, f"{where}.{key}", failures)
        return
    if actual != expected:
        failures.append(f"{where}: {actual!r} != {expected!r}")


def import_benchmark_artifacts(
    benchmark_root: Path,
    output_dir: Path,
    *,
    hallusion_ref: str = "origin/benchmark/hallusionbench",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Create nine separate pilot bundles and cross-check them against source summaries."""
    root = Path(benchmark_root).resolve()
    out = Path(output_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Benchmark repository does not exist: {root}")
    outputs: list[dict[str, Any]] = []
    failures: list[str] = []
    source_hashes: dict[str, str] = {}

    # POPE: common, provenance-locked 900-row pilot; predictions were normalized upstream.
    pope_dir = root / "reports" / "pope_three_models_20261122"
    pope_path = pope_dir / "pilot900_predictions.csv"
    pope_rows = _read_csv(pope_path)
    pope_id_source_path = root / "benchmarks" / "pope" / "Phi-4-multimodal" / "Output" / "vlm_predictions.csv"
    pope_id_source = _read_csv(pope_id_source_path)
    question_ids: dict[tuple[str, str], str] = {}
    pope_source_by_key: dict[tuple[str, str], dict[str, str]] = {}
    for source_row in pope_id_source:
        key = (str(source_row.get("category", "")).strip().lower(), str(source_row.get("id", "")).strip())
        qid = str(source_row.get("question_id", "")).strip()
        if not key[1] or not qid:
            continue
        if key in question_ids and question_ids[key] != qid:
            raise EvaluationError(f"Ambiguous POPE source question_id for key {key}")
        question_ids[key] = qid
        pope_source_by_key[key] = source_row
    pope_provenance = _read_json(pope_dir / "provenance.json")
    pope_expected_all = _read_json(pope_dir / "metrics.json")
    source_hashes[str(pope_path)] = hashlib.sha256(pope_path.read_bytes()).hexdigest()
    source_hashes[str(pope_id_source_path)] = hashlib.sha256(pope_id_source_path.read_bytes()).hexdigest()
    for name, (model_id, model_label) in POPE_MODELS.items():
        records = [row for row in pope_rows if row.get("model") == name]
        if not records:
            raise EvaluationError(f"No POPE pilot rows found for model {name}")
        normalized = []
        for row in records:
            key = (row["category"].strip().lower(), row["id"].strip())
            qid = question_ids.get(key)
            if qid is None:
                raise EvaluationError(f"Cannot map POPE pilot row to canonical question_id: {key}")
            if key not in pope_source_by_key or row["question"].strip() != pope_source_by_key[key].get("question", "").strip():
                raise EvaluationError(f"POPE question mismatch for source id {key}")
            qid_normalized = str(int(qid)) if qid.isdigit() else qid
            sid = "pope-" + key[0] + "-" + qid_normalized
            normalized.append({
                "sample_id": sid,
                "question": row["question"],
                "image_ref": None,
                "reference": row["label"],
                "prediction": row["prediction"],
                "strategy": row["category"],
                "status": row["status"],
                "id": row["id"],
                "question_id": qid_normalized,
                "image_source": row.get("image_source"),
                "raw_output": row.get("raw_output"),
                "error": row.get("error"),
            })
        bundle, summary = build_pope_bundle(
            run_id=f"pope-{name.lower()}-pilot900",
            model_id=model_id,
            model_label=model_label,
            model_revision=None,
            rows=normalized,
            dataset_revision=pope_provenance.get("dataset_revision"),
        )
        expected = pope_expected_all[name]["pilot900"]
        _assert_close(summary["overall"], expected["overall"], f"POPE {name} overall", failures)
        _assert_close(summary["by_strategy"], expected["by_category"], f"POPE {name} by strategy", failures)
        target = out / f"pope_{name.lower()}_pilot900.bundle.json"
        _write_bundle(target, bundle, overwrite=overwrite)
        outputs.append({"dataset": "pope", "model": name, "samples": len(bundle["samples"]), "bundle": str(target), "metrics_match_source": not failures or not any(f"POPE {name}" in x for x in failures)})

    # HallusionBench: use the branch's persisted, enriched evaluation rows and re-score raw answers.
    repo = root
    hb_ref = hallusion_ref
    for model_key, (model_id, model_label) in HB_MODELS.items():
        relative = f"benchmarks/hallusionbench/results/{model_key}/{model_key}_hallusionbench_evaluation.json"
        metric_relative = f"benchmarks/hallusionbench/results/{model_key}/metrics.json"
        working_eval = root / relative
        working_metrics = root / metric_relative
        if working_eval.is_file() and working_metrics.is_file():
            rows = _read_json(working_eval)
            saved_metrics = _read_json(working_metrics)
            raw_eval = working_eval.read_bytes()
            raw_metrics = working_metrics.read_bytes()
        else:
            rows, raw_eval = _read_git_json(repo, hb_ref, relative)
            saved_metrics, raw_metrics = _read_git_json(repo, hb_ref, metric_relative)
            raw_eval = raw_eval.encode("utf-8")
            raw_metrics = raw_metrics.encode("utf-8")
        source_hashes[f"{hb_ref}:{relative}"] = hashlib.sha256(raw_eval).hexdigest()
        source_hashes[f"{hb_ref}:{metric_relative}"] = hashlib.sha256(raw_metrics).hexdigest()
        summary_json, _ = _read_git_json(repo, hb_ref, f"benchmarks/hallusionbench/results/{model_key}/{model_key}_hallusionbench_summary.json") if not working_eval.is_file() else (_read_json(root / f"benchmarks/hallusionbench/results/{model_key}/{model_key}_hallusionbench_summary.json"), "")
        bundle, summary = build_hallusionbench_bundle(
            run_id=f"hallusionbench-{model_key}-pilot34",
            model_id=model_id,
            model_label=model_label,
            model_revision=summary_json.get("model_revision"),
            rows=rows,
            dataset_revision=summary_json.get("dataset_revision"),
        )
        for field in ("summary_counts", "metrics", "by_category", "by_subcategory", "by_difficulty", "by_visual_input"):
            _assert_close(summary[field], saved_metrics[field], f"HallusionBench {model_key} {field}", failures)
        target = out / f"hallusionbench_{model_key}_pilot34.bundle.json"
        _write_bundle(target, bundle, overwrite=overwrite)
        outputs.append({"dataset": "hallusionbench", "model": model_key, "samples": len(bundle["samples"]), "bundle": str(target), "metrics_match_source": not any(f"HallusionBench {model_key}" in x for x in failures)})

    # MMHal: import source score ledger; no new judge call or inferred score is made.
    mmhal_path = root / "reports" / "mmhal_three_models_20261121" / "review_288_cases.csv"
    mmhal_report_path = root / "reports" / "mmhal_three_models_20261121" / "summary.json"
    mmhal_rows = _read_csv(mmhal_path)
    mmhal_expected = _read_json(mmhal_report_path)
    source_hashes[str(mmhal_path)] = hashlib.sha256(mmhal_path.read_bytes()).hexdigest()
    for name, (model_id, model_label) in MMHAL_MODELS.items():
        records = [row for row in mmhal_rows if row.get("model") == name]
        if not records:
            raise EvaluationError(f"No MMHal score rows found for model {name}")
        first_revision = records[0].get("local_dataset_revision") or None
        bundle, summary = build_mmhal_score_bundle(
            run_id=f"mmhal-{name.lower()}-saved-scores-96",
            model_id=model_id,
            model_label=model_label,
            model_revision=None,
            rows=records,
            dataset_revision=first_revision,
        )
        source_summary = mmhal_expected["by_model"][name]
        audit = audit_mmhal_bundle(
            bundle,
            expected_sample_count=source_summary["n"],
            expected_score_total=source_summary["source_score_sum"],
            expected_below_threshold=source_summary["source_below3"],
        )
        if not audit.ok:
            failures.extend(f"MMHal {name}: {issue}" for issue in audit.issues)
        _assert_close(summary["average_score"], source_summary["source_average"], f"MMHal {name} average", failures)
        target = out / f"mmhal_{name.lower()}_saved-scores96.bundle.json"
        _write_bundle(target, bundle, overwrite=overwrite)
        outputs.append({"dataset": "mmhal", "model": name, "samples": len(bundle["samples"]), "bundle": str(target), "metrics_match_source": audit.ok})

    audit_report = {
        "source_repository": str(root),
        "hallusion_ref": hb_ref,
        "artifact_count": len(outputs),
        "all_metrics_match_source": not failures,
        "failures": failures,
        "source_sha256": source_hashes,
        "bundles": outputs,
        "scope_notes": {
            "pope": "common 900-row pilot; labels/predictions from provenance-audited joined CSV; sample_id uses source question_id; prompts/preprocessing differ between models",
            "hallusionbench": "34-row per-model pilot; deterministic alternative_evaluation_rule_based parser/metrics re-computed; protocol_version remains unverified draft",
            "mmhal": "saved GPT-6-attributed judge scores; score values audited, never regenerated; sources do not establish identical judging inputs across models",
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    audit_path = out / "b06_import_audit.json"
    if audit_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing audit report: {audit_path}; pass --overwrite to replace it")
    audit_path.write_text(json.dumps(audit_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise EvaluationError(f"Source score mismatches found; see {audit_path}")
    return audit_report
