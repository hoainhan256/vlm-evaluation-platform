from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any

DEFAULT_MODELS_PATH = Path(__file__).with_name("models.json")

FORBIDDEN_INFERENCE_KEYS: frozenset[str] = frozenset(
    {
        "gt_answer",
        "gt_answer_details",
        "reference",
        "reference_answer",
        "reference_details",
        "ground_truth",
        "ground_truth_answer",
        "label",
    }
)

_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_VALID_CATEGORIES = frozenset({"VD", "VS"})
_VALID_VISUAL_INPUTS = frozenset({0, 1, 2})
_VALID_DIFFICULTIES = frozenset({"easy", "hard"})
_VALID_STATUSES = frozenset({"completed", "failed"})
_VALID_SPLITS = frozenset({"dev", "test"})
_VALID_CAUSES = frozenset({"Correct", "LH", "VI", "Mix", "technical_error", "format_violation"})
_VALID_PAIR_CAUSES = frozenset({"Correct", "LH", "VI", "Mix", "incomplete", "error"})
_VALID_DETECTOR_MODES = frozenset({"single_sample", "paired_audit"})
_VALID_PREDICTED_CAUSES = _VALID_CAUSES | frozenset({"uncertain"})
_VALID_RISK_BANDS = frozenset({"low", "medium", "high", "excluded"})
_VALID_VERDICTS = frozenset({"supported", "contradicted", "uncertain"})
_FINDING_KEYS = frozenset({"detector_id", "claim", "verdict", "evidence"})

# Contract A: baseline inference outputs (strictly no ground-truth keys).
_CONTRACT_A_REQUIRED = frozenset(
    {
        "run_id",
        "model_id",
        "model_revision",
        "dataset_revision",
        "sample_id",
        "pair_key",
        "figure_key",
        "set_id",
        "category",
        "subcategory",
        "visual_input",
        "difficulty",
        "question",
        "image_ref",
        "image_sha256",
        "data_quality_flag",
        "status",
        "error",
        "prompt",
        "raw_response",
        "yes_no_probs",
        "runtime",
        "elapsed_ms",
        "mode",
    }
)
# Contract B: perturbation (gray/swap) probability records (strictly no ground-truth keys).
_CONTRACT_B_REQUIRED = frozenset({"run_id", "sample_id", "status", "error", "gray", "swap"})
# Contract C: Figure 3 decision-tree cause labels (evaluation-only).
_CONTRACT_C_REQUIRED = frozenset(
    {
        "run_id",
        "sample_id",
        "pair_key",
        "figure_key",
        "group_id",
        "set_id",
        "category",
        "subcategory",
        "visual_input",
        "difficulty",
        "split",
        "status",
        "gt_answer",
        "parsed_pred",
        "is_correct",
        "is_technical_error",
        "is_format_violation",
        "data_quality_flag",
        "incomplete_control_pair",
        "control_sample_id",
        "control_is_correct",
        "eval_all_cause",
        "cause",
        "is_hallucination",
        "is_lh_strict",
        "is_lh_inclusive",
        "pair_all_correct",
        "pair_cause",
    }
)
# Contract D: VCD inference outputs (Contract A + sigmoid vcd_config).
_CONTRACT_D_REQUIRED = _CONTRACT_A_REQUIRED | frozenset({"vcd_config"})
# PA-2: OCR-grounded prompt outputs (canonical Contract A mode or legacy Kaggle format).
_PA2_ALLOWED_SUBCATEGORIES = frozenset({"ocr", "table"})
_PA2_LEGACY_REQUIRED = frozenset(
    {
        "sample_id",
        "model",
        "method",
        "subcategory",
        "visual_input",
        "status",
        "error",
        "raw_response",
        "yes_no_probs",
        "elapsed_ms",
    }
)
# Contract E: calibrated detector predictions, hallucination probabilities, and findings.
_CONTRACT_E_REQUIRED = frozenset(
    {
        "sample_id",
        "set_id",
        "split",
        "detector_mode",
        "is_technical_error",
        "is_format_violation",
        "data_quality_flag",
        "p_hallucination",
        "p_language_hallucination",
        "predicted_cause",
        "risk_band",
        "verdict",
        "signals",
        "findings",
    }
)


class HallusionSchemaError(ValueError):
    pass


def _require_mapping(obj: Any, ctx: str) -> dict[str, Any]:
    if not isinstance(obj, Mapping):
        raise HallusionSchemaError(f"{ctx} must be a mapping/JSON object")
    return dict(obj)


def _require_nonempty_str(val: Any, ctx: str) -> str:
    if not isinstance(val, str) or not val.strip():
        raise HallusionSchemaError(f"{ctx} must be a non-empty string")
    return val


def _require_optional_str(val: Any, ctx: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise HallusionSchemaError(f"{ctx} must be a string or null")
    return val


def _require_optional_nonempty_str(val: Any, ctx: str) -> str | None:
    if val is None:
        return None
    return _require_nonempty_str(val, ctx)


def _require_bool(val: Any, ctx: str) -> bool:
    if not isinstance(val, bool):
        raise HallusionSchemaError(f"{ctx} must be a boolean")
    return val


def _require_int(val: Any, ctx: str, *, minimum: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise HallusionSchemaError(f"{ctx} must be an integer")
    if minimum is not None and val < minimum:
        raise HallusionSchemaError(f"{ctx} must be >= {minimum}")
    return val


def _require_finite_number(
    val: Any,
    ctx: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise HallusionSchemaError(f"{ctx} must be a finite number")
    num = float(val)
    if minimum is not None and num < minimum:
        raise HallusionSchemaError(f"{ctx} must be >= {minimum}")
    if maximum is not None and num > maximum:
        raise HallusionSchemaError(f"{ctx} must be <= {maximum}")
    return num


def _assert_no_forbidden_keys(obj: Any, ctx: str) -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if isinstance(key, str) and key.strip().lower() in FORBIDDEN_INFERENCE_KEYS:
                raise HallusionSchemaError(
                    f"Forbidden ground-truth key {key!r} detected in {ctx}"
                )
            _assert_no_forbidden_keys(value, f"{ctx}.{key}")
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        for idx, item in enumerate(obj):
            _assert_no_forbidden_keys(item, f"{ctx}[{idx}]")


def _assert_finite_numbers(obj: Any, ctx: str) -> None:
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            _assert_finite_numbers(value, f"{ctx}.{key}")
    elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        for idx, item in enumerate(obj):
            _assert_finite_numbers(item, f"{ctx}[{idx}]")
    elif isinstance(obj, float) and not math.isfinite(obj):
        raise HallusionSchemaError(f"{ctx} contains non-finite float: {obj!r}")


def _check_required_keys(data: Mapping[str, Any], required: frozenset[str], ctx: str) -> None:
    missing = sorted(required - set(data.keys()))
    if missing:
        raise HallusionSchemaError(f"{ctx} missing required field(s): {missing}")


def _validate_yes_no_probs(
    probs: Any,
    *,
    require_raw_and_logits: bool,
    ctx: str,
) -> dict[str, Any]:
    obj = _require_mapping(probs, ctx)
    p_yes = _require_finite_number(obj.get("p_yes"), f"{ctx}.p_yes", minimum=0.0, maximum=1.0)
    p_no = _require_finite_number(obj.get("p_no"), f"{ctx}.p_no", minimum=0.0, maximum=1.0)
    if abs((p_yes + p_no) - 1.0) > 1e-4:
        raise HallusionSchemaError(
            f"{ctx} probability sum must equal 1.0 (got p_yes={p_yes}, p_no={p_no})"
        )
    margin = _require_finite_number(obj.get("margin"), f"{ctx}.margin")
    if require_raw_and_logits:
        _require_finite_number(obj.get("p_yes_raw"), f"{ctx}.p_yes_raw", minimum=0.0, maximum=1.0)
        _require_finite_number(obj.get("p_no_raw"), f"{ctx}.p_no_raw", minimum=0.0, maximum=1.0)
        logit_yes = _require_finite_number(obj.get("logit_yes"), f"{ctx}.logit_yes")
        logit_no = _require_finite_number(obj.get("logit_no"), f"{ctx}.logit_no")
        if abs(margin - (logit_yes - logit_no)) > 1e-4:
            raise HallusionSchemaError(
                f"{ctx}.margin ({margin}) does not match logit_yes - logit_no ({logit_yes - logit_no})"
            )
    for token_key in ("yes_token_ids", "no_token_ids"):
        if token_key in obj and obj[token_key] is not None:
            ids = obj[token_key]
            if not isinstance(ids, list) or not all(
                isinstance(x, int) and not isinstance(x, bool) for x in ids
            ):
                raise HallusionSchemaError(f"{ctx}.{token_key} must be a list of integers")
    return obj


def _validate_finding(finding: Any, ctx: str) -> dict[str, str]:
    obj = _require_mapping(finding, ctx)
    if set(obj.keys()) != _FINDING_KEYS:
        raise HallusionSchemaError(
            f"{ctx} must have exact keys {sorted(_FINDING_KEYS)}, got {sorted(obj.keys())}"
        )
    for field in ("detector_id", "claim", "evidence"):
        _require_nonempty_str(obj[field], f"{ctx}.{field}")
    if obj["verdict"] not in _VALID_VERDICTS:
        raise HallusionSchemaError(f"{ctx}.verdict must be one of {sorted(_VALID_VERDICTS)}")
    return {k: str(obj[k]) for k in _FINDING_KEYS}


def load_models_config(path: Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else DEFAULT_MODELS_PATH
    try:
        raw = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HallusionSchemaError(f"Cannot load models config {target}: {exc}") from exc
    cfg = _require_mapping(raw, "models_config")
    _require_nonempty_str(cfg.get("schema_version"), "models_config.schema_version")
    _require_nonempty_str(cfg.get("prompt_template"), "models_config.prompt_template")
    defaults = _require_mapping(cfg.get("generation_defaults"), "models_config.generation_defaults")
    _require_bool(defaults.get("do_sample"), "models_config.generation_defaults.do_sample")
    _require_int(defaults.get("num_beams"), "models_config.generation_defaults.num_beams", minimum=1)
    _require_int(
        defaults.get("max_new_tokens"), "models_config.generation_defaults.max_new_tokens", minimum=1
    )

    models = cfg.get("models")
    if not isinstance(models, list) or not models:
        raise HallusionSchemaError("models_config.models must be a non-empty list")
    seen_slugs: set[str] = set()
    for idx, entry in enumerate(models):
        m_ctx = f"models_config.models[{idx}]"
        m = _require_mapping(entry, m_ctx)
        slug = _require_nonempty_str(m.get("slug"), f"{m_ctx}.slug")
        if slug in seen_slugs:
            raise HallusionSchemaError(f"Duplicate model slug in models.json: {slug}")
        seen_slugs.add(slug)
        _require_nonempty_str(m.get("label"), f"{m_ctx}.label")
        _require_nonempty_str(m.get("repo_id"), f"{m_ctx}.repo_id")
        rev = _require_nonempty_str(m.get("revision"), f"{m_ctx}.revision")
        if not _SHA40_RE.fullmatch(rev):
            raise HallusionSchemaError(f"{m_ctx}.revision must be a 40-char lowercase hex SHA")
        _require_nonempty_str(m.get("adapter"), f"{m_ctx}.adapter")
        _require_nonempty_str(m.get("default_dtype"), f"{m_ctx}.default_dtype")
        _require_bool(m.get("supports_text_only"), f"{m_ctx}.supports_text_only")
        _require_optional_nonempty_str(m.get("python_env"), f"{m_ctx}.python_env")
        _require_bool(m.get("trust_remote_code"), f"{m_ctx}.trust_remote_code")
    return deepcopy(cfg)


def get_model_spec(slug: str, path: Path | None = None) -> dict[str, Any]:
    clean_slug = _require_nonempty_str(slug, "slug").strip()
    cfg = load_models_config(path)
    for model in cfg["models"]:
        if model["slug"] == clean_slug:
            return deepcopy(model)
    available = [m["slug"] for m in cfg["models"]]
    raise HallusionSchemaError(f"Unknown model slug {slug!r}. Available: {available}")


def _validate_inference_base(
    record: Mapping[str, Any],
    *,
    required_keys: frozenset[str],
    expected_mode: str,
    ctx: str,
) -> dict[str, Any]:
    data = _require_mapping(record, ctx)
    _assert_no_forbidden_keys(data, ctx)
    _check_required_keys(data, required_keys, ctx)

    for key in ("run_id", "model_id", "model_revision", "dataset_revision", "sample_id", "pair_key", "set_id", "question"):
        _require_nonempty_str(data[key], f"{ctx}.{key}")
    if data["category"] not in _VALID_CATEGORIES:
        raise HallusionSchemaError(f"{ctx}.category must be 'VD' or 'VS'")
    if not isinstance(data["subcategory"], str):
        raise HallusionSchemaError(f"{ctx}.subcategory must be a string")
    vis = _require_int(data["visual_input"], f"{ctx}.visual_input")
    if vis not in _VALID_VISUAL_INPUTS:
        raise HallusionSchemaError(f"{ctx}.visual_input must be 0, 1, or 2")
    if data["difficulty"] is not None and data["difficulty"] not in _VALID_DIFFICULTIES:
        raise HallusionSchemaError(f"{ctx}.difficulty must be 'easy', 'hard', or null")

    if vis == 0:
        if data["figure_key"] is not None:
            raise HallusionSchemaError(f"{ctx}.figure_key must be null when visual_input == 0")
        if data["image_ref"] is not None:
            raise HallusionSchemaError(f"{ctx}.image_ref must be null when visual_input == 0")
    else:
        _require_nonempty_str(data["figure_key"], f"{ctx}.figure_key")
        _require_optional_nonempty_str(data["image_ref"], f"{ctx}.image_ref")

    _require_optional_nonempty_str(data["image_sha256"], f"{ctx}.image_sha256")
    _require_optional_nonempty_str(data["data_quality_flag"], f"{ctx}.data_quality_flag")
    for opt_key in ("group_id", "figure_id", "question_id"):
        if opt_key in data and data[opt_key] is not None:
            _require_nonempty_str(data[opt_key], f"{ctx}.{opt_key}")

    status = data["status"]
    if status not in _VALID_STATUSES:
        raise HallusionSchemaError(f"{ctx}.status must be 'completed' or 'failed'")
    if status == "completed":
        if not isinstance(data["raw_response"], str):
            raise HallusionSchemaError(f"{ctx}.raw_response must be a string when status=='completed'")
        if data["error"] is not None:
            raise HallusionSchemaError(f"{ctx}.error must be null when status=='completed'")
    else:
        if data["raw_response"] is not None:
            raise HallusionSchemaError(f"{ctx}.raw_response must be null when status=='failed'")
        _require_nonempty_str(data["error"], f"{ctx}.error")

    _require_optional_str(data["prompt"], f"{ctx}.prompt")
    if data["yes_no_probs"] is not None:
        _validate_yes_no_probs(
            data["yes_no_probs"], require_raw_and_logits=True, ctx=f"{ctx}.yes_no_probs"
        )

    runtime = _require_mapping(data["runtime"], f"{ctx}.runtime")
    for r_key in ("env", "dtype"):
        _require_nonempty_str(runtime.get(r_key), f"{ctx}.runtime.{r_key}")
    if "gpu" not in runtime or (runtime["gpu"] is not None and not isinstance(runtime["gpu"], str)):
        raise HallusionSchemaError(f"{ctx}.runtime.gpu must be a string or null")

    _require_finite_number(data["elapsed_ms"], f"{ctx}.elapsed_ms", minimum=0.0)
    if data["mode"] != expected_mode:
        raise HallusionSchemaError(f"{ctx}.mode must be {expected_mode!r}")
    return deepcopy(data)


def validate_contract_a_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return _validate_inference_base(
        record,
        required_keys=_CONTRACT_A_REQUIRED,
        expected_mode="baseline",
        ctx="contract_a",
    )


def _validate_swap_probs(swap: Any, sample_id: str, ctx: str) -> dict[str, Any]:
    validated = _validate_yes_no_probs(swap, require_raw_and_logits=False, ctx=ctx)
    src_sid = _require_nonempty_str(
        validated.get("swap_source_sample_id"), f"{ctx}.swap_source_sample_id"
    )
    if src_sid == sample_id:
        raise HallusionSchemaError(
            f"{ctx}.swap_source_sample_id must differ from sample_id ({sample_id})"
        )
    _require_nonempty_str(validated.get("swap_source_set_id"), f"{ctx}.swap_source_set_id")
    _require_int(validated.get("swap_seed"), f"{ctx}.swap_seed")
    if "swap_source_group_id" in validated and validated["swap_source_group_id"] is not None:
        _require_nonempty_str(validated["swap_source_group_id"], f"{ctx}.swap_source_group_id")
    return validated


def validate_contract_b_record(record: Mapping[str, Any]) -> dict[str, Any]:
    ctx = "contract_b"
    data = _require_mapping(record, ctx)
    _assert_no_forbidden_keys(data, ctx)
    _check_required_keys(data, _CONTRACT_B_REQUIRED, ctx)

    _require_nonempty_str(data["run_id"], f"{ctx}.run_id")
    sample_id = _require_nonempty_str(data["sample_id"], f"{ctx}.sample_id")
    status = data["status"]
    if status not in _VALID_STATUSES:
        raise HallusionSchemaError(f"{ctx}.status must be 'completed' or 'failed'")
    if status == "completed":
        if data["error"] is not None:
            raise HallusionSchemaError(f"{ctx}.error must be null when status=='completed'")
        _validate_yes_no_probs(data["gray"], require_raw_and_logits=False, ctx=f"{ctx}.gray")
        _validate_swap_probs(data["swap"], sample_id, f"{ctx}.swap")
    else:
        _require_nonempty_str(data["error"], f"{ctx}.error")
        if data["gray"] is not None:
            _validate_yes_no_probs(data["gray"], require_raw_and_logits=False, ctx=f"{ctx}.gray")
        if data["swap"] is not None:
            _validate_swap_probs(data["swap"], sample_id, f"{ctx}.swap")
    return deepcopy(data)


def validate_contract_c_record(record: Mapping[str, Any]) -> dict[str, Any]:
    ctx = "contract_c"
    data = _require_mapping(record, ctx)
    _check_required_keys(data, _CONTRACT_C_REQUIRED, ctx)

    for key in ("run_id", "sample_id", "pair_key", "group_id", "set_id"):
        _require_nonempty_str(data[key], f"{ctx}.{key}")
    if data["category"] not in _VALID_CATEGORIES:
        raise HallusionSchemaError(f"{ctx}.category must be 'VD' or 'VS'")
    if not isinstance(data["subcategory"], str):
        raise HallusionSchemaError(f"{ctx}.subcategory must be a string")
    vis = _require_int(data["visual_input"], f"{ctx}.visual_input")
    if vis not in _VALID_VISUAL_INPUTS:
        raise HallusionSchemaError(f"{ctx}.visual_input must be 0, 1, or 2")
    if vis == 0:
        if data["figure_key"] is not None:
            raise HallusionSchemaError(f"{ctx}.figure_key must be null when visual_input == 0")
    else:
        _require_nonempty_str(data["figure_key"], f"{ctx}.figure_key")

    if data["difficulty"] is not None and data["difficulty"] not in _VALID_DIFFICULTIES:
        raise HallusionSchemaError(f"{ctx}.difficulty must be 'easy', 'hard', or null")
    if data["split"] is not None and data["split"] not in _VALID_SPLITS:
        raise HallusionSchemaError(f"{ctx}.split must be 'dev', 'test', or null")
    if data["status"] not in _VALID_STATUSES:
        raise HallusionSchemaError(f"{ctx}.status must be 'completed' or 'failed'")
    if data["gt_answer"] not in {"yes", "no"}:
        raise HallusionSchemaError(f"{ctx}.gt_answer must be 'yes' or 'no'")
    if data["parsed_pred"] is not None and data["parsed_pred"] not in {"yes", "no"}:
        raise HallusionSchemaError(f"{ctx}.parsed_pred must be 'yes', 'no', or null")
    if data["is_correct"] is not None and not isinstance(data["is_correct"], bool):
        raise HallusionSchemaError(f"{ctx}.is_correct must be boolean or null")

    is_tech = _require_bool(data["is_technical_error"], f"{ctx}.is_technical_error")
    is_fmt = _require_bool(data["is_format_violation"], f"{ctx}.is_format_violation")
    if is_tech and is_fmt:
        raise HallusionSchemaError(
            f"{ctx} cannot be both is_technical_error and is_format_violation"
        )
    _require_optional_nonempty_str(data["data_quality_flag"], f"{ctx}.data_quality_flag")
    _require_bool(data["incomplete_control_pair"], f"{ctx}.incomplete_control_pair")
    _require_optional_nonempty_str(data["control_sample_id"], f"{ctx}.control_sample_id")
    if data["control_is_correct"] is not None and not isinstance(data["control_is_correct"], bool):
        raise HallusionSchemaError(f"{ctx}.control_is_correct must be boolean or null")

    eval_all_cause = data["eval_all_cause"]
    cause = data["cause"]
    if eval_all_cause not in _VALID_CAUSES:
        raise HallusionSchemaError(f"{ctx}.eval_all_cause invalid: {eval_all_cause!r}")
    if cause not in _VALID_CAUSES:
        raise HallusionSchemaError(f"{ctx}.cause invalid: {cause!r}")

    is_hall = _require_bool(data["is_hallucination"], f"{ctx}.is_hallucination")
    is_lh_strict = _require_bool(data["is_lh_strict"], f"{ctx}.is_lh_strict")
    is_lh_inc = _require_bool(data["is_lh_inclusive"], f"{ctx}.is_lh_inclusive")
    if data["pair_all_correct"] is not None and not isinstance(data["pair_all_correct"], bool):
        raise HallusionSchemaError(f"{ctx}.pair_all_correct must be boolean or null")
    if data["pair_cause"] not in _VALID_PAIR_CAUSES:
        raise HallusionSchemaError(f"{ctx}.pair_cause invalid: {data['pair_cause']!r}")

    if (data["status"] == "failed") != is_tech:
        raise HallusionSchemaError(
            f"{ctx}.is_technical_error ({is_tech}) must match status=='failed' ({data['status']!r})"
        )
    if (cause == "technical_error") != is_tech or (eval_all_cause == "technical_error") != is_tech:
        raise HallusionSchemaError(f"{ctx} technical_error flag must match cause/eval_all_cause=='technical_error'")
    if (cause == "format_violation") != is_fmt or (eval_all_cause == "format_violation") != is_fmt:
        raise HallusionSchemaError(f"{ctx} format_violation flag must match cause/eval_all_cause=='format_violation'")
    # Technical failures have no model output (is_correct=None); format violations are scored wrong (False) in standard metrics.
    if is_tech:
        if data["parsed_pred"] is not None or data["is_correct"] is not None:
            raise HallusionSchemaError(f"{ctx} technical_error must have parsed_pred=None and is_correct=None")
    elif is_fmt:
        if data["parsed_pred"] is not None or data["is_correct"] is not False:
            raise HallusionSchemaError(f"{ctx} format_violation must have parsed_pred=None and is_correct=False")
    else:
        if data["parsed_pred"] not in {"yes", "no"}:
            raise HallusionSchemaError(f"{ctx} valid completed record must have parsed_pred in {{'yes', 'no'}}")
        expected_correct = data["parsed_pred"] == data["gt_answer"]
        if data["is_correct"] is not expected_correct:
            raise HallusionSchemaError(
                f"{ctx}.is_correct ({data['is_correct']}) does not match parsed_pred==gt_answer ({expected_correct})"
            )
        if (cause == "Correct") != expected_correct or (eval_all_cause == "Correct") != expected_correct:
            raise HallusionSchemaError(
                f"{ctx} cause/eval_all_cause=='Correct' must match is_correct={expected_correct}"
            )
    if data["pair_cause"] == "Correct" and data["pair_all_correct"] is not True:
        raise HallusionSchemaError(f"{ctx} pair_cause=='Correct' requires pair_all_correct=True")
    if data["pair_cause"] == "incomplete" and data["pair_all_correct"] is not None:
        raise HallusionSchemaError(f"{ctx} pair_cause=='incomplete' requires pair_all_correct=None")
    if data["pair_cause"] in {"LH", "VI", "Mix"} and data["pair_all_correct"] is not False:
        raise HallusionSchemaError(f"{ctx} pair_cause={data['pair_cause']!r} requires pair_all_correct=False")
    if is_hall != (cause in {"LH", "VI", "Mix"}):
        raise HallusionSchemaError(f"{ctx}.is_hallucination inconsistent with cause={cause!r}")
    if is_lh_strict != (cause == "LH"):
        raise HallusionSchemaError(f"{ctx}.is_lh_strict inconsistent with cause={cause!r}")
    if is_lh_inc != (cause in {"LH", "Mix"}):
        raise HallusionSchemaError(f"{ctx}.is_lh_inclusive inconsistent with cause={cause!r}")

    return deepcopy(data)


def validate_contract_d_record(record: Mapping[str, Any]) -> dict[str, Any]:
    data = _validate_inference_base(
        record,
        required_keys=_CONTRACT_D_REQUIRED,
        expected_mode="vcd",
        ctx="contract_d",
    )
    vcd_cfg = _require_mapping(data["vcd_config"], "contract_d.vcd_config")
    _require_finite_number(vcd_cfg.get("alpha"), "contract_d.vcd_config.alpha", minimum=0.0)
    _require_finite_number(
        vcd_cfg.get("beta"), "contract_d.vcd_config.beta", minimum=0.0, maximum=1.0
    )
    _require_int(vcd_cfg.get("noise_step"), "contract_d.vcd_config.noise_step", minimum=0)
    if vcd_cfg.get("schedule") != "sigmoid":
        raise HallusionSchemaError(
            f"contract_d.vcd_config.schedule must be 'sigmoid', got {vcd_cfg.get('schedule')!r}"
        )
    _require_int(vcd_cfg.get("seed"), "contract_d.vcd_config.seed")
    applied = _require_bool(vcd_cfg.get("applied"), "contract_d.vcd_config.applied")
    if data["visual_input"] == 0 and applied:
        raise HallusionSchemaError(
            "contract_d.vcd_config.applied must be False when visual_input == 0"
        )
    return data


def _validate_pa2_ocr_meta(data: Mapping[str, Any], ctx: str) -> None:
    if "ocr_lines_count" in data and data["ocr_lines_count"] is not None:
        _require_int(data["ocr_lines_count"], f"{ctx}.ocr_lines_count", minimum=0)
    if "ocr_tags" in data and data["ocr_tags"] is not None:
        tags = data["ocr_tags"]
        if not isinstance(tags, list) or not all(
            isinstance(t, str) and bool(t.strip()) for t in tags
        ):
            raise HallusionSchemaError(f"{ctx}.ocr_tags must be a list of non-empty strings")


def validate_pa2_record(
    record: Mapping[str, Any],
    *,
    expected_model_id: str | None = None,
) -> dict[str, Any]:
    ctx = "pa2_record"
    data = _require_mapping(record, ctx)
    _assert_no_forbidden_keys(data, ctx)
    _assert_finite_numbers(data, ctx)

    mode = data.get("mode")
    method = data.get("method")

    if mode == "pa2_ocr_grounded":
        validated = _validate_inference_base(
            data,
            required_keys=_CONTRACT_A_REQUIRED,
            expected_mode="pa2_ocr_grounded",
            ctx=ctx,
        )
        if validated["visual_input"] not in {1, 2}:
            raise HallusionSchemaError(
                f"{ctx}.visual_input must be 1 or 2 (v=0 is forbidden for PA-2)"
            )
        sub = str(validated["subcategory"]).strip().lower()
        if sub not in _PA2_ALLOWED_SUBCATEGORIES:
            raise HallusionSchemaError(
                f"{ctx}.subcategory must be in {sorted(_PA2_ALLOWED_SUBCATEGORIES)}, got {validated['subcategory']!r}"
            )
        _validate_pa2_ocr_meta(validated, ctx)
        if expected_model_id is not None and validated["model_id"] != expected_model_id:
            raise HallusionSchemaError(
                f"{ctx}.model_id mismatch: expected {expected_model_id!r}, got {validated['model_id']!r}"
            )
        return validated

    if mode is None and method == "pa2_ocr_grounded_prompt":
        _check_required_keys(data, _PA2_LEGACY_REQUIRED, ctx)
        _require_nonempty_str(data["sample_id"], f"{ctx}.sample_id")
        vis = _require_int(data["visual_input"], f"{ctx}.visual_input")
        if vis not in {1, 2}:
            raise HallusionSchemaError(
                f"{ctx}.visual_input must be 1 or 2 (v=0 is forbidden for PA-2)"
            )
        sub = _require_nonempty_str(data["subcategory"], f"{ctx}.subcategory").strip().lower()
        if sub not in _PA2_ALLOWED_SUBCATEGORIES:
            raise HallusionSchemaError(
                f"{ctx}.subcategory must be in {sorted(_PA2_ALLOWED_SUBCATEGORIES)}, got {data['subcategory']!r}"
            )
        spec = get_model_spec(data["model"])
        if expected_model_id is not None and spec["repo_id"] != expected_model_id:
            raise HallusionSchemaError(
                f"{ctx}.model slug {data['model']!r} resolves to {spec['repo_id']!r}, expected {expected_model_id!r}"
            )
        status = data["status"]
        if status not in _VALID_STATUSES:
            raise HallusionSchemaError(f"{ctx}.status must be 'completed' or 'failed'")
        if status == "completed":
            if not isinstance(data["raw_response"], str):
                raise HallusionSchemaError(
                    f"{ctx}.raw_response must be a string when status=='completed'"
                )
            if data["error"] is not None:
                raise HallusionSchemaError(f"{ctx}.error must be null when status=='completed'")
        else:
            if data["raw_response"] is not None:
                raise HallusionSchemaError(
                    f"{ctx}.raw_response must be null when status=='failed'"
                )
            _require_nonempty_str(data["error"], f"{ctx}.error")
        if "prompt" in data:
            _require_optional_str(data["prompt"], f"{ctx}.prompt")
        if data["yes_no_probs"] is not None:
            _validate_yes_no_probs(
                data["yes_no_probs"],
                require_raw_and_logits=False,
                ctx=f"{ctx}.yes_no_probs",
            )
        _require_finite_number(data["elapsed_ms"], f"{ctx}.elapsed_ms", minimum=0.0)
        _validate_pa2_ocr_meta(data, ctx)
        return deepcopy(data)

    raise HallusionSchemaError(
        f"{ctx} must have mode=='pa2_ocr_grounded' or legacy method=='pa2_ocr_grounded_prompt'"
    )


def validate_contract_e_record(record: Mapping[str, Any]) -> dict[str, Any]:
    ctx = "contract_e"
    data = _require_mapping(record, ctx)
    _check_required_keys(data, _CONTRACT_E_REQUIRED, ctx)

    _require_nonempty_str(data["sample_id"], f"{ctx}.sample_id")
    _require_nonempty_str(data["set_id"], f"{ctx}.set_id")
    if "group_id" in data and data["group_id"] is not None:
        _require_nonempty_str(data["group_id"], f"{ctx}.group_id")
    if data["split"] not in _VALID_SPLITS:
        raise HallusionSchemaError(f"{ctx}.split must be 'dev' or 'test'")
    if data["detector_mode"] not in _VALID_DETECTOR_MODES:
        raise HallusionSchemaError(
            f"{ctx}.detector_mode must be one of {sorted(_VALID_DETECTOR_MODES)}"
        )

    is_tech = _require_bool(data["is_technical_error"], f"{ctx}.is_technical_error")
    is_fmt = _require_bool(data["is_format_violation"], f"{ctx}.is_format_violation")
    if is_tech and is_fmt:
        raise HallusionSchemaError(f"{ctx} cannot be both technical_error and format_violation")
    _require_optional_nonempty_str(data["data_quality_flag"], f"{ctx}.data_quality_flag")

    p_hall = data["p_hallucination"]
    p_lh = data["p_language_hallucination"]
    if p_hall is not None:
        _require_finite_number(p_hall, f"{ctx}.p_hallucination", minimum=0.0, maximum=1.0)
    if p_lh is not None:
        _require_finite_number(p_lh, f"{ctx}.p_language_hallucination", minimum=0.0, maximum=1.0)

    if data["predicted_cause"] not in _VALID_PREDICTED_CAUSES:
        raise HallusionSchemaError(f"{ctx}.predicted_cause invalid: {data['predicted_cause']!r}")
    if data["risk_band"] not in _VALID_RISK_BANDS:
        raise HallusionSchemaError(f"{ctx}.risk_band invalid: {data['risk_band']!r}")
    if data["verdict"] not in _VALID_VERDICTS:
        raise HallusionSchemaError(f"{ctx}.verdict invalid: {data['verdict']!r}")

    if is_tech or is_fmt:
        expected_pred_cause = "technical_error" if is_tech else "format_violation"
        if data["risk_band"] != "excluded":
            raise HallusionSchemaError(
                f"{ctx}.risk_band must be 'excluded' for technical_error/format_violation"
            )
        if p_hall is not None or p_lh is not None:
            raise HallusionSchemaError(
                f"{ctx}.p_hallucination and p_language_hallucination must be null for technical_error/format_violation"
            )
        if data["predicted_cause"] != expected_pred_cause:
            raise HallusionSchemaError(
                f"{ctx}.predicted_cause must be {expected_pred_cause!r} when flag is set"
            )
    else:
        if data["predicted_cause"] in {"technical_error", "format_violation"}:
            raise HallusionSchemaError(
                f"{ctx}.predicted_cause cannot be {data['predicted_cause']!r} when error flags are False"
            )
        if data["risk_band"] != "excluded" and p_hall is None:
            raise HallusionSchemaError(
                f"{ctx}.p_hallucination cannot be null when risk_band={data['risk_band']!r}"
            )

    _require_mapping(data["signals"], f"{ctx}.signals")
    _assert_finite_numbers(data["signals"], f"{ctx}.signals")
    findings = data["findings"]
    if not isinstance(findings, list):
        raise HallusionSchemaError(f"{ctx}.findings must be a list")
    for idx, finding in enumerate(findings):
        _validate_finding(finding, f"{ctx}.findings[{idx}]")

    return deepcopy(data)


def guard_distinct_paths(
    inputs: Sequence[Path | None],
    outputs: Sequence[Path | None],
) -> None:
    resolved_inputs = {Path(p).resolve() for p in inputs if p is not None}
    seen_outputs: set[Path] = set()
    for out in outputs:
        if out is None:
            continue
        res = Path(out).resolve()
        if res in resolved_inputs:
            raise ValueError(f"Output path must differ from input path: {out}")
        if res in seen_outputs:
            raise ValueError(f"Duplicate output path specified: {out}")
        seen_outputs.add(res)


def atomic_write_text(path: Path, text: str) -> Path:
    target = Path(path)
    if target.exists() and target.is_dir():
        raise HallusionSchemaError(f"Output path is an existing directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name[:80]}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_name = handle.name
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
        tmp_name = None
    except OSError as exc:
        raise HallusionSchemaError(f"Cannot write file {target}: {exc}") from exc
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    return target


def atomic_write_json(path: Path, payload: Any) -> Path:
    try:
        rendered = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    except (ValueError, TypeError) as exc:
        raise HallusionSchemaError(f"Cannot serialize JSON for {path}: {exc}") from exc
    return atomic_write_text(path, rendered)


def read_jsonl(
    path: Path,
    *,
    validator: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    target = Path(path)
    records: list[dict[str, Any]] = []
    try:
        handle = target.open("r", encoding="utf-8-sig")
    except OSError as exc:
        raise HallusionSchemaError(f"Cannot read JSONL file {target}: {exc}") from exc
    with handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise HallusionSchemaError(f"Invalid JSON at {target}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise HallusionSchemaError(f"Expected JSON object at {target}:{line_no}")
            records.append(validator(obj) if validator is not None else obj)
    return records


def write_jsonl(
    path: Path,
    records: Iterable[Mapping[str, Any]],
    *,
    validator: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
) -> Path:
    target = Path(path)
    if target.exists() and target.is_dir():
        raise HallusionSchemaError(f"Output path is an existing directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name[:80]}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_name = handle.name
            for rec in records:
                item = validator(rec) if validator is not None else dict(rec)
                handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
        tmp_name = None
    except HallusionSchemaError:
        raise
    except (OSError, ValueError, TypeError) as exc:
        raise HallusionSchemaError(f"Cannot write JSONL file {target}: {exc}") from exc
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    return target
