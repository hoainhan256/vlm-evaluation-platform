"""Contract E probability detector: Dev-only multinomial calibration for HallusionBench."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import argparse
import json
import math
from pathlib import Path
from typing import Any

from .auroc import (
    evaluate_binary_scores,
    find_recall_threshold,
    find_youden_threshold,
)
from .d1_invariance import d1_flags_by_sample
from .d2_sensitivity import compute_d2_signals
from .schemas import (
    HallusionSchemaError,
    atomic_write_json,
    guard_distinct_paths,
    read_jsonl,
    validate_contract_a_record,
    validate_contract_b_record,
    validate_contract_c_record,
    validate_contract_e_record,
    write_jsonl,
)
from .splits import SplitAssignment, canonical_group_id, load_splits_json
from .tier1 import analyze_record

MODEL_SCHEMA_VERSION = "1.0"
CLASSES = ("Correct", "LH", "VI", "Mix")
HALLUCINATION_CLASSES = ("LH", "VI", "Mix")
SINGLE_SAMPLE_FEATURES = (
    "conf_orig",
    "delta_p_gray",
    "delta_p_swap",
    "delta_margin_gray",
    "delta_margin_swap",
    "ocr_conflict_signal",
)
PAIRED_AUDIT_FEATURES = (*SINGLE_SAMPLE_FEATURES, "d1_invariant_flag")
L2_STRENGTH = 1.0
MIN_DEV_SAMPLES = 8
MIN_CLASS_SAMPLES = 2
MAX_ITERATIONS = 10000
NEWTON_MAX_ITERATIONS = 100
HESSIAN_JITTER = 1e-10
GRADIENT_TOLERANCE = 1e-8
LOW_RISK_MIN_RECALL = 0.90


class ProbabilityModelError(ValueError):
    """Raised when a probability model cannot be fit or loaded safely."""


class _SingularHessian(ProbabilityModelError):
    """Internal signal that a Newton step is unavailable and a fallback is required."""


class _NewtonFailure(ProbabilityModelError):
    """Internal signal that Newton could not converge or find a descent step."""


def _feature_names(detector_mode: str) -> tuple[str, ...]:
    if detector_mode == "single_sample":
        return SINGLE_SAMPLE_FEATURES
    if detector_mode == "paired_audit":
        return PAIRED_AUDIT_FEATURES
    raise ProbabilityModelError(f"Unsupported detector_mode: {detector_mode!r}")


def _record_key(record: Mapping[str, Any]) -> tuple[str, str]:
    try:
        return str(record["run_id"]), str(record["sample_id"])
    except KeyError as exc:
        raise ProbabilityModelError(f"Record is missing identity field: {exc}") from exc


def _index_records(
    records: Sequence[Mapping[str, Any]],
    *,
    allowed_keys: set[tuple[str, str]] | None = None,
    validator: Any = None,
    label: str,
) -> dict[tuple[str, str], Any]:
    indexed: dict[tuple[str, str], Any] = {}
    for record in records:
        key = _record_key(record)
        if allowed_keys is not None and key not in allowed_keys:
            continue
        if key in indexed:
            raise ProbabilityModelError(f"Duplicate {label} record: {key}")
        indexed[key] = validator(record) if validator is not None else record
    return indexed


def _d1_context(
    d1_results: Sequence[Mapping[str, Any]] | None,
    allowed_samples: set[str],
    run_id: str,
) -> tuple[dict[str, int | None], dict[str, dict[str, str]]]:
    if d1_results is None:
        return {}, {}
    filtered = []
    for result in d1_results:
        result_run_id = str(result.get("run_id") or "")
        if result_run_id != run_id:
            raise ProbabilityModelError(
                f"D1 result run_id {result_run_id!r} does not match Contract A run_id {run_id!r}"
            )
        if any(str(sample_id) in allowed_samples for sample_id in result["sample_ids"]):
            filtered.append(result)
    flags = d1_flags_by_sample(filtered)
    findings: dict[str, dict[str, str]] = {}
    for result in filtered:
        finding = result.get("finding")
        if not isinstance(finding, Mapping):
            continue
        for sample_id in result["sample_ids"]:
            if str(sample_id) in allowed_samples:
                findings[str(sample_id)] = dict(finding)
    return flags, findings


def _ocr_context(
    ocr_records: Sequence[Mapping[str, Any]] | None,
    allowed_samples: set[str],
    run_id: str,
) -> dict[str, Mapping[str, Any]]:
    if ocr_records is None:
        return {}
    indexed: dict[str, Mapping[str, Any]] = {}
    for record in ocr_records:
        record_run_id = str(record.get("run_id") or "")
        if record_run_id != run_id:
            raise ProbabilityModelError(
                f"OCR record run_id {record_run_id!r} does not match Contract A run_id {run_id!r}"
            )
        sample_id = str(record["sample_id"])
        if sample_id not in allowed_samples:
            continue
        if sample_id in indexed:
            raise ProbabilityModelError(f"Duplicate OCR record for sample_id {sample_id}")
        indexed[sample_id] = record
    return indexed


def _unavailable_d2(record: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "run_id": record["run_id"],
        "sample_id": record["sample_id"],
        "visual_input": record["visual_input"],
        "available": False,
        "unavailable_reasons": ["visual_input_out_of_scope"],
    }
    for field in (
        "conf_orig",
        "delta_p_gray",
        "delta_p_swap",
        "delta_margin_gray",
        "delta_margin_swap",
        "score_gray",
        "score_swap",
        "score_comb",
        "score_conf_weighted",
    ):
        result[field] = None
    return result


def _feature_context(
    record_a: Mapping[str, Any],
    record_b: Mapping[str, Any] | None,
    ocr_record: Mapping[str, Any] | None,
    d1_flag: int | None,
    *,
    detector_mode: str,
) -> dict[str, Any]:
    tier1 = analyze_record(record_a)
    if record_a["visual_input"] in {1, 2}:
        d2 = compute_d2_signals(record_a, record_b)
    else:
        d2 = _unavailable_d2(record_a)

    ocr_status = "not_run" if ocr_record is None else str(ocr_record.get("status", "uncertain"))
    ocr_signal = 0
    if ocr_record is not None and ocr_status == "evaluated":
        raw_signal = ocr_record.get("ocr_conflict_signal", 0)
        if raw_signal not in {-1, 0, 1}:
            raise ProbabilityModelError(
                f"Invalid OCR conflict signal for {record_a['sample_id']}: {raw_signal!r}"
            )
        ocr_signal = int(raw_signal)

    unavailable_reasons = list(d2["unavailable_reasons"])
    if ocr_status == "technical_error":
        unavailable_reasons.append("ocr_technical_error")
    d1_available = detector_mode != "paired_audit" or d1_flag is not None
    if not d1_available:
        unavailable_reasons.append("missing_d1_flag")

    features: dict[str, float | int | None] = {
        "conf_orig": d2["conf_orig"],
        "delta_p_gray": d2["delta_p_gray"],
        "delta_p_swap": d2["delta_p_swap"],
        "delta_margin_gray": d2["delta_margin_gray"],
        "delta_margin_swap": d2["delta_margin_swap"],
        "ocr_conflict_signal": ocr_signal,
    }
    if detector_mode == "paired_audit":
        features["d1_invariant_flag"] = d1_flag

    return {
        "tier1": tier1,
        "d2": d2,
        "ocr_status": ocr_status,
        "ocr_signal": ocr_signal,
        "ocr_finding": None if ocr_record is None else ocr_record.get("finding"),
        "d1_available": d1_available,
        "d1_flag": d1_flag,
        "features": features,
        "unavailable_reasons": unavailable_reasons,
        "available": tier1["eligible"] and d2["available"] and d1_available and ocr_status != "technical_error",
    }


def _softmax_probabilities(
    features: Sequence[float],
    model: Mapping[str, Any],
) -> list[float]:
    classes = model["classes"]
    weights = model["weights"]
    intercepts = model["intercepts"]
    logits: list[float] = []
    for class_index in range(len(classes)):
        logits.append(
            float(intercepts[class_index])
            + sum(float(weights[class_index][index]) * float(value) for index, value in enumerate(features))
        )
    maximum = max(logits)
    exponentials = [math.exp(value - maximum) for value in logits]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def _objective_and_gradient(
    matrix: Sequence[Sequence[float]],
    labels: Sequence[int],
    weights: Sequence[Sequence[float]],
    intercepts: Sequence[float],
) -> tuple[float, list[list[float]], list[float]]:
    sample_count = len(matrix)
    class_count = len(weights)
    feature_count = len(matrix[0])
    gradients = [[0.0] * feature_count for _ in range(class_count)]
    intercept_gradients = [0.0] * class_count
    negative_log_likelihood = 0.0
    for row, label in zip(matrix, labels):
        logits = [
            intercepts[class_index]
            + sum(weights[class_index][index] * row[index] for index in range(feature_count))
            for class_index in range(class_count)
        ]
        maximum = max(logits)
        exponentials = [math.exp(value - maximum) for value in logits]
        total = sum(exponentials)
        probabilities = [value / total for value in exponentials]
        negative_log_likelihood -= math.log(max(probabilities[label], 1e-300))
        for class_index in range(class_count):
            difference = probabilities[class_index] - (1.0 if class_index == label else 0.0)
            intercept_gradients[class_index] += difference
            for index in range(feature_count):
                gradients[class_index][index] += difference * row[index]

    loss = negative_log_likelihood / sample_count
    penalty = 0.0
    for class_index in range(class_count):
        for index in range(feature_count):
            penalty += weights[class_index][index] ** 2
            gradients[class_index][index] = (
                gradients[class_index][index] / sample_count
                + L2_STRENGTH * weights[class_index][index] / sample_count
            )
        intercept_gradients[class_index] /= sample_count
    loss += 0.5 * L2_STRENGTH * penalty / sample_count
    return loss, gradients, intercept_gradients


def _flatten_parameters(
    weights: Sequence[Sequence[float]],
    intercepts: Sequence[float],
) -> list[float]:
    flat = [value for row in weights for value in row]
    flat.extend(intercepts)
    return flat


def _unflatten_parameters(
    flat: Sequence[float],
    class_count: int,
    feature_count: int,
) -> tuple[list[list[float]], list[float]]:
    weights = [
        list(flat[class_index * feature_count : (class_index + 1) * feature_count])
        for class_index in range(class_count)
    ]
    intercepts = list(flat[class_count * feature_count :])
    return weights, intercepts


def _solve_linear_system(
    matrix: Sequence[Sequence[float]],
    rhs: Sequence[float],
) -> list[float]:
    """Solve a dense system by Gauss-Jordan elimination with partial pivoting."""
    size = len(rhs)
    augmented = [list(row) + [rhs[index]] for index, row in enumerate(matrix)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(augmented[row][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            raise _SingularHessian("Newton Hessian is singular")
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        for index in range(column, size + 1):
            augmented[column][index] /= pivot_value
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor == 0.0:
                continue
            for index in range(column, size + 1):
                augmented[row][index] -= factor * augmented[column][index]
    return [augmented[index][size] for index in range(size)]


def _newton_system(
    matrix: Sequence[Sequence[float]],
    labels: Sequence[int],
    weights: Sequence[Sequence[float]],
    intercepts: Sequence[float],
) -> tuple[float, list[float], list[list[float]]]:
    """Return the penalized loss, its gradient, and the exact Hessian."""
    sample_count = len(matrix)
    class_count = len(weights)
    feature_count = len(matrix[0])
    weight_size = class_count * feature_count
    size = weight_size + class_count
    gradient = [0.0] * size
    hessian = [[0.0] * size for _ in range(size)]
    negative_log_likelihood = 0.0
    for row, label in zip(matrix, labels):
        logits = [
            intercepts[class_index]
            + sum(weights[class_index][index] * row[index] for index in range(feature_count))
            for class_index in range(class_count)
        ]
        maximum = max(logits)
        exponentials = [math.exp(value - maximum) for value in logits]
        total = sum(exponentials)
        probabilities = [value / total for value in exponentials]
        negative_log_likelihood -= math.log(max(probabilities[label], 1e-300))
        for left in range(class_count):
            left_base = left * feature_count
            difference = probabilities[left] - (1.0 if left == label else 0.0)
            for index in range(feature_count):
                gradient[left_base + index] += difference * row[index]
            gradient[weight_size + left] += difference
            for right in range(class_count):
                curvature = probabilities[left] * (
                    (1.0 if left == right else 0.0) - probabilities[right]
                )
                right_base = right * feature_count
                for index in range(feature_count):
                    weighted = curvature * row[index]
                    for other in range(feature_count):
                        hessian[left_base + index][right_base + other] += weighted * row[other]
                    hessian[left_base + index][weight_size + right] += weighted
                for index in range(feature_count):
                    hessian[weight_size + left][right_base + index] += curvature * row[index]
                hessian[weight_size + left][weight_size + right] += curvature

    loss = negative_log_likelihood / sample_count
    penalty = 0.0
    for class_index in range(class_count):
        base = class_index * feature_count
        for index in range(feature_count):
            penalty += weights[class_index][index] ** 2
            gradient[base + index] = (
                gradient[base + index] / sample_count
                + L2_STRENGTH * weights[class_index][index] / sample_count
            )
    for class_index in range(class_count):
        gradient[weight_size + class_index] /= sample_count
    loss += 0.5 * L2_STRENGTH * penalty / sample_count

    for row in range(size):
        for column in range(row + 1):
            hessian[row][column] /= sample_count
            hessian[column][row] = hessian[row][column]
        hessian[row][row] += HESSIAN_JITTER
    for class_index in range(class_count):
        base = class_index * feature_count
        for index in range(feature_count):
            hessian[base + index][base + index] += L2_STRENGTH / sample_count
    return loss, gradient, hessian


def _newton_optimize(
    matrix: Sequence[Sequence[float]],
    labels: Sequence[int],
) -> tuple[list[list[float]], list[float], dict[str, Any]]:
    class_count = len(CLASSES)
    feature_count = len(matrix[0])
    weights = [[0.0] * feature_count for _ in range(class_count)]
    intercepts = [0.0] * class_count
    loss, gradient, hessian = _newton_system(matrix, labels, weights, intercepts)
    iterations = 0
    for iteration in range(1, NEWTON_MAX_ITERATIONS + 1):
        if max(abs(value) for value in gradient) <= GRADIENT_TOLERANCE:
            return weights, intercepts, {
                "name": "newton_irls",
                "max_iterations": NEWTON_MAX_ITERATIONS,
                "tolerance": GRADIENT_TOLERANCE,
                "iterations": iteration - 1,
                "converged": True,
                "final_loss": loss,
            }
        direction = _solve_linear_system(hessian, gradient)
        flat = _flatten_parameters(weights, intercepts)
        directional_derivative = sum(value * step for value, step in zip(gradient, direction))
        step = 1.0
        accepted = False
        for _ in range(40):
            candidate = [value - step * delta for value, delta in zip(flat, direction)]
            candidate_weights, candidate_intercepts = _unflatten_parameters(
                candidate, class_count, feature_count
            )
            candidate_loss, _, _ = _objective_and_gradient(
                matrix, labels, candidate_weights, candidate_intercepts
            )
            if (
                math.isfinite(candidate_loss)
                and candidate_loss <= loss - 1e-4 * step * directional_derivative
            ):
                weights = candidate_weights
                intercepts = candidate_intercepts
                accepted = True
                break
            step /= 2.0
        if not accepted:
            raise _NewtonFailure("Newton optimizer could not find a descent step")
        loss, gradient, hessian = _newton_system(matrix, labels, weights, intercepts)
        iterations = iteration
    raise _NewtonFailure(
        f"Newton optimizer did not converge within {NEWTON_MAX_ITERATIONS} iterations"
    )


def _gradient_descent_optimize(
    matrix: Sequence[Sequence[float]],
    labels: Sequence[int],
) -> tuple[list[list[float]], list[float], dict[str, Any]]:
    """Slow but dependency-free fallback used when the Newton Hessian is singular."""
    class_count = len(CLASSES)
    feature_count = len(matrix[0])
    weights = [[0.0] * feature_count for _ in range(class_count)]
    intercepts = [0.0] * class_count
    loss, gradients, intercept_gradients = _objective_and_gradient(
        matrix, labels, weights, intercepts
    )
    for iteration in range(1, MAX_ITERATIONS + 1):
        max_gradient = max(
            [abs(value) for row in gradients for value in row]
            + [abs(value) for value in intercept_gradients]
        )
        if max_gradient <= GRADIENT_TOLERANCE:
            return weights, intercepts, {
                "name": "full_batch_gradient_descent_backtracking",
                "max_iterations": MAX_ITERATIONS,
                "tolerance": GRADIENT_TOLERANCE,
                "iterations": iteration - 1,
                "converged": True,
                "final_loss": loss,
            }
        gradient_norm_squared = sum(value * value for row in gradients for value in row) + sum(
            value * value for value in intercept_gradients
        )
        step = 1.0
        accepted = False
        for _ in range(40):
            candidate_weights = [
                [weights[class_index][index] - step * gradients[class_index][index] for index in range(feature_count)]
                for class_index in range(class_count)
            ]
            candidate_intercepts = [
                intercepts[class_index] - step * intercept_gradients[class_index]
                for class_index in range(class_count)
            ]
            candidate_loss, candidate_gradients, candidate_intercept_gradients = (
                _objective_and_gradient(matrix, labels, candidate_weights, candidate_intercepts)
            )
            if (
                math.isfinite(candidate_loss)
                and candidate_loss
                <= loss - 1e-4 * step * gradient_norm_squared
            ):
                weights = candidate_weights
                intercepts = candidate_intercepts
                loss = candidate_loss
                gradients = candidate_gradients
                intercept_gradients = candidate_intercept_gradients
                accepted = True
                break
            step /= 2.0
        if not accepted:
            raise ProbabilityModelError("Multinomial optimizer could not find a descent step")
    raise ProbabilityModelError(
        f"Multinomial optimizer did not converge within {MAX_ITERATIONS} iterations"
    )


def _fit_multinomial(
    matrix: Sequence[Sequence[float]],
    labels: Sequence[int],
) -> tuple[list[list[float]], list[float], dict[str, Any]]:
    try:
        return _newton_optimize(matrix, labels)
    except (_SingularHessian, _NewtonFailure):
        return _gradient_descent_optimize(matrix, labels)


def _standardize(
    matrix: Sequence[Sequence[float]],
) -> tuple[list[list[float]], list[float], list[float]]:
    feature_count = len(matrix[0])
    means = [sum(row[index] for row in matrix) / len(matrix) for index in range(feature_count)]
    scales: list[float] = []
    for index in range(feature_count):
        variance = sum((row[index] - means[index]) ** 2 for row in matrix) / len(matrix)
        scale = math.sqrt(variance)
        scales.append(scale if scale > 1e-12 else 1.0)
    standardized = [
        [(row[index] - means[index]) / scales[index] for index in range(feature_count)]
        for row in matrix
    ]
    return standardized, means, scales


def _validate_model(model: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(model, Mapping):
        raise ProbabilityModelError("Probability model must be a JSON object")
    required = {
        "schema_version",
        "detector_id",
        "detector_mode",
        "target",
        "fit_split",
        "classes",
        "feature_names",
        "normalization",
        "weights",
        "intercepts",
        "l2",
        "optimizer",
        "training_counts",
        "thresholds",
    }
    missing = sorted(required - set(model))
    if missing:
        raise ProbabilityModelError(f"Probability model is missing field(s): {missing}")
    if model["schema_version"] != MODEL_SCHEMA_VERSION:
        raise ProbabilityModelError(f"Unsupported probability model schema: {model['schema_version']!r}")
    detector_mode = model["detector_mode"]
    feature_names = model["feature_names"]
    if tuple(feature_names) != _feature_names(detector_mode):
        raise ProbabilityModelError("Probability model feature_names do not match detector_mode")
    if tuple(model["classes"]) != CLASSES:
        raise ProbabilityModelError("Probability model classes must be Correct/LH/VI/Mix")
    if model["target"] != "cause" or model["fit_split"] != "dev":
        raise ProbabilityModelError("Probability model must target Contract C cause on Dev")
    if model["l2"] != L2_STRENGTH:
        raise ProbabilityModelError(f"Probability model L2 must equal {L2_STRENGTH}")
    feature_count = len(feature_names)
    weights = model["weights"]
    intercepts = model["intercepts"]
    if not isinstance(weights, (list, tuple)) or not isinstance(intercepts, (list, tuple)):
        raise ProbabilityModelError("Probability model weights and intercepts must be lists")
    if len(weights) != len(CLASSES) or len(intercepts) != len(CLASSES):
        raise ProbabilityModelError("Probability model class dimensions are invalid")
    if any(len(row) != feature_count for row in weights):
        raise ProbabilityModelError("Probability model weight dimensions are invalid")
    numeric_values = [value for row in weights for value in row] + list(intercepts)
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in numeric_values):
        raise ProbabilityModelError("Probability model weights must be numeric")
    if any(not math.isfinite(float(value)) for value in numeric_values):
        raise ProbabilityModelError("Probability model weights must be finite")
    normalization = model["normalization"]
    if not isinstance(normalization, Mapping) or not {"mean", "scale"} <= set(normalization):
        raise ProbabilityModelError(
            "Probability model normalization must contain mean and scale"
        )
    if len(normalization["mean"]) != feature_count or len(normalization["scale"]) != feature_count:
        raise ProbabilityModelError("Probability model normalization dimensions are invalid")
    thresholds = model["thresholds"]
    if not isinstance(thresholds, Mapping) or not {"low", "high"} <= set(thresholds):
        raise ProbabilityModelError("Probability model thresholds must contain low and high")
    low_threshold = thresholds["low"]
    high_threshold = thresholds["high"]
    if (
        isinstance(low_threshold, bool)
        or isinstance(high_threshold, bool)
        or not isinstance(low_threshold, (int, float))
        or not isinstance(high_threshold, (int, float))
    ):
        raise ProbabilityModelError("Probability model thresholds must be numeric")
    if not 0.0 <= float(low_threshold) <= float(high_threshold) <= 1.0:
        raise ProbabilityModelError("Probability model thresholds are invalid")
    return dict(model)


def _assert_groups_do_not_span_splits(
    rows: Sequence[Mapping[str, Any]],
    split_of: Any,
    *,
    label: str,
) -> None:
    """Refuse to fit or evaluate when one canonical group covers both Dev and Test."""
    group_splits: dict[str, str] = {}
    for row in rows:
        split = split_of(row)
        if split is None:
            continue
        group_id = row.get("group_id")
        if not isinstance(group_id, str) or not group_id.strip():
            try:
                group_id = canonical_group_id(row)
            except ValueError:
                # The row carries no verifiable group identity, so it cannot be
                # checked for split leakage; skip it instead of failing the run.
                continue
        previous = group_splits.setdefault(group_id, split)
        if previous != split:
            raise ProbabilityModelError(
                f"Group {group_id!r} spans both Dev and Test splits; "
                "refusing to continue on a leaky split"
            )


def fit_prob_detector(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    records_c: Sequence[Mapping[str, Any]],
    split_assignment: SplitAssignment,
    *,
    detector_mode: str = "single_sample",
    ocr_records: Sequence[Mapping[str, Any]] | None = None,
    d1_results: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fit one L2 multinomial model using complete Dev rows and Contract C ``cause`` only."""
    feature_names = _feature_names(detector_mode)
    _assert_groups_do_not_span_splits(
        records_a,
        lambda row: split_assignment.split_for_sample(str(row["sample_id"])),
        label="Contract A sample",
    )
    dev_records_a: list[dict[str, Any]] = []
    for record in records_a:
        sample_id = str(record["sample_id"])
        if split_assignment.split_for_sample(sample_id) == "dev":
            dev_records_a.append(validate_contract_a_record(record))
    if not dev_records_a:
        raise ProbabilityModelError("No Dev Contract A rows are available for fitting")
    run_ids = {record["run_id"] for record in dev_records_a}
    if len(run_ids) != 1:
        raise ProbabilityModelError("Probability fitting requires exactly one baseline run")
    run_id = next(iter(run_ids))
    dev_keys = {(record["run_id"], record["sample_id"]) for record in dev_records_a}
    if len(dev_keys) != len(dev_records_a):
        raise ProbabilityModelError("Duplicate Dev Contract A sample in probability fitting")

    perturb = _index_records(
        records_b,
        allowed_keys=dev_keys,
        validator=validate_contract_b_record,
        label="Contract B",
    )
    causes = _index_records(
        records_c,
        allowed_keys=dev_keys,
        validator=validate_contract_c_record,
        label="Contract C",
    )
    dev_samples = {record["sample_id"] for record in dev_records_a}
    ocr_by_sample = _ocr_context(ocr_records, dev_samples, run_id)
    d1_flags, _d1_findings = _d1_context(d1_results, dev_samples, run_id)

    matrix: list[list[float]] = []
    labels: list[int] = []
    excluded: Counter[str] = Counter()
    for record_a in dev_records_a:
        key = (record_a["run_id"], record_a["sample_id"])
        cause_record = causes.get(key)
        if cause_record is None:
            excluded["missing_cause_label"] += 1
            continue
        if cause_record["is_technical_error"]:
            excluded["technical_error"] += 1
            continue
        if cause_record["is_format_violation"]:
            excluded["format_violation"] += 1
            continue
        if cause_record["data_quality_flag"] is not None:
            excluded["dataset_issue"] += 1
            continue
        if cause_record["incomplete_control_pair"]:
            excluded["incomplete_control_pair"] += 1
            continue
        cause = cause_record["cause"]
        if cause not in CLASSES:
            excluded["unsupported_cause"] += 1
            continue
        context = _feature_context(
            record_a,
            perturb.get(key),
            ocr_by_sample.get(record_a["sample_id"]),
            d1_flags.get(record_a["sample_id"]),
            detector_mode=detector_mode,
        )
        if not context["available"]:
            excluded["unavailable_signal"] += 1
            continue
        values = [context["features"][name] for name in feature_names]
        if any(value is None for value in values):
            excluded["unavailable_signal"] += 1
            continue
        matrix.append([float(value) for value in values])
        labels.append(CLASSES.index(cause))

    if len(matrix) < MIN_DEV_SAMPLES:
        raise ProbabilityModelError(
            f"Probability fitting requires at least {MIN_DEV_SAMPLES} complete Dev samples; got {len(matrix)}"
        )
    class_counts = Counter(CLASSES[label] for label in labels)
    missing_or_small = [
        cause for cause in CLASSES if class_counts.get(cause, 0) < MIN_CLASS_SAMPLES
    ]
    if missing_or_small:
        raise ProbabilityModelError(
            f"Probability fitting requires at least {MIN_CLASS_SAMPLES} Dev samples per class; "
            f"insufficient classes: {missing_or_small}; "
            f"per_class={dict(sorted(class_counts.items()))}; "
            "collect more Dev samples for these causes before fitting."
        )

    standardized, means, scales = _standardize(matrix)
    weights, intercepts, optimizer = _fit_multinomial(standardized, labels)
    model: dict[str, Any] = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "detector_id": f"hb-prob-{detector_mode}-v1",
        "detector_mode": detector_mode,
        "target": "cause",
        "fit_split": "dev",
        "classes": list(CLASSES),
        "feature_names": list(feature_names),
        "normalization": {"mean": means, "scale": scales},
        "weights": weights,
        "intercepts": intercepts,
        "l2": L2_STRENGTH,
        "optimizer": optimizer,
        "training_counts": {
            "total": len(matrix),
            "per_class": {cause: class_counts[cause] for cause in CLASSES},
            "excluded": dict(sorted(excluded.items())),
        },
        "thresholds": {},
    }
    dev_probabilities = [
        _softmax_probabilities(
            [
                (row[index] - means[index]) / scales[index]
                for index in range(len(feature_names))
            ],
            model,
        )
        for row in matrix
    ]
    hallucination_scores = [
        sum(probabilities[index] for index, cause in enumerate(CLASSES) if cause != "Correct")
        for probabilities in dev_probabilities
    ]
    hallucination_labels = [0 if CLASSES[label] == "Correct" else 1 for label in labels]
    high = find_youden_threshold(hallucination_labels, hallucination_scores)
    low = find_recall_threshold(
        hallucination_labels,
        hallucination_scores,
        minimum_recall=LOW_RISK_MIN_RECALL,
    )
    if high["threshold"] is None or low["threshold"] is None:
        raise ProbabilityModelError("Unable to derive Dev probability thresholds")
    low_threshold = min(float(low["threshold"]), float(high["threshold"]))
    low_diagnostics = dict(low)
    low_diagnostics["clamped_to_high"] = low_threshold != float(low["threshold"])
    model["thresholds"] = {
        "high": float(high["threshold"]),
        "low": low_threshold,
        "high_diagnostics": high,
        "low_diagnostics": low_diagnostics,
    }
    return _validate_model(model)


def _finding(
    detector_id: str,
    claim: str,
    verdict: str,
    evidence: str,
) -> dict[str, str]:
    return {
        "detector_id": detector_id,
        "claim": claim,
        "verdict": verdict,
        "evidence": evidence,
    }


def _excluded_prediction(
    record_a: Mapping[str, Any],
    *,
    split: str,
    detector_mode: str,
    detector_id: str,
    tier1: Mapping[str, Any],
    signals: Mapping[str, Any],
    is_technical_error: bool,
    is_format_violation: bool,
    reasons: Sequence[str],
    extra_findings: Sequence[Mapping[str, str]] = (),
) -> dict[str, Any]:
    if is_technical_error:
        predicted_cause = "technical_error"
    elif is_format_violation:
        predicted_cause = "format_violation"
    else:
        predicted_cause = "uncertain"
    findings = list(extra_findings)
    findings.append(
        _finding(
            detector_id,
            f"Sample excluded from hallucination probability ({predicted_cause}).",
            "uncertain",
            "reasons={}".format(",".join(reasons) or "unspecified"),
        )
    )
    return validate_contract_e_record(
        {
            "run_id": record_a["run_id"],
            "sample_id": record_a["sample_id"],
            "group_id": record_a.get("group_id"),
            "set_id": record_a["set_id"],
            "split": split,
            "detector_mode": detector_mode,
            "is_technical_error": is_technical_error,
            "is_format_violation": is_format_violation,
            "data_quality_flag": tier1["data_quality_flag"],
            "p_hallucination": None,
            "p_language_hallucination": None,
            "predicted_cause": predicted_cause,
            "risk_band": "excluded",
            "verdict": "uncertain",
            "signals": dict(signals),
            "findings": findings,
        }
    )


def predict_prob_detector(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    model: Mapping[str, Any],
    split_assignment: SplitAssignment,
    *,
    ocr_records: Sequence[Mapping[str, Any]] | None = None,
    d1_results: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Predict Contract E with a fixed model; this API intentionally accepts no Contract C."""
    validated_model = _validate_model(model)
    detector_mode = validated_model["detector_mode"]
    detector_id = validated_model["detector_id"]
    feature_names = validated_model["feature_names"]

    validated_a = [validate_contract_a_record(record) for record in records_a]
    keys = [(record["run_id"], record["sample_id"]) for record in validated_a]
    if len(set(keys)) != len(keys):
        raise ProbabilityModelError("Duplicate Contract A sample in probability prediction")
    run_ids = {record["run_id"] for record in validated_a}
    if len(run_ids) != 1:
        raise ProbabilityModelError("Probability prediction requires exactly one baseline run")
    run_id = next(iter(run_ids))
    perturb = _index_records(
        records_b,
        validator=validate_contract_b_record,
        label="Contract B",
    )
    samples = {record["sample_id"] for record in validated_a}
    ocr_by_sample = _ocr_context(ocr_records, samples, run_id)
    d1_flags, d1_findings = _d1_context(d1_results, samples, run_id)

    predictions: list[dict[str, Any]] = []
    for record_a in validated_a:
        key = (record_a["run_id"], record_a["sample_id"])
        split = split_assignment.split_for_sample(record_a["sample_id"])
        if split is None:
            raise ProbabilityModelError(
                f"Missing split assignment for sample_id {record_a['sample_id']}"
            )
        context = _feature_context(
            record_a,
            perturb.get(key),
            ocr_by_sample.get(record_a["sample_id"]),
            d1_flags.get(record_a["sample_id"]),
            detector_mode=detector_mode,
        )
        tier1 = context["tier1"]
        signals: dict[str, Any] = {
            **context["features"],
            "d2_available": context["d2"]["available"],
            "unavailable_reasons": list(context["unavailable_reasons"]),
            "ocr_status": context["ocr_status"],
        }
        if detector_mode == "paired_audit":
            signals["d1_available"] = context["d1_available"]

        extra_findings: list[dict[str, str]] = []
        if detector_mode == "paired_audit" and record_a["sample_id"] in d1_findings:
            extra_findings.append(d1_findings[record_a["sample_id"]])
        if isinstance(context["ocr_finding"], Mapping):
            extra_findings.append(dict(context["ocr_finding"]))

        is_technical_error = tier1["is_technical_error"] or context["ocr_status"] == "technical_error"
        # Contract E forbids both error flags at once, so technical wins.
        is_format_violation = tier1["is_format_violation"] and not is_technical_error
        if is_technical_error or is_format_violation or tier1["is_dataset_issue"]:
            reasons = list(tier1["exclusion_reasons"])
            if context["ocr_status"] == "technical_error":
                reasons.append("ocr_technical_error")
            predictions.append(
                _excluded_prediction(
                    record_a,
                    split=split,
                    detector_mode=detector_mode,
                    detector_id=detector_id,
                    tier1=tier1,
                    signals=signals,
                    is_technical_error=is_technical_error,
                    is_format_violation=is_format_violation,
                    reasons=reasons,
                    extra_findings=extra_findings,
                )
            )
            continue
        if not context["available"]:
            predictions.append(
                _excluded_prediction(
                    record_a,
                    split=split,
                    detector_mode=detector_mode,
                    detector_id=detector_id,
                    tier1=tier1,
                    signals=signals,
                    is_technical_error=False,
                    is_format_violation=False,
                    reasons=context["unavailable_reasons"],
                    extra_findings=extra_findings,
                )
            )
            continue

        values = [context["features"][name] for name in feature_names]
        standardized = [
            (float(value) - validated_model["normalization"]["mean"][index])
            / validated_model["normalization"]["scale"][index]
            for index, value in enumerate(values)
        ]
        probabilities = _softmax_probabilities(standardized, validated_model)
        class_probabilities = {
            cause: round(probabilities[index], 10)
            for index, cause in enumerate(validated_model["classes"])
        }
        p_hallucination = round(
            sum(probabilities[index] for index, cause in enumerate(CLASSES) if cause != "Correct"),
            10,
        )
        p_language = round(probabilities[CLASSES.index("LH")], 10)
        p_language_inclusive = round(
            probabilities[CLASSES.index("LH")] + probabilities[CLASSES.index("Mix")],
            10,
        )
        high_threshold = validated_model["thresholds"]["high"]
        low_threshold = validated_model["thresholds"]["low"]
        if p_hallucination >= high_threshold:
            risk_band = "high"
            verdict = "contradicted"
            best_hallucination = max(
                HALLUCINATION_CLASSES,
                key=lambda cause: probabilities[CLASSES.index(cause)],
            )
            if probabilities[CLASSES.index(best_hallucination)] >= probabilities[
                CLASSES.index("Correct")
            ]:
                predicted_cause = best_hallucination
                cause_attribution = "attributed"
            else:
                # The risk band is probability-driven, but the model's own top class is
                # still Correct, so no hallucination cause may be attributed.
                predicted_cause = "uncertain"
                cause_attribution = "ambiguous"
        elif p_hallucination < low_threshold:
            risk_band = "low"
            predicted_cause = "Correct"
            verdict = "supported"
            cause_attribution = "attributed"
        else:
            risk_band = "medium"
            predicted_cause = "uncertain"
            verdict = "uncertain"
            cause_attribution = "not_attributed"

        signals.update(
            {
                "class_probabilities": class_probabilities,
                "p_language_hallucination_inclusive": p_language_inclusive,
                "cause_attribution": cause_attribution,
            }
        )
        findings = list(extra_findings)
        findings.append(
            _finding(
                detector_id,
                f"Estimated hallucination risk={risk_band} (p={p_hallucination:.4f}).",
                verdict,
                "p_hallucination={:.4f}; p_language_hallucination={:.4f}; mode={}".format(
                    p_hallucination,
                    p_language,
                    detector_mode,
                ),
            )
        )
        predictions.append(
            validate_contract_e_record(
                {
                    "run_id": record_a["run_id"],
                    "sample_id": record_a["sample_id"],
                    "group_id": record_a.get("group_id"),
                    "set_id": record_a["set_id"],
                    "split": split,
                    "detector_mode": detector_mode,
                    "is_technical_error": False,
                    "is_format_violation": False,
                    "data_quality_flag": tier1["data_quality_flag"],
                    "p_hallucination": p_hallucination,
                    "p_language_hallucination": p_language,
                    "predicted_cause": predicted_cause,
                    "risk_band": risk_band,
                    "verdict": verdict,
                    "signals": signals,
                    "findings": findings,
                }
            )
        )
    return predictions


def evaluate_prob_detector(
    predictions: Sequence[Mapping[str, Any]],
    records_c: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate frozen Contract E predictions on locked Test rows using Contract C causes."""
    causes: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records_c:
        validated = validate_contract_c_record(record)
        key = (validated["run_id"], validated["sample_id"])
        if key in causes:
            raise ProbabilityModelError(
                f"Duplicate Contract C sample in probability evaluation: {key}"
            )
        causes[key] = validated

    validated_predictions = [validate_contract_e_record(item) for item in predictions]
    _assert_groups_do_not_span_splits(
        validated_predictions,
        lambda row: row.get("split"),
        label="Contract E prediction",
    )
    test_predictions = [item for item in validated_predictions if item["split"] == "test"]
    excluded_counts: Counter[str] = Counter()
    scored: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for prediction in test_predictions:
        cause = causes.get((prediction.get("run_id"), prediction["sample_id"]))
        if cause is None:
            excluded_counts["missing_cause_label"] += 1
            continue
        exclusion_reason: str | None = None
        if prediction["is_technical_error"] or cause["is_technical_error"]:
            exclusion_reason = "technical_error"
        elif prediction["is_format_violation"] or cause["is_format_violation"]:
            exclusion_reason = "format_violation"
        elif (
            prediction["data_quality_flag"] is not None
            or cause["data_quality_flag"] is not None
        ):
            exclusion_reason = "dataset_issue"
        elif cause["incomplete_control_pair"]:
            exclusion_reason = "incomplete_control_pair"
        elif cause["cause"] not in CLASSES:
            exclusion_reason = "unsupported_cause"
        elif prediction["risk_band"] == "excluded":
            exclusion_reason = "missing_evidence"
        if exclusion_reason is not None:
            excluded_counts[exclusion_reason] += 1
            continue
        scored.append((prediction, cause))

    labels_hallucination = [int(cause["cause"] != "Correct") for _prediction, cause in scored]
    labels_strict = [int(cause["cause"] == "LH") for _prediction, cause in scored]
    labels_inclusive = [int(cause["cause"] in {"LH", "Mix"}) for _prediction, cause in scored]
    p_hallucination = [float(prediction["p_hallucination"]) for prediction, _cause in scored]
    p_language = [float(prediction["p_language_hallucination"]) for prediction, _cause in scored]
    p_language_inclusive: list[float] = []
    inclusive_fallbacks = 0
    for prediction, _cause in scored:
        signals = prediction.get("signals") or {}
        inclusive_value = signals.get("p_language_hallucination_inclusive")
        if inclusive_value is None:
            inclusive_fallbacks += 1
            inclusive_value = prediction["p_language_hallucination"]
        p_language_inclusive.append(float(inclusive_value))
    cause_counts = Counter(cause["cause"] for _prediction, cause in scored)
    predicted_counts = Counter(prediction["predicted_cause"] for prediction, _cause in scored)
    return {
        "split": "test",
        "counts": {
            "total": len(test_predictions),
            "scored": len(scored),
            "excluded": len(test_predictions) - len(scored),
        },
        "excluded_counts": dict(sorted(excluded_counts.items())),
        "inclusive_signal_fallbacks": inclusive_fallbacks,
        "cause_counts": {cause: cause_counts.get(cause, 0) for cause in CLASSES},
        "predicted_cause_counts": dict(sorted(predicted_counts.items())),
        "p_hallucination": evaluate_binary_scores(labels_hallucination, p_hallucination),
        "p_language_hallucination_strict": evaluate_binary_scores(labels_strict, p_language),
        "p_language_hallucination_inclusive": evaluate_binary_scores(
            labels_inclusive,
            p_language_inclusive,
        ),
    }


def save_probability_model(model: Mapping[str, Any], path: Path) -> Path:
    """Atomically persist a validated probability model as strict JSON."""
    return atomic_write_json(Path(path), _validate_model(model))


def load_probability_model(path: Path) -> dict[str, Any]:
    """Load and validate a persisted probability model."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ProbabilityModelError(f"Cannot load probability model {path}: {exc}") from exc
    return _validate_model(payload)


def _optional_jsonl(path: Path | None) -> list[dict[str, Any]] | None:
    return None if path is None else read_jsonl(path)


def main(argv: Sequence[str] | None = None) -> None:
    """Fit, predict, or evaluate the HallusionBench probability detector."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    fit_parser = subparsers.add_parser("fit")
    fit_parser.add_argument("--baseline", type=Path, required=True)
    fit_parser.add_argument("--perturb", type=Path, required=True)
    fit_parser.add_argument("--causes", type=Path, required=True)
    fit_parser.add_argument("--splits", type=Path, required=True)
    fit_parser.add_argument("--mode", choices=("single_sample", "paired_audit"), required=True)
    fit_parser.add_argument("--ocr", type=Path)
    fit_parser.add_argument("--d1", type=Path)
    fit_parser.add_argument("--output-model", type=Path, required=True)

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--baseline", type=Path, required=True)
    predict_parser.add_argument("--perturb", type=Path, required=True)
    predict_parser.add_argument("--splits", type=Path, required=True)
    predict_parser.add_argument("--model", type=Path, required=True)
    predict_parser.add_argument("--ocr", type=Path)
    predict_parser.add_argument("--d1", type=Path)
    predict_parser.add_argument("--output", type=Path, required=True)

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--predictions", type=Path, required=True)
    evaluate_parser.add_argument("--causes", type=Path, required=True)
    evaluate_parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "fit":
            guard_distinct_paths(
                [args.baseline, args.perturb, args.causes, args.splits, args.ocr, args.d1],
                [args.output_model],
            )
            model = fit_prob_detector(
                read_jsonl(args.baseline),
                read_jsonl(args.perturb),
                read_jsonl(args.causes),
                load_splits_json(args.splits),
                detector_mode=args.mode,
                ocr_records=_optional_jsonl(args.ocr),
                d1_results=_optional_jsonl(args.d1),
            )
            save_probability_model(model, args.output_model)
        elif args.command == "predict":
            guard_distinct_paths(
                [args.baseline, args.perturb, args.splits, args.model, args.ocr, args.d1],
                [args.output],
            )
            predictions = predict_prob_detector(
                read_jsonl(args.baseline),
                read_jsonl(args.perturb),
                load_probability_model(args.model),
                load_splits_json(args.splits),
                ocr_records=_optional_jsonl(args.ocr),
                d1_results=_optional_jsonl(args.d1),
            )
            write_jsonl(args.output, predictions, validator=validate_contract_e_record)
        else:
            guard_distinct_paths(
                [args.predictions, args.causes],
                [args.output],
            )
            report = evaluate_prob_detector(
                read_jsonl(args.predictions),
                read_jsonl(args.causes),
            )
            atomic_write_json(args.output, report)
    except (HallusionSchemaError, ProbabilityModelError, OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
