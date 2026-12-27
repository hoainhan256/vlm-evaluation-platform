"""Read-only audit for already judge-scored MMHal-Bench run bundles."""

from __future__ import annotations

from dataclasses import dataclass
import math
from hashlib import sha256
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, Mapping

from .bundles import build_evaluated_bundle, count_metric, make_sample, ratio_metric, update_run_bundle_evaluations
from .core import EvaluationError

MMHAL_SCORE_PROTOCOL = "mmhal-saved-source-gpt6-score-v1"
MMHAL_WEB_PROTOCOL = "mmhal-gpt6-chat-import-v1"
MMHAL_API_JUDGE_PROTOCOL = "mmhal-api-judge-v1"
MMHAL_LOCAL_JUDGE_PROTOCOL = "mmhal-local-judge-v1"


@dataclass(frozen=True, slots=True)
class MMHalAudit:
    sample_count: int
    scored_count: int
    score_total: float
    average_score: float | None
    below_threshold_count: int
    issues: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.issues

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "scored_count": self.scored_count,
            "score_total": self.score_total,
            "average_score": self.average_score,
            "below_threshold_count": self.below_threshold_count,
            "issues": list(self.issues),
            "ok": self.ok,
        }


def audit_mmhal_bundle(
    bundle: Mapping[str, Any],
    *,
    expected_sample_count: int | None = None,
    expected_score_total: float | None = None,
    expected_below_threshold: int | None = None,
    threshold: float = 3,
    tolerance: float = 1e-6,
    check_benchmark: bool = True,
) -> MMHalAudit:
    """Recompute summary statistics from saved per-sample judge scores; never edits bundle."""
    if not isinstance(bundle, Mapping):
        raise ValueError("Run bundle must be an object")
    dataset = bundle.get("dataset")
    if not isinstance(dataset, Mapping) or not isinstance(dataset.get("id"), str) or dataset["id"].lower() != "mmhal":
        raise ValueError("Run bundle dataset.id must be 'mmhal'")
    samples = bundle.get("samples")
    if not isinstance(samples, list):
        raise ValueError("Run bundle samples must be a list")
    issues: list[str] = []
    ids: set[str] = set()
    scores: list[float] = []
    for index, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            raise ValueError(f"samples[{index}] must be an object")
        sid = sample.get("sample_id")
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError(f"samples[{index}].sample_id must be non-empty")
        if sid in ids:
            issues.append(f"duplicate sample_id: {sid}")
        ids.add(sid)
        evaluation = sample.get("evaluation")
        if evaluation is None:
            if sample.get("status") == "completed":
                issues.append(f"completed sample has no saved evaluation: {sid}")
            continue
        if not isinstance(evaluation, Mapping) or not isinstance(evaluation.get("result"), Mapping):
            issues.append(f"malformed evaluation: {sid}")
            continue
        result = evaluation["result"]
        score = result.get("score")
        maximum = result.get("maximum", 6)
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
            issues.append(f"invalid score: {sid}")
            continue
        if isinstance(maximum, bool) or not isinstance(maximum, (int, float)) or not math.isfinite(maximum) or maximum != 6:
            issues.append(f"invalid MMHal maximum (expected 6): {sid}")
            continue
        if not 0 <= score <= maximum:
            issues.append(f"score outside 0..6: {sid}={score}")
            continue
        scores.append(float(score))

    total = sum(scores)
    average = total / len(scores) if scores else None
    below = sum(score < threshold for score in scores)
    if expected_sample_count is not None and len(samples) != expected_sample_count:
        issues.append(f"sample count {len(samples)} != expected {expected_sample_count}")
    if expected_score_total is not None and not math.isclose(total, expected_score_total, abs_tol=tolerance):
        issues.append(f"score total {total:g} != expected {expected_score_total:g}")
    if expected_below_threshold is not None and below != expected_below_threshold:
        issues.append(f"below-threshold count {below} != expected {expected_below_threshold}")

    benchmark = bundle.get("benchmark")
    if check_benchmark and isinstance(benchmark, Mapping):
        if benchmark.get("evaluated_samples") != len(scores):
            issues.append(f"benchmark.evaluated_samples {benchmark.get('evaluated_samples')!r} != recomputed {len(scores)}")
        metrics = benchmark.get("metrics", [])
        if not isinstance(metrics, list):
            issues.append("benchmark.metrics must be a list")
        else:
            by_key = {m.get("key"): m.get("value") for m in metrics if isinstance(m, Mapping)}
            for key, actual in (("average_score", average), ("score_total", total)):
                if key not in by_key or actual is None:
                    continue
                stored_value = by_key[key]
                if (
                    isinstance(stored_value, bool)
                    or not isinstance(stored_value, (int, float))
                    or not math.isfinite(stored_value)
                    or not math.isclose(float(stored_value), actual, abs_tol=tolerance)
                ):
                    issues.append(f"benchmark.{key} does not match sample scores")
            below_metric = "below_threshold" if "below_threshold" in by_key else "hallucination_rate"
            if below_metric in by_key:
                stored = by_key[below_metric]
                expected = below / len(scores) if len(scores) else 0
                if isinstance(stored, bool) or not isinstance(stored, (int, float)):
                    issues.append(f"benchmark.{below_metric} must be numeric")
                elif not (
                    math.isclose(float(stored), expected, abs_tol=tolerance)
                    or math.isclose(float(stored), below, abs_tol=tolerance)
                ):
                    issues.append(f"benchmark.{below_metric} matches neither the count nor ratio of sample scores")
            if "below_threshold_count" in by_key and by_key["below_threshold_count"] != below:
                issues.append("benchmark.below_threshold_count does not match sample scores")
    return MMHalAudit(len(samples), len(scores), total, average, below, tuple(issues))


def score_mmhal_saved_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Import/audit persisted MMHal judge scores without judging the free-text responses again."""
    seen: set[str] = set()
    samples: list[dict[str, Any]] = []
    scores: list[tuple[str, float, str | None]] = []
    types: dict[str, list[float]] = defaultdict(list)
    for index, row in enumerate(rows):
        sid = row.get("sample_id")
        if not isinstance(sid, str) or not sid.strip():
            raise EvaluationError(f"MMHal row {index} has no sample_id")
        if sid in seen:
            raise EvaluationError(f"Duplicate sample_id in MMHal rows: {sid}")
        seen.add(sid)
        answer = row.get("model_answer", row.get("response"))
        reference = row.get("reference", row.get("gt_answer", row.get("ground_truth_answer")))
        score = row.get("source_score", row.get("score"))
        if isinstance(score, str) and score.strip():
            try:
                score = float(score.strip())
            except ValueError:
                pass
        if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 6 or not float(score).is_integer():
            raise EvaluationError(f"Invalid saved MMHal score for {sid}: {score!r}")
        if not isinstance(answer, str) or not answer.strip():
            raise EvaluationError(f"MMHal model response is missing for scored sample {sid}")
        if not isinstance(reference, str) or not reference.strip():
            raise EvaluationError(f"MMHal reference is missing for {sid}")
        question = row.get("question")
        if not isinstance(question, str) or not question.strip():
            raise EvaluationError(f"MMHal question is missing for {sid}")
        score_value = float(score)
        expected_below = row.get("source_score_below3")
        if expected_below not in (None, ""):
            expected_below_bool = str(expected_below).strip().lower() in {"true", "1", "yes"}
            if expected_below_bool != (score_value < 3):
                raise EvaluationError(f"Saved below-3 indicator disagrees with score for {sid}")
        source_judge = str(row.get("source_judge") or row.get("judge") or "unknown")
        method = str(row.get("source_judge_method") or row.get("evaluator_method") or "saved judge result")
        result = {
            "score": score_value,
            "maximum": 6,
            "below_threshold": score_value < 3,
            "score_source": "saved_source_score",
            "judge": source_judge,
            "judge_method": method,
        }
        if row.get("source_judge_explanation"):
            result["judge_explanation"] = row["source_judge_explanation"]
        metadata = {
            key: row[key]
            for key in (
                "index", "question_type", "question_topic", "image_file", "image_name",
                "source_judge", "source_judge_attribution", "source_judge_method",
                "review_label", "review_subtype", "numeric_score_unchanged",
            )
            if row.get(key) not in (None, "")
        }
        samples.append(make_sample(
            sample_id=sid,
            question=question.strip(),
            image_ref=row.get("image_ref", row.get("image_file", row.get("image_name"))),
            reference=reference.strip(),
            metadata=metadata,
            response=answer,
            status="completed",
            evaluation={"protocol": method, "result": result},
        ))
        qtype = str(row.get("question_type") or "unknown")
        types[qtype].append(score_value)
        scores.append((sid, score_value, qtype))
    count = len(scores)
    total = sum(score for _, score, _ in scores)
    below = sum(score < 3 for _, score, _ in scores)
    summary = {
        "count": count,
        "score_total": total,
        "average_score": total / count if count else None,
        "below_threshold_count": below,
        "hallucination_rate": below / count if count else 0.0,
        "by_question_type": {
            name: {
                "count": len(values),
                "average_score": sum(values) / len(values),
                "below_threshold_count": sum(score < 3 for score in values),
                "hallucination_rate": sum(score < 3 for score in values) / len(values),
            }
            for name, values in sorted(types.items())
        },
    }
    return samples, summary


def mmhal_bundle_metrics(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {"key": "score_total", "label": "Total judge score", "value": summary["score_total"], "unit": "score", "maximum": summary["count"] * 6},
        {"key": "average_score", "label": "Average judge score", "value": summary["average_score"], "unit": "score", "maximum": 6},
        count_metric("below_threshold_count", "Scores below 3", summary["below_threshold_count"]),
        ratio_metric("hallucination_rate", "Share of scores below 3", summary["hallucination_rate"]),
    ]


def apply_mmhal_judge_scores(
    bundle: Mapping[str, Any],
    submission: Mapping[str, Any],
    *,
    source_bytes: bytes,
    protocol: str = MMHAL_WEB_PROTOCOL,
    score_source: str = "imported_chat_judge",
    expected_judge: str | None = None,
) -> dict[str, Any]:
    """Apply validated per-sample MMHal 0-6 judge scores to a copy of the exact worker output."""
    samples = bundle.get("samples", [])
    hub_mmhal = bool(samples) and all(sample.get("metadata", {}).get("hub_protocol") == "mmhal" for sample in samples)
    if (bundle.get("dataset", {}).get("id") != "mmhal" and not hub_mmhal) or bundle.get("source") != "worker":
        raise EvaluationError("Yêu cầu một lượt suy luận MMHal từ worker.")
    if not isinstance(submission, Mapping) or set(submission) != {"run_id", "run_fingerprint", "judge", "scores"}:
        raise EvaluationError("JSON phải có run_id, run_fingerprint, judge và scores.")
    if submission["run_id"] != bundle["run_id"] or submission["run_fingerprint"] != sha256(source_bytes).hexdigest():
        raise EvaluationError("Kết quả chấm thuộc một lượt hoặc phiên bản suy luận khác.")
    judge_name = submission["judge"]
    if not isinstance(judge_name, str) or not judge_name.strip():
        raise EvaluationError("Thiếu tên mô hình giám khảo (judge).")
    if expected_judge is not None and judge_name != expected_judge:
        raise EvaluationError(f"Gói chấm này dùng judge {expected_judge}.")
    source_samples = bundle["samples"]
    if any(sample["status"] in {"queued", "running"} for sample in source_samples):
        raise EvaluationError("Đợi suy luận hoàn tất trước khi nhập điểm.")
    completed = {sample["sample_id"]: sample for sample in source_samples if sample["status"] == "completed"}
    scores = submission["scores"]
    if not completed or not isinstance(scores, list) or len(scores) != len(completed):
        raise EvaluationError(f"Cần một điểm cho mỗi mẫu đã có câu trả lời ({len(completed)} mẫu).")
    rows = []
    seen = set()
    for entry in scores:
        if not isinstance(entry, Mapping) or set(entry) != {"sample_id", "score", "explanation"}:
            raise EvaluationError("Mỗi điểm phải có sample_id, score và explanation.")
        sid = entry["sample_id"]
        if not isinstance(sid, str) or sid not in completed or sid in seen:
            raise EvaluationError("Tệp có mã mẫu trùng hoặc mã mẫu không thuộc tập đã suy luận.")
        score = entry["score"]
        explanation = entry["explanation"]
        if type(score) is not int or not 0 <= score <= 6:
            raise EvaluationError(f"Điểm của {sid} phải là số nguyên từ 0 đến 6.")
        if not isinstance(explanation, str) or not explanation.strip() or len(explanation) > 2000:
            raise EvaluationError(f"Điền lý do chấm cho {sid}, tối đa 2.000 ký tự.")
        seen.add(sid)
        sample = completed[sid]
        rows.append({
            "sample_id": sid,
            "question": sample["question"],
            "reference": sample["reference"],
            "response": sample["response"],
            "question_type": sample["metadata"].get("question_type"),
            "score": score,
            "judge": judge_name.strip(),
            "evaluator_method": protocol,
            "source_judge_explanation": explanation.strip(),
        })
    judged, summary = score_mmhal_saved_rows(rows)
    for sample in judged:
        sample["evaluation"]["result"]["score_source"] = score_source
    return update_run_bundle_evaluations(
        bundle, judged, protocol=protocol,
        metrics=mmhal_bundle_metrics(summary), evaluated_samples=summary["count"],
    )


def apply_mmhal_chat_scores(
    bundle: Mapping[str, Any], submission: Mapping[str, Any], *, source_bytes: bytes,
) -> dict[str, Any]:
    """Apply externally judged GPT-6 chat scores to a copy of the exact worker output."""
    return apply_mmhal_judge_scores(
        bundle,
        submission,
        source_bytes=source_bytes,
        protocol=MMHAL_WEB_PROTOCOL,
        score_source="imported_chat_judge",
        expected_judge="GPT-6",
    )


def build_mmhal_score_bundle(
    *, run_id: str, model_id: str, model_label: str, model_revision: str | None,
    rows: Sequence[Mapping[str, Any]], dataset_revision: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    samples, summary = score_mmhal_saved_rows(rows)
    bundle = build_evaluated_bundle(
        run_id=run_id, model_id=model_id, model_label=model_label, model_revision=model_revision,
        dataset_id="mmhal", dataset_label="MMHal-Bench", dataset_revision=dataset_revision,
        protocol=MMHAL_SCORE_PROTOCOL, samples=samples, metrics=mmhal_bundle_metrics(summary),
        evaluated_samples=len(samples),
    )
    return bundle, summary
