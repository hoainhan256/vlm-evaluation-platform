"""Data structures, label/verdict mapping, and finding aggregation rules for D05."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

D05_SCHEMA_VERSION = "1.0"

GT_LABELS = ("correct", "false_premise", "unclear")
DETECTOR_VERDICTS = ("supported", "contradicted", "uncertain")

VERDICT_TO_LABEL = {
    "supported": "correct",
    "contradicted": "false_premise",
    "uncertain": "unclear",
}

LABEL_TO_VERDICT = {
    "correct": "supported",
    "false_premise": "contradicted",
    "unclear": "uncertain",
}

OUTCOME_LABELS_VI = {
    "true_positive": "Bắt đúng lỗi (TP)",
    "false_negative": "Bỏ sót lỗi (FN)",
    "false_positive": "Báo nhầm (FP)",
    "true_negative": "Đúng không báo nhầm (TN)",
    "uncertain_on_false_premise": "Chưa rõ trên ca lỗi",
    "uncertain_on_correct": "Chưa rõ trên ca đúng",
    "unclear_matched": "Chưa rõ khớp GT",
    "false_positive_on_unclear": "Báo lỗi trên ca GT chưa rõ",
    "correct_on_unclear": "Kết luận đúng trên ca GT chưa rõ",
    "technical_error": "Lỗi kỹ thuật",
    "missing_prediction": "Thiếu dự đoán",
}


@dataclass(frozen=True)
class GroundTruthSample:
    """Normalized ground-truth record loaded from D02 splits/inventory."""

    record_uid: str
    run_id: str
    sample_id: str
    dataset_name: str
    model_id: str
    question: str
    response: str
    gt_label: str
    gt_reason: str
    gt_evidence: str
    review_status: str
    split: str
    image_ref: str | None = None
    reference: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    source_path: str = ""

    @property
    def category(self) -> str:
        """Best-effort category/question_type for slice metrics."""
        for key in ("question_type", "category", "subcategory", "type"):
            val = self.metadata.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return "unspecified"


@dataclass(frozen=True)
class Finding:
    """Single detector finding aligned with contracts/run-bundle.schema.json."""

    detector_id: str
    claim: str
    verdict: str
    evidence: str


@dataclass(frozen=True)
class DetectorPrediction:
    """Detector output for a single sample from a run_bundle JSON or JSONL file."""

    record_uid: str | None
    run_id: str | None
    sample_id: str
    status: str
    findings: tuple[Finding, ...]
    error: str | None = None
    detector_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def normalize_gt_label(raw: Any) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"Invalid ground-truth label: {raw!r}")
    value = raw.strip().lower()
    if value not in GT_LABELS:
        raise ValueError(f"Unsupported ground-truth label: {raw!r}. Expected one of {GT_LABELS}.")
    return value


def normalize_verdict(raw: Any) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"Invalid detector verdict: {raw!r}")
    value = raw.strip().lower()
    if value in DETECTOR_VERDICTS:
        return value
    if value in LABEL_TO_VERDICT:
        return LABEL_TO_VERDICT[value]
    raise ValueError(
        f"Unsupported detector verdict: {raw!r}. Expected one of {DETECTOR_VERDICTS}."
    )


def aggregate_findings(
    findings: tuple[Finding, ...] | list[Finding],
    *,
    detector_id_filter: str | None = None,
    empty_findings_as: str = "uncertain",
) -> tuple[str, str, tuple[Finding, ...]]:
    """Aggregate sample-level findings into (pred_verdict, pred_label, filtered_findings).

    Precedence rule:
    1. Any `contradicted` finding -> `contradicted` (`false_premise`)
    2. Otherwise any `uncertain` finding -> `uncertain` (`unclear`)
    3. Otherwise if non-empty (all `supported`) -> `supported` (`correct`)
    4. If empty -> `empty_findings_as` (default `uncertain` -> `unclear`)
    """
    if detector_id_filter:
        filtered = tuple(f for f in findings if f.detector_id == detector_id_filter)
    else:
        filtered = tuple(findings)

    if not filtered:
        verdict = normalize_verdict(empty_findings_as)
        return verdict, VERDICT_TO_LABEL[verdict], filtered

    verdicts = {f.verdict for f in filtered}
    if "contradicted" in verdicts:
        return "contradicted", "false_premise", filtered
    if "uncertain" in verdicts:
        return "uncertain", "unclear", filtered
    return "supported", "correct", filtered
