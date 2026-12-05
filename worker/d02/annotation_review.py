"""Human-in-the-loop review, adjudication, consistency checks, and Cohen's Kappa."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .config import VALID_LABELS, utc_now_iso


def apply_review_decision(
    record: dict[str, Any],
    decision: str,
    reviewer_id: str,
    final_label: str | None = None,
    final_reason: str | None = None,
    final_evidence: str | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Approve, reject, or adjudicate an annotated record."""
    if not reviewer_id or not reviewer_id.strip():
        raise ValueError("reviewer_id is required for review decisions")
    norm_decision = decision.strip().upper()
    if norm_decision not in {"APPROVED", "REJECTED"}:
        raise ValueError(f"Unsupported review decision: {decision!r}. Use APPROVED or REJECTED.")

    if norm_decision == "APPROVED":
        if not record.get("eligible_for_annotation"):
            raise ValueError(f"Cannot approve ineligible sample {record['record_uid']}")
        chosen_label = final_label or record.get("label")
        chosen_reason = final_reason or record.get("reason")
        chosen_evidence = final_evidence or record.get("evidence")
        if chosen_label not in VALID_LABELS:
            raise ValueError(f"Cannot approve invalid or missing label {chosen_label!r} on {record['record_uid']}")
        if not chosen_reason or not str(chosen_reason).strip():
            raise ValueError(f"Cannot approve {record['record_uid']} without reason")
        if not chosen_evidence or not str(chosen_evidence).strip():
            raise ValueError(f"Cannot approve {record['record_uid']} without evidence")
        if record.get("image_verification_status") not in {"verified", "not_applicable"}:
            raise ValueError(f"Cannot approve {record['record_uid']} when image is unverified/missing")

        record["label"] = chosen_label
        record["reason"] = str(chosen_reason).strip()
        record["evidence"] = str(chosen_evidence).strip()
        record["review_status"] = "APPROVED"
        record["annotation_status"] = "REVIEW_PENDING"
    else:
        record["review_status"] = "REJECTED"
        record["annotation_status"] = "ANNOTATED"

    record["reviewed_by"] = reviewer_id.strip()
    record["review_timestamp"] = utc_now_iso()
    record["review_notes"] = notes
    return record


def check_annotation_consistency(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Check cross-sample label consistency on shared images, identical questions, and disputes."""
    by_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    disputes: list[dict[str, Any]] = []

    for rec in records:
        if rec.get("review_status") == "DISPUTED":
            disputes.append(
                {
                    "record_uid": rec["record_uid"],
                    "annotator_labels": [
                        {"annotator_id": h.get("annotator_id"), "label": h.get("label")}
                        for h in (rec.get("annotations_history") or [])
                    ],
                }
            )
        if not rec.get("label"):
            continue
        img_key = rec.get("image_identity_key")
        if img_key:
            by_image[img_key].append(rec)
        q_norm = (rec.get("question") or "").strip().lower()
        if q_norm:
            by_question[q_norm].append(rec)

    same_image_label_summary = []
    for img_key, group in sorted(by_image.items()):
        labels = {g["label"] for g in group if g.get("label")}
        if len(group) > 1 and len(labels) > 1:
            same_image_label_summary.append(
                {
                    "image_identity_key": img_key,
                    "sample_count": len(group),
                    "labels_observed": sorted(labels),
                    "samples": [
                        {"record_uid": g["record_uid"], "model_id": g["model_id"], "label": g["label"]}
                        for g in group
                    ],
                }
            )

    same_question_conflicts = []
    for q_text, group in sorted(by_question.items()):
        labels = {g["label"] for g in group if g.get("label")}
        if len(group) > 1 and len(labels) > 1:
            same_question_conflicts.append(
                {
                    "question": q_text,
                    "sample_count": len(group),
                    "labels_observed": sorted(labels),
                    "record_uids": [g["record_uid"] for g in group],
                }
            )

    kappa = compute_pairwise_cohens_kappa(records)

    return {
        "disputed_samples": disputes,
        "disputed_count": len(disputes),
        "same_image_divergent_labels": same_image_label_summary,
        "same_question_divergent_labels": same_question_conflicts,
        "inter_annotator_agreement": kappa,
    }


def compute_pairwise_cohens_kappa(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Cohen's Kappa only when >=2 independent annotators cover >=2 shared records."""
    pairs_by_annotator_pair: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)

    for rec in records:
        history = rec.get("annotations_history") or []
        by_ann = {
            h["annotator_id"]: h["label"]
            for h in history
            if h.get("annotator_id") and h.get("label") in VALID_LABELS
        }
        annotators = sorted(by_ann)
        if len(annotators) < 2:
            continue
        for i in range(len(annotators)):
            for j in range(i + 1, len(annotators)):
                a, b = annotators[i], annotators[j]
                pairs_by_annotator_pair[(a, b)].append((by_ann[a], by_ann[b]))

    if not pairs_by_annotator_pair:
        return {
            "status": "not_applicable",
            "reason": "Requires at least 2 independent annotators rating shared samples.",
            "pairs": [],
        }

    results = []
    for (ann_a, ann_b), ratings in sorted(pairs_by_annotator_pair.items()):
        n = len(ratings)
        if n < 2:
            results.append(
                {
                    "annotator_a": ann_a,
                    "annotator_b": ann_b,
                    "shared_samples": n,
                    "status": "not_applicable",
                    "reason": "At least 2 shared samples required to compute Kappa.",
                    "kappa": None,
                }
            )
            continue
        po = sum(1 for la, lb in ratings if la == lb) / n
        pe = 0.0
        for label in VALID_LABELS:
            pa = sum(1 for la, _ in ratings if la == label) / n
            pb = sum(1 for _, lb in ratings if lb == label) / n
            pe += pa * pb
        if pe >= 1.0:
            results.append(
                {
                    "annotator_a": ann_a,
                    "annotator_b": ann_b,
                    "shared_samples": n,
                    "observed_agreement": round(po, 4),
                    "status": "not_applicable",
                    "reason": "Degenerate expected agreement (pe == 1.0; single constant label).",
                    "kappa": None,
                }
            )
            continue
        kappa = (po - pe) / (1.0 - pe)
        results.append(
            {
                "annotator_a": ann_a,
                "annotator_b": ann_b,
                "shared_samples": n,
                "observed_agreement": round(po, 4),
                "expected_agreement": round(pe, 4),
                "status": "computed",
                "kappa": round(kappa, 4),
            }
        )

    return {"status": "available", "pairs": results}
