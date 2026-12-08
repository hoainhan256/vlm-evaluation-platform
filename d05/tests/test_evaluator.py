"""Tests for D05 core evaluator metrics, outcomes, and diagnostics."""

from __future__ import annotations

import unittest

from d05.worker.evaluator import EvaluationConfig, evaluate_detector
from d05.worker.schema import DetectorPrediction, Finding, GroundTruthSample


def _gt(sample_id: str, label: str, dataset: str = "MMHal-Bench") -> GroundTruthSample:
    return GroundTruthSample(
        record_uid=f"run1::{sample_id}",
        run_id="run1",
        sample_id=sample_id,
        dataset_name=dataset,
        model_id="test-vlm",
        question=f"Question {sample_id}",
        response=f"Response {sample_id}",
        gt_label=label,
        gt_reason=f"Reason {sample_id}",
        gt_evidence=f"Evidence {sample_id}",
        review_status="APPROVED",
        split="evaluation",
        metadata={"question_type": "attribute"},
    )


def _pred(
    sample_id: str,
    verdict: str | None = None,
    *,
    run_id: str = "run1",
    status: str = "completed",
    error: str | None = None,
) -> DetectorPrediction:
    findings = (
        (Finding("det-1", f"Claim {sample_id}", verdict, f"Det evidence {sample_id}"),)
        if verdict is not None
        else ()
    )
    return DetectorPrediction(
        record_uid=f"{run_id}::{sample_id}",
        run_id=run_id,
        sample_id=sample_id,
        status=status,
        findings=findings,
        error=error,
        detector_id="det-1",
    )


class TestEvaluator(unittest.TestCase):
    def test_all_outcomes_and_metrics(self) -> None:
        gt = [
            _gt("s1", "false_premise"),  # TP
            _gt("s2", "false_premise"),  # FN
            _gt("s3", "false_premise"),  # uncertain_on_false_premise
            _gt("s4", "correct"),        # FP
            _gt("s5", "correct"),        # TN
            _gt("s6", "correct"),        # uncertain_on_correct
            _gt("s7", "unclear"),        # unclear_matched
            _gt("s8", "false_premise"),  # technical_error
            _gt("s9", "correct"),        # missing_prediction
        ]
        preds = [
            _pred("s1", "contradicted"),
            _pred("s2", "supported"),
            _pred("s3", "uncertain"),
            _pred("s4", "contradicted"),
            _pred("s5", "supported"),
            _pred("s6", "uncertain"),
            _pred("s7", "uncertain"),
            _pred("s8", None, status="failed", error="Timeout"),
            _pred("extra-1", "supported"),
        ]

        res = evaluate_detector(gt, preds, config=EvaluationConfig(experiment_id="exp-1"))
        counts = res["overall"]["counts"]
        metrics = res["overall"]["metrics"]

        self.assertEqual(counts["total_ground_truth"], 9)
        self.assertEqual(counts["evaluated_samples"], 7)
        self.assertEqual(counts["true_positive"], 1)
        self.assertEqual(counts["false_negative"], 1)
        self.assertEqual(counts["false_positive"], 1)
        self.assertEqual(counts["true_negative"], 1)
        self.assertEqual(counts["uncertain_total"], 3)
        self.assertEqual(counts["uncertain_on_false_premise"], 1)
        self.assertEqual(counts["uncertain_on_correct"], 1)
        self.assertEqual(counts["unclear_matched"], 1)
        self.assertEqual(counts["technical_error"], 1)
        self.assertEqual(counts["missing_prediction"], 1)

        # Precision = TP / (TP + FP) = 1 / 2 = 0.5
        self.assertEqual(metrics["precision"], 0.5)
        # Recall decided = TP / (TP + FN) = 1 / 2 = 0.5
        self.assertEqual(metrics["recall_decided"], 0.5)
        # Recall strict = TP / total GT false_premise (4 including technical_error) = 0.25
        self.assertEqual(metrics["recall_strict"], 0.25)
        self.assertEqual(metrics["f1_decided"], 0.5)

        self.assertEqual(res["diagnostics"]["unmatched_predictions_count"], 1)
        self.assertIn("MMHal-Bench", res["by_dataset"])
        self.assertIn("attribute", res["by_category"])

    def test_sample_id_fallback_when_run_id_differs(self) -> None:
        gt = [_gt("s1", "false_premise")]
        preds = [_pred("s1", "contradicted", run_id="different-run")]

        res_fallback = evaluate_detector(
            gt, preds, config=EvaluationConfig(allow_sample_id_fallback=True)
        )
        self.assertEqual(res_fallback["overall"]["counts"]["true_positive"], 1)
        self.assertEqual(res_fallback["diagnostics"]["fallback_sample_id_matches_count"], 1)

        res_strict = evaluate_detector(gt, preds)
        self.assertEqual(res_strict["overall"]["counts"]["missing_prediction"], 1)

    def test_duplicate_uid_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Duplicate detector prediction"):
            evaluate_detector([_gt("s1", "correct")], [_pred("s1", "supported"), _pred("s1", "contradicted")])


if __name__ == "__main__":
    unittest.main()
