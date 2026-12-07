"""Tests for shared B06 sample joining and saved-score audits."""

from __future__ import annotations

import unittest

from worker.datasets.base import EvaluationInput
from worker.evaluators import (
    EvaluationError,
    audit_mmhal_bundle,
    build_hallusionbench_bundle,
    build_mmhal_score_bundle,
    build_pope_bundle,
    evaluate_records,
    evaluate_historical_bundle,
    join_worker_outputs,
    parse_yes_no,
    score_hallusionbench_rows,
    score_pope_rows,
    update_run_bundle_evaluations,
)


class EvaluatorCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.eval_map = {
            "s1": EvaluationInput("s1", "Question?", "yes", {"split": "x"}),
            "s2": EvaluationInput("s2", "Another?", "no", {}),
        }

    def test_join_by_id_and_preserve_noncompleted(self) -> None:
        records = join_worker_outputs(
            [
                {"sample_id": "s2", "status": "failed", "response": None},
                {"sample_id": "s1", "status": "completed", "response": "yes"},
            ],
            self.eval_map,
        )
        self.assertEqual([r.sample_id for r in records], ["s1", "s2"])
        self.assertEqual(records[0].reference, "yes")
        scored = evaluate_records(records, protocol="example-v1", scorer=lambda r: {"correct": r.response == r.reference})
        self.assertEqual(scored[0]["evaluation"]["result"], {"correct": True})
        self.assertIsNone(scored[1]["evaluation"])

    def test_join_rejects_duplicate_missing_and_unknown_ids(self) -> None:
        with self.assertRaisesRegex(EvaluationError, "Duplicate"):
            join_worker_outputs([{"sample_id": "s1"}, {"sample_id": "s1"}], self.eval_map)
        with self.assertRaisesRegex(EvaluationError, "missing worker outputs"):
            join_worker_outputs([{"sample_id": "s1", "response": "yes"}], self.eval_map)
        with self.assertRaisesRegex(EvaluationError, "without reference inputs"):
            join_worker_outputs(
                [{"sample_id": "s1", "response": "yes"}, {"sample_id": "s2"}, {"sample_id": "s3"}],
                self.eval_map,
            )

    def test_completed_without_reference_or_response_fails(self) -> None:
        missing_ref = [EvaluationInput("s1", "Question?", None, {})]
        rows = join_worker_outputs([{"sample_id": "s1", "response": "yes"}], {"s1": missing_ref[0]})
        with self.assertRaisesRegex(EvaluationError, "no reference"):
            evaluate_records(rows, protocol="example-v1", scorer=lambda _: {})
        with self.assertRaisesRegex(EvaluationError, "no response"):
            join_worker_outputs([{"sample_id": "s1", "status": "completed"}], {"s1": self.eval_map["s1"]})


class MMHalAuditTests(unittest.TestCase):
    def test_recomputes_and_checks_summary_without_mutation(self) -> None:
        bundle = {
            "dataset": {"id": "mmhal"},
            "benchmark": {
                "evaluated_samples": 2,
                "metrics": [
                    {"key": "average_score", "value": 3},
                    {"key": "below_threshold", "value": 0.5},
                ],
            },
            "samples": [
                {"sample_id": "a", "status": "completed", "evaluation": {"result": {"score": 1, "maximum": 6}}},
                {"sample_id": "b", "status": "completed", "evaluation": {"result": {"score": 5, "maximum": 6}}},
            ],
        }
        report = audit_mmhal_bundle(bundle, expected_sample_count=2, expected_score_total=6, expected_below_threshold=1)
        self.assertTrue(report.ok, report.issues)
        self.assertEqual(report.score_total, 6)
        self.assertEqual(report.average_score, 3)
        self.assertEqual(bundle["samples"][0]["evaluation"]["result"]["score"], 1)

    def test_reports_count_or_total_disagreement(self) -> None:
        bundle = {
            "dataset": {"id": "mmhal"},
            "benchmark": {"evaluated_samples": 1, "metrics": []},
            "samples": [{"sample_id": "a", "status": "completed", "evaluation": {"result": {"score": 7}}}],
        }
        report = audit_mmhal_bundle(bundle, expected_sample_count=96, expected_score_total=315, expected_below_threshold=34)
        self.assertFalse(report.ok)
        self.assertTrue(any("outside 0..6" in issue for issue in report.issues))
        self.assertTrue(any("sample count" in issue for issue in report.issues))

    def test_saved_judge_rows_build_auditable_bundle(self) -> None:
        rows = [
            {"sample_id": "mmhal-000", "question": "Q1?", "reference": "A1", "model_answer": "A1", "source_score": 5, "question_type": "attribute", "source_judge": "GPT-6"},
            {"sample_id": "mmhal-001", "question": "Q2?", "reference": "A2", "model_answer": "A2", "source_score": 2, "question_type": "adversarial", "source_judge": "GPT-6"},
        ]
        bundle, summary = build_mmhal_score_bundle(
            run_id="mmhal-test", model_id="model", model_label="Model", model_revision=None, rows=rows
        )
        audit = audit_mmhal_bundle(
            bundle, expected_sample_count=2, expected_score_total=7, expected_below_threshold=1
        )
        self.assertTrue(audit.ok, audit.issues)
        self.assertEqual(summary["by_question_type"]["attribute"]["count"], 1)
        self.assertEqual(bundle["benchmark"]["evaluated_samples"], 2)


class DatasetScorerTests(unittest.TestCase):
    def test_pope_confusion_metrics_are_computed_overall_and_by_strategy(self) -> None:
        rows = [
            {"sample_id": "p1", "question": "Q1?", "reference": "yes", "prediction": "yes", "strategy": "random"},
            {"sample_id": "p2", "question": "Q2?", "reference": "no", "prediction": "yes", "strategy": "random"},
            {"sample_id": "p3", "question": "Q3?", "reference": "no", "prediction": "no", "strategy": "adversarial"},
            {"sample_id": "p4", "question": "Q4?", "reference": "yes", "prediction": "no", "strategy": "adversarial"},
        ]
        samples, metrics = score_pope_rows(rows)
        self.assertEqual(metrics["overall"]["tp"], 1)
        self.assertEqual(metrics["overall"]["tn"], 1)
        self.assertEqual(metrics["overall"]["fp"], 1)
        self.assertEqual(metrics["overall"]["fn"], 1)
        self.assertEqual(metrics["overall"]["f1"], 0.5)
        self.assertEqual(len(samples), 4)
        bundle, _ = build_pope_bundle(
            run_id="pope-test", model_id="model", model_label="Model", model_revision=None, rows=rows
        )
        self.assertEqual(bundle["benchmark"]["evaluated_samples"], 4)

    def test_pope_rejects_non_normalized_prediction_and_duplicate_ids(self) -> None:
        row = {"sample_id": "p1", "question": "Q?", "reference": "yes", "prediction": "yes, there is", "strategy": "random"}
        with self.assertRaisesRegex(EvaluationError, "already be normalized"):
            score_pope_rows([row])
        with self.assertRaisesRegex(EvaluationError, "Duplicate"):
            score_pope_rows([dict(row, prediction="yes"), dict(row, prediction="yes")])

    def test_hallusion_parser_and_group_metrics_match_project_protocol(self) -> None:
        self.assertEqual(parse_yes_no("No, it is absent."), "no")
        self.assertIsNone(parse_yes_no("Yes or no"))
        rows = [
            {"sample_id": "h1", "question": "Q1?", "model_answer": "yes", "gt_answer": "yes", "inference_status": "SUCCESS", "figure_key": "f1", "pair_key": "q1", "category": "VD", "visual_input_raw": "1"},
            {"sample_id": "h2", "question": "Q2?", "model_answer": "no", "gt_answer": "no", "inference_status": "SUCCESS", "figure_key": "f1", "pair_key": "q1", "category": "VD", "visual_input_raw": "1"},
            {"sample_id": "h3", "question": "Q3?", "model_answer": "yes", "gt_answer": "no", "inference_status": "SUCCESS", "figure_key": None, "pair_key": "q2", "category": "VS", "visual_input_raw": "0"},
        ]
        samples, summary = score_hallusionbench_rows(rows)
        self.assertEqual(summary["metrics"]["aAcc"], 0.666667)
        self.assertEqual(summary["metrics"]["fAcc"], 1.0)
        self.assertEqual(summary["metrics"]["qAcc"], 1.0)
        bundle, _ = build_hallusionbench_bundle(
            run_id="hb-test", model_id="model", model_label="Model", model_revision=None, rows=rows
        )
        self.assertEqual(bundle["benchmark"]["evaluated_samples"], 3)

    def test_bundle_update_returns_copy_and_preserves_worker_fields(self) -> None:
        source = {
            "schema_version": "1.0",
            "run_id": "worker-run",
            "source": "worker",
            "model": {"id": "m", "label": "Model"},
            "dataset": {"id": "pope", "label": "POPE"},
            "status": "completed",
            "progress": {"requested": 1, "outputs": 1},
            "benchmark": None,
            "samples": [{
                "sample_id": "p1", "question": "Q?", "image_ref": None,
                "reference": "yes", "metadata": {"strategy": "random"},
                "status": "completed", "response": "yes", "evaluation": None,
                "findings": [],
            }],
        }
        scored, summary = score_pope_rows([{
            "sample_id": "p1", "question": "Q?", "reference": "yes",
            "prediction": "yes", "strategy": "random", "status": "completed",
        }])
        from worker.evaluators.pope import pope_bundle_metrics
        updated = update_run_bundle_evaluations(
            source, scored, protocol="pope-v1", metrics=pope_bundle_metrics(summary), evaluated_samples=1
        )
        self.assertIsNone(source["benchmark"])
        self.assertIsNone(source["samples"][0]["evaluation"])
        self.assertEqual(updated["source"], "worker")
        self.assertEqual(updated["progress"], source["progress"])
        self.assertEqual(updated["samples"][0]["response"], "yes")
        self.assertTrue(updated["samples"][0]["evaluation"]["result"]["is_correct"])

    def test_historical_bundle_recalculation_corrects_summary_in_copy(self) -> None:
        source, _ = build_pope_bundle(
            run_id="old-run", model_id="m", model_label="Model", model_revision=None,
            rows=[{"sample_id": "p1", "question": "Q?", "reference": "yes", "prediction": "yes", "strategy": "random"}],
        )
        source["source"] = "imported"
        source["benchmark"]["metrics"][0]["value"] = 0.0
        updated, summary = evaluate_historical_bundle(source)
        self.assertEqual(source["benchmark"]["metrics"][0]["value"], 0.0)
        self.assertEqual(updated["source"], "imported")
        self.assertEqual(updated["benchmark"]["metrics"][0]["value"], 1.0)
        self.assertEqual(summary["overall"]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
