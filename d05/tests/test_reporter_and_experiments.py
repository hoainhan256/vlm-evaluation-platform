"""Tests for D05 report writers, example selection, and experiment comparison."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from d05.worker.evaluator import EvaluationConfig, evaluate_detector
from d05.worker.experiments import compare_experiments, write_comparison_artifacts
from d05.worker.reporter import select_review_examples, write_evaluation_artifacts
from d05.worker.schema import DetectorPrediction, Finding, GroundTruthSample


def _make_sample(idx: int, label: str, dataset: str) -> GroundTruthSample:
    return GroundTruthSample(
        record_uid=f"run::{dataset}::{idx}",
        run_id="run",
        sample_id=f"{dataset}-{idx}",
        dataset_name=dataset,
        model_id="vlm-x",
        question=f"Q{idx}",
        response=f"A{idx}",
        gt_label=label,
        gt_reason="GT reason",
        gt_evidence="GT evidence",
        review_status="APPROVED",
        split="evaluation",
    )


class TestReporterAndExperiments(unittest.TestCase):
    def test_write_artifacts_and_compare(self) -> None:
        gt = [
            _make_sample(1, "false_premise", "MMHal-Bench"),
            _make_sample(2, "false_premise", "POPE"),
            _make_sample(3, "correct", "MMHal-Bench"),
            _make_sample(4, "correct", "POPE"),
        ]
        preds_a = [
            DetectorPrediction("run::MMHal-Bench::1", "run", "MMHal-Bench-1", "completed", (Finding("a", "c", "contradicted", "e"),)),
            DetectorPrediction("run::POPE::2", "run", "POPE-2", "completed", (Finding("a", "c", "contradicted", "e"),)),
            DetectorPrediction("run::MMHal-Bench::3", "run", "MMHal-Bench-3", "completed", (Finding("a", "c", "supported", "e"),)),
            DetectorPrediction("run::POPE::4", "run", "POPE-4", "completed", (Finding("a", "c", "uncertain", "e"),)),
        ]
        preds_b = [
            DetectorPrediction("run::MMHal-Bench::1", "run", "MMHal-Bench-1", "completed", (Finding("b", "c", "supported", "e"),)),
            DetectorPrediction("run::POPE::2", "run", "POPE-2", "completed", (Finding("b", "c", "contradicted", "e"),)),
            DetectorPrediction("run::MMHal-Bench::3", "run", "MMHal-Bench-3", "completed", (Finding("b", "c", "contradicted", "e"),)),
            DetectorPrediction("run::POPE::4", "run", "POPE-4", "completed", (Finding("b", "c", "supported", "e"),)),
        ]

        res_a = evaluate_detector(gt, preds_a, config=EvaluationConfig(experiment_id="exp-a"))
        res_b = evaluate_detector(gt, preds_b, config=EvaluationConfig(experiment_id="exp-b"))

        # Diversity in review examples: TP should pick from both datasets
        examples_a = select_review_examples(res_a["per_sample_rows"], max_per_group=2)
        self.assertEqual(len(examples_a["true_positive"]), 2)
        self.assertEqual(
            {row["dataset_name"] for row in examples_a["true_positive"]},
            {"MMHal-Bench", "POPE"},
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_a = Path(tmp) / "exp-a"
            created = write_evaluation_artifacts(res_a, out_a, max_examples_per_group=2)
            for path in created.values():
                self.assertTrue(path.is_file(), f"Missing artifact: {path}")

            with created["per_sample_csv"].open("r", encoding="utf-8-sig") as fh:
                csv_rows = list(csv.DictReader(fh))
            self.assertEqual(len(csv_rows), 4)

            md_text = created["report_md"].read_text(encoding="utf-8")
            self.assertIn("Bắt đúng lỗi", md_text)
            self.assertIn("exp-a", md_text)

            summary_a = json.loads(created["summary_json"].read_text(encoding="utf-8"))
            summary_b = {k: v for k, v in res_b.items() if k != "per_sample_rows"}
            comparison = compare_experiments([summary_b, summary_a])
            # exp-a has higher F1 so it should rank first
            self.assertEqual(comparison["experiments"][0]["experiment_id"], "exp-a")

            comp_files = write_comparison_artifacts(comparison, Path(tmp) / "cmp")
            for path in comp_files.values():
                self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
