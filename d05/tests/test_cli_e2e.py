"""End-to-end CLI tests for D05."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from d05.worker.cli import main as d05_main
from worker.__main__ import inspect_bundle


class TestCliE2E(unittest.TestCase):
    def _create_sample_gt(self, root: Path) -> Path:
        gt_path = root / "splits" / "evaluation.jsonl"
        gt_path.parent.mkdir(parents=True, exist_ok=True)
        records = [
            {
                "record_uid": "run-demo::s1",
                "run_id": "run-demo",
                "sample_id": "s1",
                "dataset_name": "DemoBench",
                "model_id": "demo-vlm",
                "question": "Q1",
                "response": "R1",
                "label": "false_premise",
                "reason": "False premise",
                "evidence": "Ev1",
                "review_status": "APPROVED",
                "split": "evaluation",
            },
            {
                "record_uid": "run-demo::s2",
                "run_id": "run-demo",
                "sample_id": "s2",
                "dataset_name": "DemoBench",
                "model_id": "demo-vlm",
                "question": "Q2",
                "response": "R2",
                "label": "correct",
                "reason": "Correct",
                "evidence": "Ev2",
                "review_status": "APPROVED",
                "split": "evaluation",
            },
            {
                "record_uid": "run-demo::s3",
                "run_id": "run-demo",
                "sample_id": "s3",
                "dataset_name": "DemoBench",
                "model_id": "demo-vlm",
                "question": "Q3",
                "response": "R3",
                "label": "unclear",
                "reason": "Unclear",
                "evidence": "Ev3",
                "review_status": "APPROVED",
                "split": "evaluation",
            },
        ]
        gt_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        return gt_path

    def test_mock_run_bundle_is_valid_platform_bundle_and_evaluates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            self._create_sample_gt(tmp_path)

            bundle_path = tmp_path / "mock_bundle.json"
            rc = d05_main(
                [
                    "mock-predictions",
                    "--ground-truth",
                    str(tmp_path),
                    "--output",
                    str(bundle_path),
                    "--format",
                    "run_bundle",
                    "--profile",
                    "balanced",
                ]
            )
            self.assertEqual(rc, 0)
            # Verify generated bundle passes the platform's own worker bundle inspector
            inspected = inspect_bundle(bundle_path)
            self.assertEqual(inspected["samples"], 3)
            self.assertEqual(inspected["findings"], 3)

            out_dir = tmp_path / "eval_out"
            rc = d05_main(
                [
                    "evaluate",
                    "--ground-truth",
                    str(tmp_path),
                    "--predictions",
                    str(bundle_path),
                    "--output-dir",
                    str(out_dir),
                    "--experiment-id",
                    "e2e-bundle",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "evaluation_summary.json").is_file())
            self.assertTrue((out_dir / "per_sample_results.csv").is_file())
            self.assertTrue((out_dir / "evaluation_report.md").is_file())
            self.assertTrue((out_dir / "review_examples.md").is_file())

    def test_demo_command_generates_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            self._create_sample_gt(tmp_path)
            demo_out = tmp_path / "demo_out"
            rc = d05_main(
                [
                    "demo",
                    "--ground-truth",
                    str(tmp_path),
                    "--output-dir",
                    str(demo_out),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((demo_out / "experiment_comparison.md").is_file())
            self.assertTrue((demo_out / "experiment_comparison.csv").is_file())
            self.assertTrue((demo_out / "mock-balanced" / "review_examples.md").is_file())


if __name__ == "__main__":
    unittest.main()
