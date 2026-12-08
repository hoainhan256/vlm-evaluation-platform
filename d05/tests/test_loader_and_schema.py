"""Tests for D05 schema aggregation and data loaders."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from d05.worker.loader import load_ground_truth, load_predictions
from d05.worker.schema import Finding, aggregate_findings


class TestSchemaAndLoader(unittest.TestCase):
    def test_aggregate_findings_precedence(self) -> None:
        f_sup = Finding("det-a", "c1", "supported", "e1")
        f_unc = Finding("det-a", "c2", "uncertain", "e2")
        f_con = Finding("det-a", "c3", "contradicted", "e3")

        self.assertEqual(aggregate_findings([f_sup])[:2], ("supported", "correct"))
        self.assertEqual(aggregate_findings([f_sup, f_unc])[:2], ("uncertain", "unclear"))
        self.assertEqual(
            aggregate_findings([f_sup, f_unc, f_con])[:2],
            ("contradicted", "false_premise"),
        )
        self.assertEqual(aggregate_findings([])[:2], ("uncertain", "unclear"))
        self.assertEqual(
            aggregate_findings([], empty_findings_as="supported")[:2],
            ("supported", "correct"),
        )

    def test_aggregate_findings_detector_filter(self) -> None:
        findings = [
            Finding("det-a", "c1", "supported", "e1"),
            Finding("det-b", "c2", "contradicted", "e2"),
        ]
        verdict, label, used = aggregate_findings(findings, detector_id_filter="det-a")
        self.assertEqual((verdict, label), ("supported", "correct"))
        self.assertEqual(len(used), 1)
        self.assertEqual(used[0].detector_id, "det-a")

    def test_load_ground_truth_filters_approved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gt_path = Path(tmp) / "evaluation.jsonl"
            rows = [
                {
                    "record_uid": "r1::s1",
                    "run_id": "r1",
                    "sample_id": "s1",
                    "dataset_name": "MMHal-Bench",
                    "model_id": "m1",
                    "question": "Q1",
                    "response": "A1",
                    "label": "false_premise",
                    "reason": "Wrong",
                    "evidence": "Ev1",
                    "review_status": "APPROVED",
                    "split": "evaluation",
                },
                {
                    "record_uid": "r1::s2",
                    "run_id": "r1",
                    "sample_id": "s2",
                    "dataset_name": "MMHal-Bench",
                    "model_id": "m1",
                    "question": "Q2",
                    "response": "A2",
                    "label": "correct",
                    "reason": "Ok",
                    "evidence": "Ev2",
                    "review_status": "PENDING",
                    "split": "evaluation",
                },
            ]
            gt_path.write_text(
                "\n".join(json.dumps(r) for r in rows), encoding="utf-8"
            )

            approved = load_ground_truth(gt_path, only_approved=True)
            self.assertEqual(len(approved), 1)
            self.assertEqual(approved[0].record_uid, "r1::s1")

            all_rows = load_ground_truth(gt_path, only_approved=False)
            self.assertEqual(len(all_rows), 2)

    def test_load_predictions_supports_run_bundle_and_jsonl(self) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        demo_bundle = repo_root / "contracts" / "examples" / "premise-demo.json"
        preds, meta = load_predictions(demo_bundle)
        self.assertEqual(len(preds), 3)
        self.assertEqual(meta[0]["format"], "run_bundle_json")
        self.assertEqual(preds[0].record_uid, "demo-premise-001::demo-001")
        self.assertEqual(preds[0].findings[0].verdict, "contradicted")

        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "preds.jsonl"
            jsonl_path.write_text(
                json.dumps(
                    {
                        "record_uid": "r1::s1",
                        "detector_id": "det-v1",
                        "verdict": "supported",
                        "claim": "c",
                        "evidence": "e",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            jsonl_preds, jsonl_meta = load_predictions(jsonl_path)
            self.assertEqual(len(jsonl_preds), 1)
            self.assertEqual(jsonl_meta[0]["format"], "jsonl_predictions")
            self.assertEqual(jsonl_preds[0].sample_id, "s1")
            self.assertEqual(jsonl_preds[0].findings[0].verdict, "supported")


if __name__ == "__main__":
    unittest.main()
