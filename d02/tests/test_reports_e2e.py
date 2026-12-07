"""End-to-end integration test verifying counts, reports, and all 12 quality gates."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from d02.worker.annotation import export_annotation_template, import_annotations
from d02.worker.annotation_review import apply_review_decision
from d02.worker.config import read_json
from d02.worker.inventory import load_inventory, save_inventory
from d02.worker.pipeline import build_inventory_from_manifest, run_split_and_audit


class TestEndToEndReportsAndGates(unittest.TestCase):
    def test_full_pipeline_exact_counts_and_quality_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            img_dir.mkdir()
            from PIL import ImageDraw

            for i in range(1, 5):
                im = Image.new("RGB", (64, 64), color=(i * 50, 100, 150))
                draw = ImageDraw.Draw(im)
                # Draw distinct shapes per image so perceptual dHash is distinct
                if i == 1:
                    draw.rectangle([4, 4, 28, 60], fill=(255, 255, 255))
                elif i == 2:
                    draw.rectangle([34, 4, 60, 28], fill=(10, 10, 10))
                elif i == 3:
                    draw.line([0, 60, 63, 4], fill=(255, 220, 0), width=6)
                else:
                    draw.ellipse([20, 20, 56, 56], fill=(0, 255, 120))
                im.save(img_dir / f"pic_{i}.png")

            # 4 completed + 1 queued sample in run_bundle
            bundle = {
                "schema_version": "1.0",
                "run_id": "run-e2e-01",
                "source": "imported",
                "model": {"id": "smolvlm2", "label": "SmolVLM2", "revision": "rev-1"},
                "dataset": {"id": "mmhal", "label": "MMHal-Bench", "revision": "v1"},
                "status": "running",
                "progress": {"requested": 5, "outputs": 4},
                "benchmark": None,
                "samples": [
                    {
                        "sample_id": f"s{i}",
                        "question": f"Question {i}?",
                        "image_ref": f"pic_{i}.png",
                        "reference": f"GT {i}",
                        "metadata": {"type": "test"},
                        "status": "completed",
                        "response": f"Model answer {i}",
                        "evaluation": None,
                        "findings": [],
                    }
                    for i in range(1, 5)
                ]
                + [
                    {
                        "sample_id": "s5",
                        "question": "Pending question?",
                        "image_ref": "pic_1.png",
                        "reference": "GT 5",
                        "metadata": {"type": "test"},
                        "status": "queued",
                        "response": None,
                        "evaluation": None,
                        "findings": [],
                    }
                ],
            }
            bundle_path = root / "bundle.json"
            bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

            manifest = {
                "sources": [
                    {
                        "source_id": "e2e-src",
                        "adapter": "run_bundle",
                        "source_path": str(bundle_path),
                        "image_root": str(img_dir),
                    }
                ]
            }
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            work_dir = root / "d02_work"
            ing = build_inventory_from_manifest(manifest_path, workspace_dir=work_dir)
            self.assertEqual(ing["total_records"], 5)
            self.assertEqual(ing["eligible_records"], 4)

            inventory = load_inventory(work_dir / "sample_inventory.jsonl")
            tpl_csv = work_dir / "annotation_template.csv"
            export_annotation_template(inventory, csv_path=tpl_csv)

            # Fill annotations into exported template
            with tpl_csv.open("r", encoding="utf-8-sig", newline="") as tpl_handle:
                rows = list(csv.DictReader(tpl_handle))
            labels = ["correct", "false_premise", "unclear", "correct"]
            for row, lbl in zip(rows, labels):
                row["label"] = lbl
                row["reason"] = f"Lý do xác nhận {lbl}"
                row["evidence"] = f"Bằng chứng ảnh cho {row['sample_id']}"
                row["annotator_id"] = "annotator_1"
            filled_csv = work_dir / "filled.csv"
            with filled_csv.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

            imp = import_annotations(inventory, [filled_csv])
            self.assertEqual(imp["imported_count"], 4)
            for rec in inventory:
                if rec["eligible_for_annotation"]:
                    apply_review_decision(rec, decision="APPROVED", reviewer_id="reviewer_1")
            save_inventory(inventory, work_dir / "sample_inventory.jsonl")

            res = run_split_and_audit(work_dir, eval_ratio=0.5, seed=42)
            self.assertTrue(res["leakage_report"]["passed"])

            src_rep = read_json(Path(res["report_paths"]["source_inventory_report"]))
            qual_rep = read_json(Path(res["report_paths"]["data_quality_report"]))
            ann_rep = read_json(Path(res["report_paths"]["annotation_report"]))
            split_rep = read_json(Path(res["report_paths"]["split_report"]))
            gate_rep = read_json(Path(res["report_paths"]["quality_gate_report"]))

            self.assertEqual(src_rep["counts"]["samples"], 5)
            self.assertEqual(qual_rep["counts"]["eligible_samples"], 4)
            self.assertEqual(qual_rep["counts"]["missing_response"], 1)
            self.assertEqual(ann_rep["counts"]["approved"], 4)
            self.assertEqual(split_rep["prompt_dev"]["samples"] + split_rep["evaluation"]["samples"], 4)
            self.assertTrue(gate_rep["all_passed"])


if __name__ == "__main__":
    unittest.main()
