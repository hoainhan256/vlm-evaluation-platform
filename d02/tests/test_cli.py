"""CLI integration tests for worker.d02.cli."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from d02.worker.cli import main
from d02.worker.config import read_json, read_jsonl


def _create_distinct_png(path: Path, idx: int) -> None:
    im = Image.new("RGB", (48, 48), color=(40 * idx, 80, 180 - 20 * idx))
    draw = ImageDraw.Draw(im)
    draw.rectangle([4 + idx * 3, 4, 24 + idx * 3, 40], fill=(255, 255, 255))
    im.save(path)


class TestD02Cli(unittest.TestCase):
    def test_cli_end_to_end_and_all_pending_skips_disputed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            img_dir.mkdir()
            for i in range(1, 5):
                _create_distinct_png(img_dir / f"img_{i}.png", i)

            bundle = {
                "schema_version": "1.0",
                "run_id": "cli-run-01",
                "source": "imported",
                "model": {"id": "m1", "label": "Model 1"},
                "dataset": {"id": "ds1", "label": "Dataset 1"},
                "status": "completed",
                "progress": {"requested": 4, "outputs": 4},
                "benchmark": None,
                "samples": [
                    {
                        "sample_id": f"s{i}",
                        "question": f"Q{i}?",
                        "image_ref": f"img_{i}.png",
                        "reference": f"GT{i}",
                        "metadata": {"idx": i},
                        "status": "completed",
                        "response": f"Ans{i}",
                        "evaluation": None,
                        "findings": [],
                    }
                    for i in range(1, 5)
                ],
            }
            bundle_path = root / "bundle.json"
            bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

            manifest_path = root / "manifest.json"
            work_dir = root / "work"

            self.assertEqual(main(["list-adapters"]), 0)
            self.assertEqual(
                main(
                    [
                        "register-source",
                        "--manifest",
                        str(manifest_path),
                        "--source-id",
                        "cli-src",
                        "--adapter",
                        "run_bundle",
                        "--source-path",
                        str(bundle_path),
                        "--image-root",
                        str(img_dir),
                    ]
                ),
                0,
            )
            self.assertEqual(
                main(["ingest", "--manifest", str(manifest_path), "--workspace", str(work_dir)]),
                0,
            )
            self.assertEqual(main(["export-template", "--workspace", str(work_dir)]), 0)

            tpl_csv = work_dir / "annotation_template.csv"
            with tpl_csv.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))

            ann1 = root / "ann1.csv"
            labels = ["correct", "false_premise", "unclear", "correct"]
            for row, lbl in zip(rows, labels):
                row["label"] = lbl
                row["reason"] = f"Lý do {lbl}"
                row["evidence"] = f"Ảnh {row['image_ref']} xác nhận {lbl}"
                row["annotator_id"] = "a1"
            with ann1.open("w", encoding="utf-8-sig", newline="") as handle:
                w = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

            # Second annotator disagrees on s4 only -> s4 becomes DISPUTED
            ann2 = root / "ann2.csv"
            disputed_row = dict(rows[3])
            disputed_row["label"] = "false_premise"
            disputed_row["reason"] = "Bất đồng"
            disputed_row["evidence"] = "Chi tiết khác"
            disputed_row["annotator_id"] = "a2"
            with ann2.open("w", encoding="utf-8-sig", newline="") as handle:
                w = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerow(disputed_row)

            self.assertEqual(
                main(["import-annotations", "--workspace", str(work_dir), "--files", str(ann1), str(ann2)]),
                0,
            )
            # --all-pending approves s1..s3 and leaves DISPUTED s4 unapproved
            self.assertEqual(
                main(
                    [
                        "review",
                        "--workspace",
                        str(work_dir),
                        "--all-pending",
                        "--decision",
                        "APPROVED",
                        "--reviewer-id",
                        "lead",
                    ]
                ),
                0,
            )
            inv = read_jsonl(work_dir / "sample_inventory.jsonl")
            by_sid = {r["sample_id"]: r for r in inv}
            self.assertEqual(by_sid["s1"]["review_status"], "APPROVED")
            self.assertEqual(by_sid["s4"]["review_status"], "DISPUTED")

            # Adjudicate s4 explicitly
            self.assertEqual(
                main(
                    [
                        "review",
                        "--workspace",
                        str(work_dir),
                        "--record-uid",
                        "cli-run-01::s4",
                        "--decision",
                        "APPROVED",
                        "--reviewer-id",
                        "lead",
                        "--final-label",
                        "correct",
                        "--final-reason",
                        "Phân xử cuối cùng",
                        "--final-evidence",
                        "Ảnh img_4.png khớp câu trả lời",
                    ]
                ),
                0,
            )

            self.assertEqual(main(["check-readiness", "--workspace", str(work_dir)]), 0)
            self.assertEqual(
                main(["split", "--workspace", str(work_dir), "--eval-ratio", "0.5", "--seed", "12"]),
                0,
            )
            self.assertEqual(
                main(
                    [
                        "check-leakage",
                        "--prompt-dev",
                        str(work_dir / "splits" / "prompt_dev.jsonl"),
                        "--evaluation",
                        str(work_dir / "splits" / "evaluation.jsonl"),
                    ]
                ),
                0,
            )
            self.assertEqual(main(["report", "--workspace", str(work_dir)]), 0)

            gate = read_json(work_dir / "reports" / "quality_gate_report.json")
            self.assertTrue(gate["all_passed"])


if __name__ == "__main__":
    unittest.main()
