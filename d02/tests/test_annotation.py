"""Unit tests for annotation template export, import, validation, review, and Kappa."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from d02.worker.adapters.base import RawRecord
from d02.worker.annotation import export_annotation_template, import_annotations
from d02.worker.annotation_review import apply_review_decision, check_annotation_consistency
from d02.worker.inventory import build_inventory
from d02.worker.normalize import normalize_record
from d02.worker.registry import SourceEntry


def _make_sample(sid: str) -> dict:
    src = SourceEntry(source_id="s1", adapter="run_bundle", source_path="f.json", file_type="json", dataset_id="ds", model_id="m", run_id="r1")
    rec = normalize_record(
        RawRecord("s1", "f.json", run_id="r1", sample_id=sid, image_ref="jar.png", question=f"Question {sid}?", response=f"Answer {sid}.", inference_status="completed", metadata={"modality": "text_only"}),
        src,
    )
    return rec


class TestAnnotationWorkflow(unittest.TestCase):
    def test_valid_invalid_missing_fields_dispute_and_approval_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = build_inventory([_make_sample("s1"), _make_sample("s2"), _make_sample("s3"), _make_sample("s4")])
            tpl_csv = root / "template.csv"
            exp = export_annotation_template(records, csv_path=tpl_csv)
            self.assertEqual(exp["exported_count"], 4)

            # Annotator 1 fills s1 (correct), s2 (false_premise), s3 (unclear), plus invalid cases
            ann1 = root / "ann1.csv"
            with ann1.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["sample_id", "run_id", "label", "reason", "evidence", "annotator_id"])
                w.writerow(["s1", "r1", "correct", "Khớp ảnh hoàn toàn", "Chi tiết lọ rõ ràng trên ảnh", "ann_A"])
                w.writerow(["s2", "r1", "false_premise", "Câu hỏi sai tiền đề", "Không có nhãn trên thân lọ", "ann_A"])
                w.writerow(["s3", "r1", "unclear", "Ảnh bị che khuất", "Vùng bên trong lọ không nhìn rõ", "ann_A"])
                # Invalid label
                w.writerow(["s4", "r1", "wrong_label", "Lý do", "Bằng chứng", "ann_A"])
                # Missing reason & evidence
                w.writerow(["s4", "r1", "correct", "", "", "ann_A"])
                # Evidence equals model response (rejected)
                w.writerow(["s4", "r1", "correct", "Ok", "Answer s4.", "ann_A"])

            res1 = import_annotations(records, [ann1])
            self.assertEqual(res1["imported_count"], 3)
            self.assertEqual(res1["validation_error_count"], 3)

            # Approve s1
            apply_review_decision(records[0], decision="APPROVED", reviewer_id="lead_1", notes="Verified")
            self.assertEqual(records[0]["review_status"], "APPROVED")

            # Annotator 2 disagrees on s2 and tries to overwrite approved s1
            ann2 = root / "ann2.csv"
            with ann2.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["sample_id", "run_id", "label", "reason", "evidence", "annotator_id"])
                w.writerow(["s1", "r1", "false_premise", "Thử ghi đè", "Bằng chứng khác", "ann_B"])
                w.writerow(["s2", "r1", "correct", "Cho rằng đúng", "Nhìn thấy lọ thủy tinh", "ann_B"])
                w.writerow(["s3", "r1", "unclear", "Đồng ý chưa rõ", "Vùng tối không rõ", "ann_B"])

            res2 = import_annotations(records, [ann2])
            self.assertEqual(res2["blocked_approved"], 1)
            self.assertEqual(res2["disputed_count"], 1)
            self.assertEqual(records[0]["label"], "correct")  # Protected!
            self.assertEqual(records[1]["review_status"], "DISPUTED")
            self.assertEqual(len(records[1]["annotations_history"]), 2)

            consistency = check_annotation_consistency(records)
            self.assertEqual(consistency["disputed_count"], 1)
            kappa = consistency["inter_annotator_agreement"]
            self.assertEqual(kappa["status"], "available")
            self.assertEqual(kappa["pairs"][0]["status"], "computed")

            # Cannot approve DISPUTED record without choosing final_label
            with self.assertRaises(ValueError):
                apply_review_decision(records[1], decision="APPROVED", reviewer_id="lead_1")

            # Adjudicate DISPUTED s2
            apply_review_decision(
                records[1],
                decision="APPROVED",
                reviewer_id="lead_1",
                final_label="false_premise",
                final_reason="Phân xử cuối: câu hỏi gài nhãn giả",
                final_evidence="Quan sát ảnh không có nhãn",
            )
            self.assertEqual(records[1]["review_status"], "APPROVED")
            self.assertEqual(records[1]["label"], "false_premise")

    def test_kappa_not_applicable_when_single_annotator(self) -> None:
        rec = _make_sample("s1")
        build_inventory([rec])
        rec["annotations_history"] = [{"annotator_id": "only_one", "label": "correct"}]
        consistency = check_annotation_consistency([rec])
        self.assertEqual(consistency["inter_annotator_agreement"]["status"], "not_applicable")


if __name__ == "__main__":
    unittest.main()
