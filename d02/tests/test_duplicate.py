"""Unit tests for image identity and cross-source duplicate detection."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from d02.worker.adapters.base import RawRecord
from d02.worker.deduplicate import detect_duplicates
from d02.worker.image_identity import resolve_image_identity
from d02.worker.normalize import normalize_record
from d02.worker.registry import SourceEntry

DEMO_JAR = Path(__file__).resolve().parents[2] / "apps/web/public/demo/jar.png"


class TestDuplicateDetection(unittest.TestCase):
    def test_same_image_different_filename_model_dataset_question_and_exact_dup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_dir = Path(tmp)
            img_a = img_dir / "photo_a.png"
            img_b = img_dir / "renamed_copy.png"
            shutil.copyfile(DEMO_JAR, img_a)
            shutil.copyfile(DEMO_JAR, img_b)

            src_a = SourceEntry(
                source_id="src-a",
                adapter="run_bundle",
                source_path=str(img_dir / "a.json"),
                file_type="json",
                dataset_id="mmhal",
                model_id="qwen3",
                run_id="run-a",
                image_root=str(img_dir),
            )
            src_b = SourceEntry(
                source_id="src-b",
                adapter="pope",
                source_path=str(img_dir / "b.json"),
                file_type="json",
                dataset_id="pope",
                model_id="smolvlm2",
                run_id="run-b",
                image_root=str(img_dir),
            )

            r1 = normalize_record(
                RawRecord("src-a", "a.json", run_id="run-a", sample_id="s1", image_ref="photo_a.png", question="Q1?", response="R1", inference_status="completed", metadata={"k": 1}),
                src_a,
            )
            r1_dup = normalize_record(
                RawRecord("src-a", "a.json", run_id="run-a", sample_id="s1", image_ref="photo_a.png", question="Q1?", response="R1", inference_status="completed", metadata={"k": 1}),
                src_a,
            )
            r2 = normalize_record(
                RawRecord("src-b", "b.json", run_id="run-b", sample_id="s2", image_ref="renamed_copy.png", question="Q2?", response="R2", inference_status="completed", metadata={"k": 2}),
                src_b,
            )
            r3_missing = normalize_record(
                RawRecord("src-b", "b.json", run_id="run-b", sample_id="s3", image_ref="photo_a_missing.png", question="Q3?", response="R3", inference_status="completed", metadata={"k": 3}),
                src_b,
            )

            for rec, src in ((r1, src_a), (r1_dup, src_a), (r2, src_b), (r3_missing, src_b)):
                resolve_image_identity(rec, source=src)

            self.assertEqual(r1["image_verification_status"], "verified")
            self.assertEqual(r1["image_sha256"], r2["image_sha256"])
            self.assertEqual(r3_missing["image_verification_status"], "missing_file")
            self.assertIsNone(r3_missing["image_identity_key"])

            summary = detect_duplicates([r1, r1_dup, r2, r3_missing])
            self.assertEqual(summary["exact_duplicate_uids"], ["run-a::s1"])
            self.assertIn("exact_duplicate", r1["duplicate_flags"])
            self.assertIn("same_image_different_sample", r2["duplicate_flags"])
            self.assertIn("same_image_different_model", r2["duplicate_flags"])
            self.assertIn("same_image_different_dataset", r2["duplicate_flags"])
            self.assertIn("same_image_different_question", r2["duplicate_flags"])

    def test_flattened_path_extensionless_stem_and_text_only_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_dir = Path(tmp)
            shutil.copyfile(DEMO_JAR, img_dir / "VS_chart_11_1.png")
            shutil.copyfile(DEMO_JAR, img_dir / "COCO_val2014_000000000001.png")

            src_hb = SourceEntry(
                source_id="src-hb",
                adapter="hallusion_bench",
                source_path=str(img_dir / "hb.json"),
                file_type="json",
                dataset_id="hb",
                model_id="smol",
                run_id="r-hb",
                image_root=str(img_dir),
            )
            src_pope = SourceEntry(
                source_id="src-pope",
                adapter="pope",
                source_path=str(img_dir / "pope.jsonl"),
                file_type="jsonl",
                dataset_id="pope",
                model_id="phi4",
                run_id="r-pope",
                image_root=str(img_dir),
            )

            rec_hb_img = normalize_record(
                RawRecord("src-hb", "hb.json", run_id="r-hb", sample_id="h1", image_ref="./VS/chart/11_1.png", question="Q?", response="Yes", inference_status="completed"),
                src_hb,
            )
            rec_hb_txt = normalize_record(
                RawRecord("src-hb", "hb.json", run_id="r-hb", sample_id="h2", image_ref=None, question="Text?", response="No", inference_status="completed", metadata={"modality": "text_only"}),
                src_hb,
            )
            rec_pope = normalize_record(
                RawRecord("src-pope", "pope.jsonl", run_id="r-pope", sample_id="1", image_ref="COCO_val2014_000000000001", question="Q?", response="Yes", inference_status="completed"),
                src_pope,
            )

            for rec, src in ((rec_hb_img, src_hb), (rec_hb_txt, src_hb), (rec_pope, src_pope)):
                resolve_image_identity(rec, source=src)

            self.assertEqual(rec_hb_img["image_verification_status"], "verified")
            self.assertTrue(str(rec_hb_img["resolved_image_path"]).endswith("VS_chart_11_1.png"))
            self.assertEqual(rec_hb_txt["image_verification_status"], "not_applicable")
            self.assertEqual(rec_pope["image_verification_status"], "verified")
            self.assertTrue(str(rec_pope["resolved_image_path"]).endswith("COCO_val2014_000000000001.png"))


if __name__ == "__main__":
    unittest.main()
