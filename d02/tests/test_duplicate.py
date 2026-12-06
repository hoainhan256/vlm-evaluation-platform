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


if __name__ == "__main__":
    unittest.main()
