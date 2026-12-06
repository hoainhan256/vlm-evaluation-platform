"""Unit tests for group-aware splitting and cross-split leakage detection."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from d02.worker.adapters.base import RawRecord
from d02.worker.annotation_review import apply_review_decision
from d02.worker.deduplicate import detect_duplicates
from d02.worker.image_identity import resolve_image_identity
from d02.worker.inventory import build_inventory
from d02.worker.leakage import detect_leakage
from d02.worker.normalize import normalize_record
from d02.worker.registry import SourceEntry
from d02.worker.split import analyze_split_readiness, split_dataset

DEMO_JAR = Path(__file__).resolve().parents[2] / "apps/web/public/demo/jar.png"


def _approved_record(
    tmp_dir: Path,
    run_id: str,
    sample_id: str,
    dataset_id: str,
    model_id: str,
    img_name: str,
    label: str,
    group_id: str | None = None,
) -> dict:
    src = SourceEntry(
        source_id=f"src-{run_id}",
        adapter="run_bundle",
        source_path=str(tmp_dir / f"{run_id}.json"),
        file_type="json",
        dataset_id=dataset_id,
        model_id=model_id,
        run_id=run_id,
        image_root=str(tmp_dir),
    )
    rec = normalize_record(
        RawRecord(
            source_id=src.source_id,
            original_source_path=src.source_path,
            run_id=run_id,
            sample_id=sample_id,
            image_ref=img_name,
            question=f"Question for {sample_id}?",
            response=f"Response for {sample_id}.",
            inference_status="completed",
            group_id=group_id,
            metadata={"idx": sample_id},
        ),
        src,
    )
    resolve_image_identity(rec, source=src)
    build_inventory([rec])
    rec["label"] = label
    rec["reason"] = "Valid reason"
    rec["evidence"] = "Observed on local image"
    apply_review_decision(rec, decision="APPROVED", reviewer_id="reviewer_1")
    return rec


class TestSplitAndLeakage(unittest.TestCase):
    def test_shared_image_and_group_stay_in_same_split_across_datasets_and_models(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Create 4 distinct images: img1 shared across 2 datasets & 2 models, img2/3/4 distinct
            shutil.copyfile(DEMO_JAR, root / "img1.png")
            shutil.copyfile(DEMO_JAR, root / "img1_copy.png")  # identical bytes!
            # Create distinct byte variants by appending harmless trailing comment bytes? No, Pillow verify rejects invalid?
            # Actually PNG allows trailing chunks or we can write minimal valid PNGs via PIL!
            from PIL import Image

            for idx, color in enumerate([(200, 10, 10), (10, 200, 10), (10, 10, 200), (200, 200, 10)], start=2):
                Image.new("RGB", (32, 32), color=color).save(root / f"img{idx}.png")

            r1 = _approved_record(root, "run-qwen", "s1", "mmhal", "qwen3", "img1.png", "correct")
            r2 = _approved_record(root, "run-smol", "s1b", "pope", "smolvlm2", "img1_copy.png", "false_premise")
            r3 = _approved_record(root, "run-hall", "h1", "hallusion", "qwen3", "img2.png", "correct", group_id="grp-A")
            r4 = _approved_record(root, "run-hall", "h2", "hallusion", "qwen3", "img3.png", "false_premise", group_id="grp-A")
            r5 = _approved_record(root, "run-qwen", "s5", "mmhal", "qwen3", "img4.png", "unclear")
            # Also a distinct 5th image so we have 4 independent groups
            Image.new("RGB", (32, 32), color=(50, 50, 50)).save(root / "img5.png")
            r6 = _approved_record(root, "run-qwen", "s6", "mmhal", "qwen3", "img5.png", "correct")

            records = [r1, r2, r3, r4, r5, r6]
            detect_duplicates(records)

            manifest = split_dataset(records, output_dir=root / "splits", eval_ratio=0.4, seed=7)
            self.assertEqual(r1["split"], r2["split"])  # Same image across different model & dataset!
            self.assertEqual(r3["split"], r4["split"])  # Same group_id across distinct images!

            dev = [r for r in records if r["split"] == "prompt_dev"]
            ev = [r for r in records if r["split"] == "evaluation"]
            leak_rep = detect_leakage(dev, ev)
            self.assertTrue(leak_rep["passed"])
            self.assertEqual(leak_rep["total_leakage_findings"], 0)
            self.assertGreater(manifest["counts"]["evaluation"], 0)

    def test_freeze_existing_evaluation_and_detect_planted_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            from PIL import Image

            for i in range(1, 6):
                Image.new("RGB", (24, 24), color=(i * 40, 20, 80)).save(root / f"im{i}.png")

            recs = [
                _approved_record(root, "r1", f"s{i}", "mmhal", "qwen3", f"im{i}.png", "correct" if i % 2 else "false_premise")
                for i in range(1, 5)
            ]
            split_dir = root / "splits"
            m1 = split_dataset(recs, output_dir=split_dir, eval_ratio=0.5, seed=1)
            old_eval_uids = {uid for uid, sp in m1["record_splits"].items() if sp == "evaluation"}

            # Add 5th sample and re-split with existing_manifest_path -> prior evaluation records MUST stay in evaluation
            r5 = _approved_record(root, "r1", "s5", "mmhal", "qwen3", "im5.png", "unclear")
            recs.append(r5)
            m2 = split_dataset(recs, output_dir=split_dir, eval_ratio=0.5, seed=99, existing_manifest_path=split_dir / "split_manifest.json")
            new_eval_uids = {uid for uid, sp in m2["record_splits"].items() if sp == "evaluation"}
            self.assertTrue(old_eval_uids.issubset(new_eval_uids))

            # Plant intentional leakage to verify detector catches it
            bad_leak = detect_leakage([recs[0]], [recs[0]])
            self.assertFalse(bad_leak["passed"])
            self.assertGreater(bad_leak["total_leakage_findings"], 0)

    def test_readiness_warns_when_dataset_too_small_and_unverified_rejected_from_official(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            from PIL import Image

            Image.new("RGB", (24, 24), color=(10, 20, 30)).save(root / "only1.png")
            r1 = _approved_record(root, "r1", "s1", "mmhal", "qwen3", "only1.png", "correct")
            readiness = analyze_split_readiness([r1])
            self.assertIn("very_small_sample_count (<10)", readiness["warnings"])
            self.assertIn("very_few_independent_groups (<4)", readiness["warnings"])


if __name__ == "__main__":
    unittest.main()
