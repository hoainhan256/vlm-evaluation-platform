import json
import tempfile
from time import perf_counter
import unittest
from pathlib import Path

from worker.datasets import DatasetValidationError, get_dataset_adapter


class POPEAdapterTests(unittest.TestCase):
    def test_loads_jsonl_named_dot_json_skips_unselected_splits_and_strips_answer_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pope_dir = Path(tmp) / "pope"
            pope_dir.mkdir()
            # Official RUCAIBox/POPE uses .json extension with JSONL lines
            (pope_dir / "coco_pope_random.json").write_text(
                '{"question_id": 1, "image": "COCO_1.jpg", "text": "Is there a dog?", "label": "Yes"}\n'
                '{"question_id": 2, "image": "COCO_2.jpg", "text": "Is there a cat?", "answer": "NO"}\n',
                encoding="utf-8",
            )
            # Corrupted file in an unselected strategy must not even be opened when strategies=['random']
            (pope_dir / "coco_pope_adversarial.json").write_text("NOT VALID JSON", encoding="utf-8")

            adapter = get_dataset_adapter("pope")
            loaded = adapter.load_dataset(pope_dir, strategies=["random"])
            self.assertEqual(loaded.info.id, "pope")
            self.assertTrue(loaded.info.revision.startswith("sha256:"))
            samples = loaded.samples
            self.assertEqual([s.sample_id for s in samples], ["pope-random-1", "pope-random-2"])
            self.assertEqual([s.reference for s in samples], ["yes", "no"])
            self.assertEqual(samples[0].image_ref, "datasets/pope/images/COCO_1.jpg")
            self.assertEqual(samples[0].metadata, {"strategy": "random", "question_id": 1, "image_name": "COCO_1.jpg"})
            self.assertNotIn("label", samples[0].metadata)
            self.assertNotIn("answer", samples[1].metadata)

    def test_infers_strategy_filter_from_sample_ids_and_orders_directory_deterministically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pope_dir = Path(tmp) / "pope"
            pope_dir.mkdir()
            (pope_dir / "coco_pope_adversarial.json").write_text(
                json.dumps({"question_id": 1, "image": "COCO_a.jpg", "text": "Q?", "label": "no"}) + "\n",
                encoding="utf-8",
            )
            (pope_dir / "coco_pope_popular.json").write_text(
                json.dumps({"question_id": 7, "image": "COCO_7.jpg", "text": "Is there a bus?", "label": "yes"}) + "\n",
                encoding="utf-8",
            )
            (pope_dir / "coco_pope_random.json").write_text(
                json.dumps({"question_id": 1, "image": "COCO_r.jpg", "text": "Q?", "label": "yes"}) + "\n",
                encoding="utf-8",
            )

            adapter = get_dataset_adapter("pope")
            # Full directory loads in random -> popular -> adversarial order
            full = adapter.load(pope_dir)
            self.assertEqual(
                [s.sample_id for s in full],
                ["pope-random-1", "pope-popular-7", "pope-adversarial-1"],
            )

            # Corrupt random file and verify sample_ids=['pope-popular-7'] prunes random & adversarial
            (pope_dir / "coco_pope_random.json").write_text("BROKEN UNSELECTED FILE", encoding="utf-8")
            subset = adapter.load(pope_dir, sample_ids=["pope-popular-7"])
            self.assertEqual([s.sample_id for s in subset], ["pope-popular-7"])

    def test_streams_9000_pope_rows_with_early_subset_fast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pope_dir = Path(tmp) / "pope9k"
            pope_dir.mkdir()
            for strategy in ("random", "popular", "adversarial"):
                lines = [
                    json.dumps(
                        {
                            "question_id": qid,
                            "image": f"COCO_{qid:06d}.jpg",
                            "text": "Is there an object in the image?",
                            "label": "yes" if qid % 2 else "no",
                        }
                    )
                    for qid in range(1, 3001)
                ]
                (pope_dir / f"coco_pope_{strategy}.json").write_text("\n".join(lines) + "\n", encoding="utf-8")

            adapter = get_dataset_adapter("pope")
            started = perf_counter()
            picked = adapter.load(
                pope_dir,
                artifact_root=Path(tmp) / "artifacts",
                sample_ids=["pope-adversarial-2999", "pope-adversarial-1"],
                require_images=False,
            )
            elapsed = perf_counter() - started
            self.assertEqual([s.sample_id for s in picked], ["pope-adversarial-2999", "pope-adversarial-1"])
            self.assertLess(elapsed, 1.0)

    def test_rejects_invalid_binary_label_unknown_strategy_or_missing_strategy(self) -> None:
        adapter = get_dataset_adapter("pope")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_label = root / "coco_pope_random.json"
            bad_label.write_text('{"question_id": 1, "image": "a.jpg", "text": "Q?", "label": "uncertain"}\n', encoding="utf-8")
            with self.assertRaisesRegex(DatasetValidationError, "yes.*no|reference|label"):
                adapter.load(bad_label)

            no_strat = root / "mystery.json"
            no_strat.write_text('{"question_id": 1, "image": "a.jpg", "text": "Q?", "label": "yes"}\n', encoding="utf-8")
            with self.assertRaisesRegex(DatasetValidationError, "strategy"):
                adapter.load(no_strat)

            with self.assertRaisesRegex(DatasetValidationError, "strategy"):
                adapter.load(bad_label, strategies=["invalid_split"])

    def test_rejects_non_scalar_question_id(self) -> None:
        adapter = get_dataset_adapter("pope")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for bad_qid in ([1], 1.5, {"id": 1}):
                with self.subTest(bad_qid=bad_qid):
                    bad_file = root / "coco_pope_random.json"
                    bad_file.write_text(
                        json.dumps({"question_id": bad_qid, "image": "a.jpg", "text": "Q?", "label": "yes"}) + "\n",
                        encoding="utf-8",
                    )
                    with self.assertRaisesRegex(DatasetValidationError, "question_id"):
                        adapter.load(bad_file)


if __name__ == "__main__":
    unittest.main()
