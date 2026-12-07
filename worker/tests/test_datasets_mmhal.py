import json
import tempfile
import unittest
from pathlib import Path

from worker.datasets import (
    DatasetValidationError,
    get_dataset_adapter,
    list_dataset_adapters,
    list_dataset_descriptors,
)


class MMHalAdapterTests(unittest.TestCase):
    def test_loads_template_zero_based_ignores_empty_model_answer_and_early_filters_before_disk_check(self) -> None:
        rows = [
            {
                "image_id": "7206072054",
                "image_src": "https://farm8.staticflickr.com/7085/7206072054_c53d53b97d_o.jpg?download=1",
                "image_content": ["bench", "park"],
                "question_type": "adversarial",
                "question_topic": "object",
                "question": "Who is sitting on the bench?",
                "gt_answer": "No one is sitting on the bench.",
                "model_answer": "",
            },
            {
                "image_id": "8123456789",
                "image_src": "https://live.staticflickr.com/123/8123456789_abc.jpg",
                "image_content": ["jar"],
                "question_type": "attribute",
                "question_topic": "color",
                "question": "What color is the lid?",
                "gt_answer": "Silver.",
                "model_answer": "Gold.",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "response_template.json"
            src.write_text(json.dumps(rows), encoding="utf-8")
            img_dir = root / "artifacts" / "datasets" / "mmhal" / "images"
            img_dir.mkdir(parents=True)
            # Only create image for sample 001 — early filtering must skip checking 000!
            (img_dir / "8123456789_abc.jpg").write_bytes(b"\xff\xd8\xff\xd9")

            adapter = get_dataset_adapter("mmhal")
            loaded = adapter.load_dataset(
                src,
                artifact_root=root / "artifacts",
                sample_ids=["mmhal-001"],
                require_images=True,
            )
            self.assertEqual(loaded.info.id, "mmhal")
            self.assertEqual(loaded.info.label, "MMHal-Bench")
            self.assertTrue(loaded.info.revision.startswith("sha256:"))
            self.assertEqual([s.sample_id for s in loaded.samples], ["mmhal-001"])
            self.assertEqual(loaded.samples[0].image_ref, "datasets/mmhal/images/8123456789_abc.jpg")
            self.assertTrue(loaded.samples[0].image_path.is_file())
            self.assertNotIn("model_answer", loaded.samples[0].metadata)
            self.assertEqual(loaded.samples[0].metadata["source_index"], 1)
            self.assertEqual(loaded.samples[0].reference, "Silver.")

            # Preserves caller's requested sample_ids order
            ordered = adapter.load(src, sample_ids=["mmhal-001", "mmhal-000"])
            self.assertEqual([s.sample_id for s in ordered], ["mmhal-001", "mmhal-000"])
            self.assertEqual(
                ordered[1].image_ref,
                "datasets/mmhal/images/7206072054_c53d53b97d_o.jpg",
            )

            # Evaluation map for B06
            eval_map = adapter.load_evaluation_map(src, sample_ids=["mmhal-000"])
            self.assertEqual(eval_map["mmhal-000"].reference, "No one is sitting on the bench.")
            self.assertEqual(eval_map["mmhal-000"].metadata["image_content"], ["bench", "park"])

            self.assertIn("mmhal", list_dataset_adapters())
            self.assertTrue(any(d.id == "mmhal" and not d.supports_text_only for d in list_dataset_descriptors()))

    def test_handles_numeric_0based_vs_1based_ids_and_explicit_sample_id_and_image_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = root / "raw_images"
            imgs.mkdir()
            (imgs / "a.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            (imgs / "b.jpg").write_bytes(b"\xff\xd8\xff\xd9")

            # 1-based sparse IDs matching B04 pilot (1, 17)
            one_based = root / "one_based.json"
            one_based.write_text(
                json.dumps(
                    [
                        {"id": 1, "image_filename": "a.jpg", "question": "Q1?", "gt_answer": "A1"},
                        {"id": 17, "image_filename": "b.jpg", "question": "Q17?", "gt_answer": "A17"},
                    ]
                ),
                encoding="utf-8",
            )
            adapter = get_dataset_adapter("mmhal")
            s_1based = adapter.load(one_based, image_dir=imgs, require_images=True)
            self.assertEqual([s.sample_id for s in s_1based], ["mmhal-001", "mmhal-017"])
            self.assertEqual(s_1based[0].image_path, imgs / "a.jpg")

            # Preserve numeric IDs (0, 1 -> mmhal-000, mmhal-001)
            zero_based = root / "zero_based.json"
            zero_based.write_text(
                json.dumps(
                    [
                        {"id": 0, "image_filename": "a.jpg", "question": "Q0?", "gt_answer": "A0"},
                        {"id": 1, "image_filename": "b.jpg", "question": "Q1?", "gt_answer": "A1"},
                    ]
                ),
                encoding="utf-8",
            )
            s_0based = adapter.load(zero_based)
            self.assertEqual([s.sample_id for s in s_0based], ["mmhal-000", "mmhal-001"])

    def test_rejects_unknown_sample_id_missing_image_or_unknown_adapter(self) -> None:
        with self.assertRaises(DatasetValidationError):
            get_dataset_adapter("nonexistent")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "mmhal.json"
            src.write_text(
                json.dumps([{"image_src": "https://x/a.jpg", "question": "Q?", "gt_answer": "A"}]),
                encoding="utf-8",
            )
            adapter = get_dataset_adapter("mmhal")
            with self.assertRaisesRegex(DatasetValidationError, "mmhal-999"):
                adapter.load(src, sample_ids=["mmhal-999"])
            with self.assertRaises(DatasetValidationError):
                adapter.load(src, artifact_root=root, require_images=True)

    def test_empty_sample_id_with_zero_id_and_unsupported_strategies_rejected(self) -> None:
        adapter = get_dataset_adapter("mmhal")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "mmhal_blank_sid.json"
            src.write_text(
                json.dumps(
                    [
                        {"sample_id": "", "id": 0, "image_filename": "a.jpg", "question": "Q0?", "gt_answer": "A0"},
                        {"sample_id": "", "id": 1, "image_filename": "b.jpg", "question": "Q1?", "gt_answer": "A1"},
                    ]
                ),
                encoding="utf-8",
            )
            samples = adapter.load(src)
            self.assertEqual([s.sample_id for s in samples], ["mmhal-000", "mmhal-001"])

            with self.assertRaisesRegex(DatasetValidationError, "strategies"):
                adapter.load(src, strategies=["adversarial"])

    def test_reference_fallback_rejects_boolean_and_skips_uppercase_http_image_path(self) -> None:
        adapter = get_dataset_adapter("mmhal")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "mmhal_refs.json"
            src.write_text(
                json.dumps(
                    [
                        {
                            "image_path": "HTTPS://example.com/ignored.jpg",
                            "image_filename": "001.jpg",
                            "question": "Q1?",
                            "gt_answer": "   ",
                            "reference": "Fallback answer.",
                        },
                        {
                            "image_filename": "002.jpg",
                            "question": "Q2?",
                            "gt_answer": "",
                        },
                    ]
                ),
                encoding="utf-8",
            )
            samples = adapter.load(src)
            self.assertEqual(samples[0].image_ref, "datasets/mmhal/images/001.jpg")
            self.assertEqual(samples[0].reference, "Fallback answer.")
            self.assertIsNone(samples[1].reference)

            bad_bool = root / "mmhal_bool.json"
            bad_bool.write_text(
                json.dumps([{"image_filename": "001.jpg", "question": "Q?", "gt_answer": True}]),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(DatasetValidationError, "Boolean"):
                adapter.load(bad_bool)


if __name__ == "__main__":
    unittest.main()
