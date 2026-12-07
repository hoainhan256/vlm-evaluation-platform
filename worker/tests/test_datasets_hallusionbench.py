import json
import tempfile
import unittest
from pathlib import Path

from worker.datasets import DatasetValidationError, get_dataset_adapter, list_dataset_descriptors


class HallusionBenchAdapterTests(unittest.TestCase):
    def test_prevents_subcategory_and_vs_visual_input_collisions_and_nulls_text_only_image(self) -> None:
        rows = [
            {
                "category": "VD",
                "subcategory": "illusion",
                "visual_input": "1",
                "set_id": "0",
                "figure_id": "0",
                "question_id": "0",
                "question": "Are the two lines equal?",
                "gt_answer": "1",
                "gt_answer_details": "Equal length.",
                "filename": "./VD/illusion/0_0.png",
            },
            {
                "category": "VD",
                "subcategory": "math",
                "visual_input": 2,
                "set_id": "0",
                "figure_id": "0",
                "question_id": "0",
                "question": "Is the triangle equilateral?",
                "gt_answer": 0,
                "gt_answer_details": "Edited triangle is not equilateral.",
                "filename": r"VD\math\0_0.png",
            },
            {
                "category": "VS",
                "subcategory": "chart",
                "visual_input": "0",
                "set_id": "0",
                "figure_id": "0",
                "question_id": "0",
                "question": "What is 2 + 2?",
                "gt_answer": "1",
                "gt_answer_details": "No image control.",
                "filename": "./VS/chart/0_0.png",
            },
            {
                "category": "VS",
                "subcategory": "chart",
                "visual_input": "1",
                "set_id": "0",
                "figure_id": "0",
                "question_id": "0",
                "question": "What is 2 + 2 according to the chart?",
                "gt_answer": "0",
                "gt_answer_details": "Modified chart shows 5.",
                "filename": "./VS/chart/0_0.png",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "HallusionBench.json"
            src.write_text(json.dumps(rows), encoding="utf-8")

            adapter = get_dataset_adapter("hallusionbench")
            loaded = adapter.load_dataset(src, artifact_root=root / "artifacts")
            samples = loaded.samples

            self.assertEqual(loaded.info.id, "hallusionbench")
            self.assertTrue(
                any(d.id == "hallusionbench" and d.supports_text_only for d in list_dataset_descriptors())
            )
            self.assertEqual(
                [s.sample_id for s in samples],
                [
                    "hb-VD-illusion-0-0-0-v1",
                    "hb-VD-math-0-0-0-v2",
                    "hb-VS-chart-0-0-0-v0",
                    "hb-VS-chart-0-0-0-v1",
                ],
            )
            self.assertEqual(samples[0].metadata["group_id"], "VD-illusion-0")
            self.assertEqual(samples[0].metadata["question_group_id"], "VD-illusion-0-0")
            self.assertEqual(samples[0].metadata["figure_group_id"], "VD-illusion-0-0")
            self.assertEqual(samples[0].metadata["pair_key"], "VD-illusion-0-0")
            self.assertEqual(samples[0].metadata["figure_key"], "VD-illusion-0-0")
            self.assertEqual(samples[1].metadata["group_id"], "VD-math-0")
            self.assertEqual(samples[1].metadata["question_group_id"], "VD-math-0-0")
            self.assertEqual(samples[1].metadata["visual_input"], 2)
            self.assertEqual(samples[1].reference, "0")

            self.assertIsNone(samples[2].image_ref)
            self.assertIsNone(samples[2].image_path)
            self.assertEqual(samples[2].metadata["modality"], "text_only")
            self.assertEqual(samples[2].metadata["pair_key"], "VS-chart-0-0")
            self.assertNotIn("figure_key", samples[2].metadata)
            self.assertIsNone(samples[2].to_model_input().image_path)

            self.assertEqual(samples[3].image_ref, "datasets/hallusionbench/images/VS/chart/0_0.png")
            self.assertEqual(samples[3].metadata["modality"], "image_text")
            self.assertEqual(samples[3].metadata["figure_key"], "VS-chart-0-0")

            self.assertNotIn("gt_answer", samples[0].metadata)
            self.assertNotIn("gt_answer_details", samples[0].metadata)
            self.assertEqual(samples[0].to_evaluation_input().reference_details, "Equal length.")

    def test_require_images_allows_text_only_without_file_and_checks_visual_samples(self) -> None:
        adapter = get_dataset_adapter("hallusionbench")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            img_file = artifacts / "datasets" / "hallusionbench" / "images" / "VD" / "ocr" / "1_0.png"
            img_file.parent.mkdir(parents=True)
            img_file.write_bytes(b"\x89PNG\r\n\x1a\n")

            src = root / "hb.json"
            src.write_text(
                json.dumps(
                    [
                        {
                            "category": "VS",
                            "subcategory": "ocr",
                            "visual_input": 0,
                            "set_id": "1",
                            "figure_id": "0",
                            "question_id": "0",
                            "question": "Text only?",
                            "gt_answer": "1",
                            "filename": None,
                        },
                        {
                            "category": "VD",
                            "subcategory": "ocr",
                            "visual_input": 1,
                            "set_id": "1",
                            "figure_id": "0",
                            "question_id": "0",
                            "question": "Image question?",
                            "gt_answer": "0",
                            "filename": "VD/ocr/1_0.png",
                        },
                    ]
                ),
                encoding="utf-8",
            )
            samples = adapter.load(src, artifact_root=artifacts, require_images=True)
            self.assertIsNone(samples[0].image_path)
            self.assertEqual(samples[1].image_path, img_file)

    def test_rejects_missing_filename_on_visual_sample_or_invalid_gt_answer(self) -> None:
        adapter = get_dataset_adapter("hallusionbench")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            no_img = root / "no_img.json"
            no_img.write_text(
                json.dumps(
                    [
                        {
                            "category": "VD",
                            "subcategory": "math",
                            "visual_input": 1,
                            "set_id": "0",
                            "figure_id": "0",
                            "question_id": "0",
                            "question": "Missing image?",
                            "gt_answer": "1",
                            "filename": "",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(DatasetValidationError, "filename|image"):
                adapter.load(no_img)

            bad_gt = root / "bad_gt.json"
            bad_gt.write_text(
                json.dumps(
                    [
                        {
                            "category": "VS",
                            "subcategory": "math",
                            "visual_input": 0,
                            "set_id": "0",
                            "figure_id": "0",
                            "question_id": "0",
                            "question": "Bad gt?",
                            "gt_answer": "2",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(DatasetValidationError, "gt_answer|reference"):
                adapter.load(bad_gt)

    def test_question_group_id_fallback_without_subcategory(self) -> None:
        adapter = get_dataset_adapter("hallusionbench")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "hb_no_sub.json"
            src.write_text(
                json.dumps(
                    [
                        {
                            "category": "VS",
                            "subcategory": "",
                            "visual_input": 0,
                            "set_id": "2",
                            "figure_id": "3",
                            "question_id": "4",
                            "question": "No subcategory?",
                            "gt_answer": "1",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            samples = adapter.load(src)
            self.assertEqual(samples[0].sample_id, "hb-VS-2-3-4-v0")
            self.assertEqual(samples[0].metadata["group_id"], "VS-2")
            self.assertEqual(samples[0].metadata["question_group_id"], "VS-2-4")
            self.assertEqual(samples[0].metadata["figure_group_id"], "VS-2-3")
            self.assertEqual(samples[0].metadata["pair_key"], "VS-2-4")
            self.assertNotIn("figure_key", samples[0].metadata)

    def test_preserves_explicit_pair_figure_keys_and_normalizes_difficulty(self) -> None:
        adapter = get_dataset_adapter("hallusionbench")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "hb_custom_keys.json"
            src.write_text(
                json.dumps(
                    [
                        {
                            "category": "VD",
                            "subcategory": "illusion",
                            "visual_input": 1,
                            "set_id": "10",
                            "figure_id": "1",
                            "question_id": "0",
                            "question": "Custom keys?",
                            "gt_answer": "0",
                            "filename": "VD/illusion/10_1.png",
                            "pair_key": "custom-pair-10",
                            "figure_key": "custom-fig-10-1",
                            "difficulty": "  Hard ",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            samples = adapter.load(src)
            self.assertEqual(samples[0].metadata["pair_key"], "custom-pair-10")
            self.assertEqual(samples[0].metadata["figure_key"], "custom-fig-10-1")
            self.assertEqual(samples[0].metadata["difficulty"], "hard")


if __name__ == "__main__":
    unittest.main()
