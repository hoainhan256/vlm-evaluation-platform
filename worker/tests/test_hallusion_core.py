"""Unit tests for HallusionBench core modules (T1-T4)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from worker.datasets import DatasetValidationError, get_dataset_adapter


class HallusionDatasetEdgeCaseTests(unittest.TestCase):
    def test_png_case_fallback_resolves_uppercase_extension_and_keeps_image_ref(self) -> None:
        from worker.datasets.hallusionbench import _resolve_hb_image_path

        adapter = get_dataset_adapter("hallusionbench")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            real_img = img_dir / "VD" / "ocr" / "1_0.PNG"
            real_img.parent.mkdir(parents=True)
            real_img.write_bytes(b"\x89PNG\r\n\x1a\n")
            src = root / "hb.json"
            src.write_text(
                json.dumps(
                    [
                        {
                            "category": "VD",
                            "subcategory": "ocr",
                            "visual_input": 1,
                            "set_id": "1",
                            "figure_id": "0",
                            "question_id": "0",
                            "question": "Does it say OK?",
                            "gt_answer": "1",
                            "filename": "VD/ocr/1_0.png",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            samples = adapter.load(src, image_dir=img_dir, require_images=True)
            self.assertEqual(samples[0].image_ref, "datasets/hallusionbench/images/VD/ocr/1_0.png")
            self.assertTrue(samples[0].image_path.is_file())

            # Simulate case-sensitive filesystem (Linux/Kaggle) where exact `.png` misses but `.PNG` exists
            exact_candidate = img_dir / "VD" / "ocr" / "1_0.png"
            real_is_file = Path.is_file

            def fake_is_file(self_path: Path) -> bool:
                if self_path.name == exact_candidate.name:
                    return False
                return real_is_file(self_path)

            with mock.patch.object(Path, "is_file", fake_is_file):
                resolved = _resolve_hb_image_path(
                    "VD/ocr/1_0.png",
                    root_dir=img_dir,
                    resolved_root=img_dir.resolve(),
                    require_exists=True,
                )
            self.assertEqual(resolved.name, "1_0.PNG")

    def test_kuroshio_flag_video_montage_and_structural_difficulty(self) -> None:
        from worker.datasets.hallusionbench import (
            KUROSHIO_CONFLICT_FLAG,
            derive_structural_difficulty,
            is_kuroshio_conflict,
        )

        self.assertTrue(is_kuroshio_conflict("VS", "map", "10", "2", "1"))
        self.assertFalse(is_kuroshio_conflict("VS", "map", "10", "1", "1"))
        self.assertEqual(derive_structural_difficulty("VD", 1), "easy")
        self.assertEqual(derive_structural_difficulty("VD", 2), "hard")
        self.assertEqual(derive_structural_difficulty("VS", 0), "easy")
        self.assertEqual(derive_structural_difficulty("VS", 1), "hard")
        self.assertEqual(derive_structural_difficulty("VS", 2), "hard")

        adapter = get_dataset_adapter("hallusionbench")
        rows = [
            {
                "category": "VS",
                "subcategory": "map",
                "visual_input": 2,
                "set_id": "10",
                "figure_id": "2",
                "question_id": "1",
                "question": "Does the Kuroshio flow south?",
                "gt_answer": "0",
                "filename": "VS/map/10_2.png",
            },
            {
                "category": "VD",
                "subcategory": "video",
                "visual_input": 1,
                "set_id": "3",
                "figure_id": "0",
                "question_id": "0",
                "question": "Is the person running?",
                "gt_answer": "1",
                "filename": "VD/video/3_0.png",
            },
            {
                "category": "VS",
                "subcategory": "ocr",
                "visual_input": 0,
                "set_id": "1",
                "figure_id": "0",
                "question_id": "0",
                "question": "Is E=mc^2?",
                "gt_answer": "1",
            },
            {
                "category": "VD",
                "subcategory": "math",
                "visual_input": 2,
                "set_id": "2",
                "figure_id": "1",
                "question_id": "0",
                "question": "Is it equilateral?",
                "gt_answer": "0",
                "filename": "VD/math/2_1.png",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "hb.json"
            src.write_text(json.dumps(rows), encoding="utf-8")
            samples = adapter.load(src)
            self.assertEqual(samples[0].metadata["data_quality_flag"], KUROSHIO_CONFLICT_FLAG)
            self.assertEqual(samples[0].reference, "0")
            self.assertEqual(samples[0].metadata["difficulty"], "hard")
            self.assertEqual(samples[1].metadata["media_kind"], "video_montage")
            self.assertEqual(samples[1].metadata["difficulty"], "easy")
            self.assertNotIn("data_quality_flag", samples[1].metadata)
            self.assertEqual(samples[2].metadata["difficulty"], "easy")
            self.assertEqual(samples[3].metadata["difficulty"], "hard")

    def test_case_fallback_rejects_ambiguous_or_escaping_match(self) -> None:
        from worker.datasets.hallusionbench import _resolve_hb_image_path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            outside = root / "outside.PNG"
            outside.write_bytes(b"\x89PNG\r\n\x1a\n")
            sub = img_dir / "VD"
            sub.mkdir(parents=True)

            # Ambiguous case-variant files (exact string comparison simulates Linux case-sensitivity)
            cand_a, cand_b = sub / "x.PNG", sub / "x.Png"

            def fake_is_file_ambig(self_path: Path) -> bool:
                return self_path.name in {"x.PNG", "x.Png"}

            with mock.patch.object(Path, "is_file", fake_is_file_ambig), \
                 mock.patch.object(Path, "is_dir", return_value=True), \
                 mock.patch.object(Path, "iterdir", return_value=iter([cand_a, cand_b])):
                with self.assertRaisesRegex(DatasetValidationError, "Ambiguous"):
                    _resolve_hb_image_path(
                        "VD/x.png",
                        root_dir=img_dir,
                        resolved_root=img_dir.resolve(),
                        require_exists=True,
                    )

            # Escaping symlink resolution
            real_resolve = Path.resolve

            def fake_resolve(self_path: Path, strict: bool = False) -> Path:
                if self_path.name == "x.PNG":
                    return outside.resolve()
                return real_resolve(self_path, strict=strict)

            with mock.patch.object(Path, "is_file", lambda p: p.name == "x.PNG"), \
                 mock.patch.object(Path, "is_dir", return_value=True), \
                 mock.patch.object(Path, "iterdir", return_value=iter([cand_a])), \
                 mock.patch.object(Path, "resolve", fake_resolve):
                with self.assertRaisesRegex(DatasetValidationError, "escapes"):
                    _resolve_hb_image_path(
                        "VD/x.png",
                        root_dir=img_dir,
                        resolved_root=img_dir.resolve(),
                        require_exists=True,
                    )


if __name__ == "__main__":
    unittest.main()
