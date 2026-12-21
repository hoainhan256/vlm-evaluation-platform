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


class HallusionSchemaTests(unittest.TestCase):
    def _valid_contract_a(self, **overrides: object) -> dict:
        base = {
            "run_id": "hb-run-001",
            "model_id": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
            "model_revision": "be92141c8d0ceb98596a923c308ac2bbb4a7c466",
            "dataset_revision": "sha256:abcdef123456",
            "sample_id": "hb-VS-ocr-1-1-0-v1",
            "pair_key": "VS-ocr-1-0",
            "figure_key": "VS-ocr-1-1",
            "group_id": "VS-ocr-1",
            "set_id": "1",
            "figure_id": "1",
            "question_id": "0",
            "category": "VS",
            "subcategory": "ocr",
            "visual_input": 1,
            "difficulty": "hard",
            "question": "Does the equation read E=mc^2?",
            "image_ref": "datasets/hallusionbench/images/VS/ocr/1_1.png",
            "image_sha256": "a" * 64,
            "data_quality_flag": None,
            "status": "completed",
            "error": None,
            "prompt": "Does the equation read E=mc^2?\nAnswer with Yes or No only.",
            "raw_response": "Yes",
            "yes_no_probs": {
                "p_yes": 0.9,
                "p_no": 0.1,
                "p_yes_raw": 0.85,
                "p_no_raw": 0.09,
                "logit_yes": 2.2,
                "logit_no": 0.0,
                "margin": 2.2,
            },
            "runtime": {"env": "local", "gpu": "RTX 5060", "dtype": "bfloat16"},
            "elapsed_ms": 42.5,
            "mode": "baseline",
        }
        base.update(overrides)
        return base

    def test_models_json_has_three_pinned_shared_models(self) -> None:
        from worker.hallusion.schemas import HallusionSchemaError, get_model_spec, load_models_config
        from worker.model_adapters.mmhal_models import MMHAL_MODELS
        from worker.model_adapters.smolvlm2 import MODEL_ID, MODEL_REVISION

        cfg = load_models_config()
        self.assertEqual(cfg["prompt_template"], "{question}\nAnswer with Yes or No only.")
        self.assertEqual(cfg["generation_defaults"]["max_new_tokens"], 32)
        self.assertEqual(cfg["generation_defaults"]["do_sample"], False)
        self.assertEqual(len(cfg["models"]), 3)

        smol = get_model_spec("smolvlm2-2.2b-instruct")
        self.assertEqual(smol["repo_id"], MODEL_ID)
        self.assertEqual(smol["revision"], MODEL_REVISION)

        qwen = get_model_spec("qwen3-vl-4b-instruct")
        self.assertEqual(qwen["repo_id"], MMHAL_MODELS["qwen3-vl-4b-instruct"].repo)
        self.assertEqual(qwen["revision"], MMHAL_MODELS["qwen3-vl-4b-instruct"].revision)

        phi4 = get_model_spec("phi4-multimodal-instruct")
        self.assertEqual(phi4["repo_id"], MMHAL_MODELS["phi4-multimodal-instruct"].repo)
        self.assertEqual(phi4["revision"], MMHAL_MODELS["phi4-multimodal-instruct"].revision)
        self.assertEqual(phi4["python_env"], "VLM_PHI4_PYTHON")

        with self.assertRaises(HallusionSchemaError):
            get_model_spec("unknown-model")

    def test_contracts_a_through_e_validate_and_roundtrip_jsonl(self) -> None:
        from worker.hallusion.schemas import (
            read_jsonl,
            validate_contract_a_record,
            validate_contract_b_record,
            validate_contract_c_record,
            validate_contract_d_record,
            validate_contract_e_record,
            write_jsonl,
        )

        rec_a = validate_contract_a_record(self._valid_contract_a())
        rec_b = validate_contract_b_record({
            "run_id": "hb-run-001",
            "sample_id": "hb-VS-ocr-1-1-0-v1",
            "status": "completed",
            "error": None,
            "gray": {"p_yes": 0.5, "p_no": 0.5, "margin": 0.0},
            "swap": {
                "swap_source_sample_id": "hb-VD-math-2-0-0-v1",
                "swap_source_set_id": "2",
                "swap_seed": 42,
                "p_yes": 0.4,
                "p_no": 0.6,
                "margin": -0.4,
            },
        })
        rec_c = validate_contract_c_record({
            "run_id": "hb-run-001",
            "sample_id": "hb-VS-ocr-1-1-0-v1",
            "pair_key": "VS-ocr-1-0",
            "figure_key": "VS-ocr-1-1",
            "group_id": "VS-ocr-1",
            "set_id": "1",
            "category": "VS",
            "subcategory": "ocr",
            "visual_input": 1,
            "difficulty": "hard",
            "split": "test",
            "status": "completed",
            "gt_answer": "yes",
            "parsed_pred": "yes",
            "is_correct": True,
            "is_technical_error": False,
            "is_format_violation": False,
            "data_quality_flag": None,
            "incomplete_control_pair": False,
            "control_sample_id": "hb-VS-ocr-1-0-0-v0",
            "control_is_correct": True,
            "eval_all_cause": "Correct",
            "cause": "Correct",
            "is_hallucination": False,
            "is_lh_strict": False,
            "is_lh_inclusive": False,
            "pair_all_correct": True,
            "pair_cause": "Correct",
        })
        rec_d = validate_contract_d_record(self._valid_contract_a(
            mode="vcd",
            vcd_config={
                "alpha": 1.0,
                "beta": 0.1,
                "noise_step": 500,
                "schedule": "sigmoid",
                "seed": 42,
                "applied": True,
            },
        ))
        rec_e = validate_contract_e_record({
            "sample_id": "hb-VS-ocr-1-1-0-v1",
            "group_id": "VS-ocr-1",
            "set_id": "1",
            "split": "test",
            "detector_mode": "single_sample",
            "is_technical_error": False,
            "is_format_violation": False,
            "data_quality_flag": None,
            "p_hallucination": 0.12,
            "p_language_hallucination": 0.08,
            "predicted_cause": "Correct",
            "risk_band": "low",
            "verdict": "supported",
            "signals": {"delta_p_gray": 0.4},
            "findings": [{
                "detector_id": "hb-prob-single-v1",
                "claim": "Answer appears grounded in visual input.",
                "verdict": "supported",
                "evidence": "delta_p_gray=0.40, p_hallucination=0.12",
            }],
        })

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "a.jsonl"
            write_jsonl(p, [rec_a], validator=validate_contract_a_record)
            loaded = read_jsonl(p, validator=validate_contract_a_record)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["sample_id"], rec_a["sample_id"])
            self.assertEqual(rec_b["swap"]["swap_seed"], 42)
            self.assertEqual(rec_c["cause"], "Correct")
            self.assertEqual(rec_d["vcd_config"]["schedule"], "sigmoid")
            self.assertEqual(rec_e["risk_band"], "low")

    def test_rejects_gt_leakage_nonfinite_floats_and_contract_violations(self) -> None:
        from worker.hallusion.schemas import (
            HallusionSchemaError,
            validate_contract_a_record,
            validate_contract_b_record,
            validate_contract_c_record,
            validate_contract_d_record,
            validate_contract_e_record,
        )

        # Top-level and nested GT leakage in Contract A, B, D
        with self.assertRaises(HallusionSchemaError):
            validate_contract_a_record(self._valid_contract_a(gt_answer="1"))
        with self.assertRaises(HallusionSchemaError):
            validate_contract_a_record(self._valid_contract_a(
                runtime={"env": "local", "gpu": "T4", "dtype": "fp16", "reference": "yes"}
            ))
        with self.assertRaises(HallusionSchemaError):
            validate_contract_b_record({
                "run_id": "r1", "sample_id": "s1", "status": "failed", "error": "oom",
                "gray": None, "swap": None, "gt_answer": "0",
            })

        # Non-finite floats & probability invariants
        bad_probs = dict(self._valid_contract_a()["yes_no_probs"], p_yes=float("nan"))
        with self.assertRaises(HallusionSchemaError):
            validate_contract_a_record(self._valid_contract_a(yes_no_probs=bad_probs))
        with self.assertRaises(HallusionSchemaError):
            validate_contract_a_record(self._valid_contract_a(elapsed_ms=float("inf")))
        bad_sum = dict(self._valid_contract_a()["yes_no_probs"], p_yes=0.8, p_no=0.8)
        with self.assertRaises(HallusionSchemaError):
            validate_contract_a_record(self._valid_contract_a(yes_no_probs=bad_sum))
        with self.assertRaises(HallusionSchemaError):
            validate_contract_a_record(self._valid_contract_a(status="completed", raw_response=None))
        with self.assertRaises(HallusionSchemaError):
            validate_contract_a_record(self._valid_contract_a(status="failed", raw_response=None, error=None))
        with self.assertRaises(HallusionSchemaError):
            validate_contract_a_record(self._valid_contract_a(visual_input=0, figure_key="VS-ocr-1-0"))

        # Contract B self-swap rejected
        with self.assertRaises(HallusionSchemaError):
            validate_contract_b_record({
                "run_id": "r1", "sample_id": "s1", "status": "completed", "error": None,
                "gray": {"p_yes": 0.5, "p_no": 0.5, "margin": 0.0},
                "swap": {"swap_source_sample_id": "s1", "swap_source_set_id": "1", "swap_seed": 42,
                         "p_yes": 0.5, "p_no": 0.5, "margin": 0.0},
            })

        # Contract C technical_error cannot be hallucination
        with self.assertRaises(HallusionSchemaError):
            validate_contract_c_record({
                "run_id": "r1", "sample_id": "s1", "pair_key": "p1", "figure_key": "f1",
                "group_id": "g1", "set_id": "1", "category": "VD", "subcategory": "ocr",
                "visual_input": 1, "difficulty": "easy", "split": None, "status": "failed",
                "gt_answer": "yes", "parsed_pred": None, "is_correct": None,
                "is_technical_error": True, "is_format_violation": False, "data_quality_flag": None,
                "incomplete_control_pair": False, "control_sample_id": None, "control_is_correct": None,
                "eval_all_cause": "technical_error", "cause": "LH", "is_hallucination": True,
                "is_lh_strict": True, "is_lh_inclusive": True, "pair_all_correct": None, "pair_cause": "error",
            })

        # Contract D rejects non-sigmoid and VCD applied on v=0
        with self.assertRaises(HallusionSchemaError):
            validate_contract_d_record(self._valid_contract_a(
                mode="vcd",
                vcd_config={"alpha": 1.0, "beta": 0.1, "noise_step": 500, "schedule": "linear", "seed": 42, "applied": True},
            ))
        with self.assertRaises(HallusionSchemaError):
            validate_contract_d_record(self._valid_contract_a(
                visual_input=0, figure_key=None, image_ref=None, image_sha256=None, mode="vcd",
                vcd_config={"alpha": 1.0, "beta": 0.1, "noise_step": 500, "schedule": "sigmoid", "seed": 42, "applied": True},
            ))

        # Contract E rejects bad finding schema and technical_error with non-null prob
        with self.assertRaises(HallusionSchemaError):
            validate_contract_e_record({
                "sample_id": "s1", "set_id": "1", "split": "test", "detector_mode": "single_sample",
                "is_technical_error": True, "is_format_violation": False, "data_quality_flag": None,
                "p_hallucination": 0.5, "p_language_hallucination": None, "predicted_cause": "technical_error",
                "risk_band": "excluded", "verdict": "uncertain", "signals": {}, "findings": [],
            })
        with self.assertRaises(HallusionSchemaError):
            validate_contract_e_record({
                "sample_id": "s1", "set_id": "1", "split": "test", "detector_mode": "single_sample",
                "is_technical_error": False, "is_format_violation": False, "data_quality_flag": None,
                "p_hallucination": 0.2, "p_language_hallucination": 0.1, "predicted_cause": "Correct",
                "risk_band": "low", "verdict": "supported", "signals": {},
                "findings": [{"detector_id": "d1", "claim": "c", "verdict": "bad", "evidence": "e"}],
            })


class HallusionSplitsTests(unittest.TestCase):
    def _sample_rows(self) -> list[dict]:
        rows = []
        # Cross-subcategory set_id="0" collision + multi-group strata + n=1 stratum
        spec = [
            ("VD", "illusion", "0", 2),
            ("VD", "illusion", "1", 2),
            ("VD", "illusion", "2", 2),
            ("VS", "chart", "0", 2),  # n=1 stratum sharing set_id="0" with VD-illusion-0
            ("VS", "ocr", "0", 3),
            ("VS", "ocr", "1", 3),
            ("VS", "ocr", "2", 3),
        ]
        for cat, sub, set_id, count in spec:
            for idx in range(count):
                rows.append({
                    "sample_id": f"hb-{cat}-{sub}-{set_id}-{idx}-0-v{idx if cat == 'VS' else idx + 1}",
                    "category": cat,
                    "subcategory": sub,
                    "set_id": set_id,
                    "figure_id": str(idx),
                    "question_id": "0",
                    "visual_input": idx if cat == "VS" else idx + 1,
                    "question": f"Q {cat} {sub} {set_id} {idx}?",
                    "gt_answer": "1",
                    "filename": None if (cat == "VS" and idx == 0) else f"{cat}/{sub}/{set_id}_{idx}.png",
                })
        return rows

    def test_stratified_group_split_prevents_collision_and_handles_single_group_stratum(self) -> None:
        from worker.hallusion.splits import (
            build_group_splits,
            canonical_group_id,
            verify_no_group_leakage,
        )

        rows = self._sample_rows()
        self.assertEqual(canonical_group_id(rows[0]), "VD-illusion-0")
        self.assertEqual(canonical_group_id(rows[6]), "VS-chart-0")

        split = build_group_splits(rows, dev_ratio=0.30, seed=42)
        self.assertTrue(set(split.dev_group_ids).isdisjoint(split.test_group_ids))
        # Single-group stratum VS-chart goes to test
        self.assertEqual(split.group_to_split["VS-chart-0"], "test")
        # Multi-group strata (n=3) get 1 dev, 2 test
        self.assertEqual(split.strata_summary["VD/illusion"], {"total_groups": 3, "dev_groups": 1, "test_groups": 2})
        self.assertEqual(split.strata_summary["VS/ocr"], {"total_groups": 3, "dev_groups": 1, "test_groups": 2})

        # Every sample in the same group_id gets the same split
        for row in rows:
            gid = canonical_group_id(row)
            self.assertEqual(split.sample_to_split[row["sample_id"]], split.group_to_split[gid])

        # Order invariance
        reversed_split = build_group_splits(list(reversed(rows)), dev_ratio=0.30, seed=42)
        self.assertEqual(split.group_to_split, reversed_split.group_to_split)
        self.assertEqual(split.sample_to_split, reversed_split.sample_to_split)

        # Leakage check passes on clean split and fails on overlap
        dev_rows = [r for r in rows if split.sample_to_split[r["sample_id"]] == "dev"]
        test_rows = [r for r in rows if split.sample_to_split[r["sample_id"]] == "test"]
        stats = verify_no_group_leakage(dev_rows, test_rows)
        self.assertEqual(stats["overlap_groups"], 0)
        with self.assertRaises(ValueError):
            verify_no_group_leakage(dev_rows, test_rows + [dev_rows[0]])

    def test_splits_json_roundtrip_and_cli(self) -> None:
        from worker.hallusion.splits import build_group_splits, load_splits_json, main, save_splits_json

        rows = self._sample_rows()
        split = build_group_splits(rows, dev_ratio=0.30, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "splits_v1.json"
            save_splits_json(split, out)
            reloaded = load_splits_json(out)
            self.assertEqual(reloaded.group_to_split, split.group_to_split)
            self.assertEqual(reloaded.sample_to_split, split.sample_to_split)
            self.assertEqual(reloaded.dev_group_ids, split.dev_group_ids)
            self.assertEqual(reloaded.test_group_ids, split.test_group_ids)

            ds_path = Path(tmp) / "hb.json"
            cli_out = Path(tmp) / "cli_splits.json"
            ds_path.write_text(json.dumps(rows), encoding="utf-8")
            main(["--dataset", str(ds_path), "--output", str(cli_out), "--dev-ratio", "0.30", "--seed", "42"])
            cli_reloaded = load_splits_json(cli_out)
            self.assertEqual(cli_reloaded.group_to_split, split.group_to_split)


if __name__ == "__main__":
    unittest.main()
