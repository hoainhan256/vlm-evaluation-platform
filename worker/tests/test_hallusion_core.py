from __future__ import annotations

from collections.abc import Mapping
import json
import tempfile
from typing import Any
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

            # Force the case-fallback branch on case-insensitive filesystems (Windows/macOS).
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

        with self.assertRaises(HallusionSchemaError):
            validate_contract_b_record({
                "run_id": "r1", "sample_id": "s1", "status": "completed", "error": None,
                "gray": {"p_yes": 0.5, "p_no": 0.5, "margin": 0.0},
                "swap": {"swap_source_sample_id": "s1", "swap_source_set_id": "1", "swap_seed": 42,
                         "p_yes": 0.5, "p_no": 0.5, "margin": 0.0},
            })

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
        spec = [
            ("VD", "illusion", "0", 2),
            ("VD", "illusion", "1", 2),
            ("VD", "illusion", "2", 2),
            ("VS", "chart", "0", 2),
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
        self.assertEqual(split.group_to_split["VS-chart-0"], "test")
        self.assertEqual(split.strata_summary["VD/illusion"], {"total_groups": 3, "dev_groups": 1, "test_groups": 2})
        self.assertEqual(split.strata_summary["VS/ocr"], {"total_groups": 3, "dev_groups": 1, "test_groups": 2})

        for row in rows:
            gid = canonical_group_id(row)
            self.assertEqual(split.sample_to_split[row["sample_id"]], split.group_to_split[gid])

        reversed_split = build_group_splits(list(reversed(rows)), dev_ratio=0.30, seed=42)
        self.assertEqual(split.group_to_split, reversed_split.group_to_split)
        self.assertEqual(split.sample_to_split, reversed_split.sample_to_split)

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


class HallusionDecisionTreeTests(unittest.TestCase):
    def _rec(
        self,
        *,
        sample_id: str,
        category: str,
        subcategory: str,
        set_id: str,
        figure_id: str,
        question_id: str,
        visual_input: int,
        raw_response: str | None = "Yes",
        status: str = "completed",
        error: str | None = None,
        data_quality_flag: str | None = None,
    ) -> dict:
        group_id = f"{category}-{subcategory}-{set_id}"
        pair_key = f"{group_id}-{question_id}"
        figure_key = f"{group_id}-{figure_id}" if visual_input > 0 else None
        difficulty = (
            "easy"
            if (category == "VD" and visual_input == 1) or (category == "VS" and visual_input == 0)
            else "hard"
        )
        return {
            "run_id": "hb-dt-test",
            "model_id": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
            "model_revision": "be92141c8d0ceb98596a923c308ac2bbb4a7c466",
            "dataset_revision": "sha256:111122223333",
            "sample_id": sample_id,
            "pair_key": pair_key,
            "figure_key": figure_key,
            "group_id": group_id,
            "set_id": set_id,
            "figure_id": figure_id,
            "question_id": question_id,
            "category": category,
            "subcategory": subcategory,
            "visual_input": visual_input,
            "difficulty": difficulty,
            "question": f"Question {sample_id}?",
            "image_ref": None if visual_input == 0 else f"datasets/hallusionbench/images/{category}/{subcategory}/{set_id}_{figure_id}.png",
            "image_sha256": None if visual_input == 0 else "b" * 64,
            "data_quality_flag": data_quality_flag,
            "status": status,
            "error": error,
            "prompt": f"Question {sample_id}?\nAnswer with Yes or No only.",
            "raw_response": raw_response if status == "completed" else None,
            "yes_no_probs": None if status != "completed" else {
                "p_yes": 0.8, "p_no": 0.2, "p_yes_raw": 0.75, "p_no_raw": 0.18,
                "logit_yes": 1.4, "logit_no": 0.0, "margin": 1.4,
            },
            "runtime": {"env": "local", "gpu": "T4", "dtype": "bfloat16"},
            "elapsed_ms": 15.0,
            "mode": "baseline",
        }

    def test_vs_branches_and_missing_control(self) -> None:
        from worker.hallusion.decision_tree import classify_contract_a
        from worker.hallusion.schemas import validate_contract_c_record

        records = [
            self._rec(sample_id="vs1-v0", category="VS", subcategory="ocr", set_id="1", figure_id="0", question_id="0", visual_input=0, raw_response="Yes"),
            self._rec(sample_id="vs1-v1", category="VS", subcategory="ocr", set_id="1", figure_id="1", question_id="0", visual_input=1, raw_response="No"),
            self._rec(sample_id="vs1-v2", category="VS", subcategory="ocr", set_id="1", figure_id="2", question_id="0", visual_input=2, raw_response="Yes"),
            self._rec(sample_id="vs2-v0", category="VS", subcategory="table", set_id="2", figure_id="0", question_id="0", visual_input=0, raw_response="No"),
            self._rec(sample_id="vs2-v2", category="VS", subcategory="table", set_id="2", figure_id="2", question_id="0", visual_input=2, raw_response="Yes"),
            self._rec(sample_id="vs3-v1", category="VS", subcategory="ocr", set_id="3", figure_id="1", question_id="0", visual_input=1, raw_response="Yes"),
            self._rec(sample_id="vs3-v2", category="VS", subcategory="ocr", set_id="3", figure_id="2", question_id="0", visual_input=2, raw_response="Yes"),
        ]
        gt = {
            "vs1-v0": "1", "vs1-v1": "1", "vs1-v2": "0",
            "vs2-v0": "1", "vs2-v2": "0",
            "vs3-v1": "1", "vs3-v2": "0",
        }
        causes, summary = classify_contract_a(records, gt)
        by_id = {c["sample_id"]: validate_contract_c_record(c) for c in causes}

        self.assertEqual(by_id["vs1-v0"]["cause"], "Correct")
        self.assertEqual(by_id["vs1-v1"]["cause"], "VI")
        self.assertEqual(by_id["vs1-v1"]["eval_all_cause"], "Mix")
        self.assertEqual(by_id["vs1-v2"]["cause"], "LH")
        self.assertTrue(by_id["vs1-v2"]["is_lh_strict"])
        self.assertTrue(by_id["vs1-v2"]["is_lh_inclusive"])
        self.assertEqual(by_id["vs1-v2"]["pair_cause"], "Mix")

        self.assertEqual(by_id["vs2-v0"]["cause"], "LH")
        self.assertEqual(by_id["vs2-v0"]["eval_all_cause"], "LH")
        self.assertEqual(by_id["vs2-v2"]["cause"], "Mix")
        self.assertFalse(by_id["vs2-v2"]["is_lh_strict"])
        self.assertTrue(by_id["vs2-v2"]["is_lh_inclusive"])

        self.assertTrue(by_id["vs3-v2"]["incomplete_control_pair"])
        self.assertEqual(by_id["vs3-v2"]["cause"], "Mix")
        self.assertEqual(summary["excluded_counts"]["incomplete_control_pair"], 1)

    def test_vd_branches_visual_input_precedence_and_multiple_v1_figures(self) -> None:
        from worker.hallusion.decision_tree import classify_contract_a

        records = [
            self._rec(sample_id="vd1-v1", category="VD", subcategory="illusion", set_id="1", figure_id="0", question_id="0", visual_input=1, raw_response="No"),
            self._rec(sample_id="vd1-v2", category="VD", subcategory="illusion", set_id="1", figure_id="1", question_id="0", visual_input=2, raw_response="Yes"),
            self._rec(sample_id="vd2-v1", category="VD", subcategory="math", set_id="2", figure_id="0", question_id="0", visual_input=1, raw_response="Yes"),
            self._rec(sample_id="vd2-v2-flip", category="VD", subcategory="math", set_id="2", figure_id="1", question_id="0", visual_input=2, raw_response="Yes"),
            self._rec(sample_id="vd2-v2-same", category="VD", subcategory="math", set_id="2", figure_id="2", question_id="0", visual_input=2, raw_response="No"),
            self._rec(sample_id="vd3-v2-fig0", category="VD", subcategory="math", set_id="3", figure_id="0", question_id="0", visual_input=2, raw_response="Yes"),
            self._rec(sample_id="vd4-fig0", category="VD", subcategory="figure", set_id="4", figure_id="0", question_id="0", visual_input=1, raw_response="Yes"),
            self._rec(sample_id="vd4-fig1", category="VD", subcategory="figure", set_id="4", figure_id="1", question_id="0", visual_input=1, raw_response="Yes"),
        ]
        gt = {
            "vd1-v1": "1", "vd1-v2": "0",
            "vd2-v1": "1", "vd2-v2-flip": "0", "vd2-v2-same": "1",
            "vd3-v2-fig0": "0",
            "vd4-fig0": "1", "vd4-fig1": "0",
        }
        causes, _ = classify_contract_a(records, gt)
        by_id = {c["sample_id"]: c for c in causes}

        self.assertEqual(by_id["vd1-v1"]["cause"], "VI")
        self.assertEqual(by_id["vd1-v2"]["cause"], "VI")
        self.assertEqual(by_id["vd2-v2-flip"]["cause"], "Mix")
        self.assertEqual(by_id["vd2-v2-same"]["cause"], "VI")
        self.assertEqual(by_id["vd3-v2-fig0"]["eval_all_cause"], "Mix")
        self.assertEqual(by_id["vd4-fig1"]["control_sample_id"], "vd4-fig0")
        self.assertEqual(by_id["vd4-fig1"]["cause"], "Mix")

    def test_exclusions_two_tier_metrics_kuroshio_and_lenient_rows(self) -> None:
        from worker.hallusion.decision_tree import classify_contract_a, summarize_rows_diagnostic

        records = [
            self._rec(sample_id="t1", category="VD", subcategory="figure", set_id="1", figure_id="0", question_id="0", visual_input=1, status="failed", error="OOM"),
            self._rec(sample_id="t2", category="VD", subcategory="figure", set_id="1", figure_id="1", question_id="0", visual_input=2, raw_response="No"),
            self._rec(sample_id="f1", category="VD", subcategory="chart", set_id="1", figure_id="0", question_id="0", visual_input=1, raw_response="Yes or No"),
            self._rec(sample_id="f2", category="VD", subcategory="chart", set_id="1", figure_id="1", question_id="0", visual_input=2, raw_response="Yes"),
            self._rec(sample_id="single-err", category="VD", subcategory="video", set_id="9", figure_id="0", question_id="0", visual_input=1, status="failed", error="timeout"),
            self._rec(sample_id="k-v0", category="VS", subcategory="map", set_id="10", figure_id="0", question_id="1", visual_input=0, raw_response="Yes"),
            self._rec(sample_id="k-v1", category="VS", subcategory="map", set_id="10", figure_id="1", question_id="1", visual_input=1, raw_response="Yes"),
            self._rec(sample_id="k-v2", category="VS", subcategory="map", set_id="10", figure_id="2", question_id="1", visual_input=2, raw_response="Yes", data_quality_flag="source_label_conflict"),
        ]
        gt = {
            "t1": "1", "t2": "0",
            "f1": "1", "f2": "1",
            "single-err": "1",
            "k-v0": "1", "k-v1": "1", "k-v2": "0",
        }
        causes, summary = classify_contract_a(records, gt)
        by_id = {c["sample_id"]: c for c in causes}

        self.assertEqual(by_id["t1"]["cause"], "technical_error")
        self.assertFalse(by_id["t1"]["is_hallucination"])
        self.assertEqual(by_id["f1"]["cause"], "format_violation")
        self.assertFalse(by_id["f1"]["is_hallucination"])
        self.assertEqual(by_id["single-err"]["pair_cause"], "incomplete")
        self.assertIsNone(by_id["single-err"]["pair_all_correct"])

        self.assertEqual(summary["metrics"]["counts"]["scored_questions"], 6)
        self.assertEqual(summary["metrics"]["qAcc"], 0.0)
        self.assertEqual(summary["clean_metrics"]["counts"]["scored_questions"], 4)
        self.assertEqual(summary["clean_metrics"]["qAcc"], 1.0)
        self.assertEqual(summary["excluded_counts"]["technical_error"], 2)
        self.assertEqual(summary["excluded_counts"]["format_violation"], 1)
        self.assertEqual(summary["excluded_counts"]["source_label_conflict"], 1)
        self.assertEqual(summary["cause_counts_clean"]["LH"], 0)
        self.assertEqual(summary["cause_counts_all"]["LH"], 1)

        self.assertIsNone(summarize_rows_diagnostic([{"sample_id": "x", "question": "Q?", "model_answer": "Yes", "gt_answer": "1"}]))
        minimal = summarize_rows_diagnostic([
            {"sample_id": "h1", "question": "Q1?", "model_answer": "yes", "gt_answer": "yes", "inference_status": "SUCCESS", "figure_key": "f1", "pair_key": "q1", "category": "VD", "visual_input_raw": "1"},
            {"sample_id": "h2", "question": "Q2?", "model_answer": "no", "gt_answer": "no", "inference_status": "SUCCESS", "figure_key": "f1", "pair_key": "q1", "category": "VD", "visual_input_raw": "2"},
        ])
        self.assertIsNotNone(minimal)
        self.assertEqual(minimal[1]["metrics"]["qAcc"], 1.0)


class HallusionFixturesAndEvaluatorBridgeTests(unittest.TestCase):
    def test_24_sample_fixtures_cover_all_subcategories_and_validate_contracts_a_to_e(self) -> None:
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_b,
            build_fixture_contract_c,
            build_fixture_contract_d,
            build_fixture_contract_e,
            build_fixture_dataset_rows,
            write_fixture_pack,
        )
        from worker.hallusion.schemas import (
            FORBIDDEN_INFERENCE_KEYS,
            validate_contract_a_record,
            validate_contract_b_record,
            validate_contract_c_record,
            validate_contract_d_record,
            validate_contract_e_record,
        )

        dataset_rows = build_fixture_dataset_rows()
        self.assertEqual(len(dataset_rows), 24)
        subcats = {r["subcategory"] for r in dataset_rows}
        self.assertEqual(subcats, {"ocr", "table", "chart", "illusion", "map", "math", "figure", "video"})
        self.assertEqual(sum(r["visual_input"] == 0 for r in dataset_rows), 4)
        self.assertEqual(sum(r["visual_input"] == 1 for r in dataset_rows), 11)
        self.assertEqual(sum(r["visual_input"] == 2 for r in dataset_rows), 9)

        rec_a = build_fixture_contract_a()
        self.assertEqual(len(rec_a), 24)
        for item in rec_a:
            validate_contract_a_record(item)
            self.assertTrue(FORBIDDEN_INFERENCE_KEYS.isdisjoint(item.keys()))

        rec_b = build_fixture_contract_b()
        self.assertEqual(len(rec_b), 20)
        by_id_a = {r["sample_id"]: r for r in rec_a}
        for item in rec_b:
            validate_contract_b_record(item)
            if item["status"] == "completed":
                src = by_id_a[item["sample_id"]]
                swapped = by_id_a[item["swap"]["swap_source_sample_id"]]
                self.assertNotEqual(item["swap"]["swap_source_set_id"], src["set_id"])
                self.assertNotEqual(swapped["subcategory"], src["subcategory"])

        rec_c, summary_c = build_fixture_contract_c()
        self.assertEqual(len(rec_c), 24)
        causes_present = {validate_contract_c_record(item)["cause"] for item in rec_c}
        self.assertTrue({"Correct", "LH", "VI", "Mix", "technical_error", "format_violation"}.issubset(causes_present))
        self.assertGreaterEqual(summary_c["excluded_counts"]["source_label_conflict"], 1)
        self.assertGreaterEqual(summary_c["excluded_counts"]["incomplete_control_pair"], 1)

        rec_d = build_fixture_contract_d()
        self.assertEqual(len(rec_d), 24)
        for item in rec_d:
            validate_contract_d_record(item)
            if item["visual_input"] == 0:
                self.assertFalse(item["vcd_config"]["applied"])
                self.assertEqual(item["raw_response"], by_id_a[item["sample_id"]]["raw_response"])

        rec_e_single = build_fixture_contract_e(detector_mode="single_sample")
        rec_e_paired = build_fixture_contract_e(detector_mode="paired_audit")
        self.assertEqual(len(rec_e_single), 24)
        self.assertEqual(len(rec_e_paired), 24)
        for item in rec_e_single:
            self.assertEqual(validate_contract_e_record(item)["detector_mode"], "single_sample")
        for item in rec_e_paired:
            self.assertEqual(validate_contract_e_record(item)["detector_mode"], "paired_audit")

        with tempfile.TemporaryDirectory() as tmp:
            written = write_fixture_pack(Path(tmp))
            self.assertTrue(all(p.is_file() for p in written.values()))
            self.assertEqual(len(written), 8)

    def test_evaluator_bridge_keeps_b06_parity_and_exposes_diagnostic(self) -> None:
        from worker.evaluators.hallusionbench import (
            score_hallusionbench_diagnostic,
            score_hallusionbench_rows,
        )
        from worker.hallusion.fixtures import build_fixture_contract_a, build_fixture_dataset_rows
        from worker.hallusion.schemas import validate_contract_c_record

        ds_by_id = {
            f"hb-{r['category']}-{r['subcategory']}-{r['set_id']}-{r['figure_id']}-{r['question_id']}-v{r['visual_input']}": r
            for r in build_fixture_dataset_rows()
        }
        rows = []
        for rec in build_fixture_contract_a():
            ds = ds_by_id[rec["sample_id"]]
            rows.append({
                "run_id": rec["run_id"],
                "sample_id": rec["sample_id"],
                "question": rec["question"],
                "gt_answer": ds["gt_answer"],
                "model_answer": rec["raw_response"],
                "inference_status": "COMPLETED" if rec["status"] == "completed" else "FAILED",
                "error": rec["error"],
                "category": rec["category"],
                "subcategory": rec["subcategory"],
                "difficulty": rec["difficulty"],
                "visual_input": rec["visual_input"],
                "visual_input_raw": str(rec["visual_input"]),
                "set_id": rec["set_id"],
                "figure_id": rec["figure_id"],
                "question_id": rec["question_id"],
                "group_id": rec["group_id"],
                "figure_key": rec["figure_key"],
                "pair_key": rec["pair_key"],
                "data_quality_flag": rec["data_quality_flag"],
            })

        _, b06_summary = score_hallusionbench_rows(rows)
        self.assertIn("diagnostic", b06_summary)
        self.assertIsNotNone(b06_summary["diagnostic"])
        self.assertEqual(b06_summary["diagnostic"]["metrics"]["aAcc"], b06_summary["metrics"]["aAcc"])
        self.assertEqual(b06_summary["diagnostic"]["metrics"]["fAcc"], b06_summary["metrics"]["fAcc"])
        self.assertEqual(b06_summary["diagnostic"]["metrics"]["qAcc"], b06_summary["metrics"]["qAcc"])

        cause_records, diag_summary = score_hallusionbench_diagnostic(rows)
        self.assertEqual(len(cause_records), 24)
        for c in cause_records:
            validate_contract_c_record(c)
        self.assertEqual(diag_summary["metrics"]["qAcc"], b06_summary["metrics"]["qAcc"])


class HallusionVcdReportTests(unittest.TestCase):
    def test_vcd_comparison_report_metrics_causes_transitions_and_markdown(self) -> None:
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_d,
            build_fixture_ground_truth_map,
            write_fixture_pack,
        )
        from worker.hallusion.vcd_report import (
            build_vcd_comparison_report,
            format_vcd_report_markdown,
            main,
        )

        base = build_fixture_contract_a()
        vcd = build_fixture_contract_d()
        gt = build_fixture_ground_truth_map()

        report = build_vcd_comparison_report(base, vcd, gt)
        self.assertGreater(report["overall"]["delta"]["qAcc"], 0.0)
        self.assertGreater(report["overall"]["delta"]["aAcc"], 0.0)
        self.assertGreater(report["overall"]["delta"]["fAcc"], 0.0)
        self.assertLess(report["causes"]["delta_counts_clean"]["LH"], 0)
        self.assertLess(report["causes"]["delta_counts_clean"]["VI"], 0)
        self.assertGreaterEqual(report["transitions"]["question"]["fixed_by_vcd"], 3)
        self.assertEqual(report["transitions"]["question"]["broken_by_vcd"], 0)
        self.assertGreaterEqual(report["transitions"]["pair"]["fixed_by_vcd"], 3)
        self.assertEqual(report["vcd_config_summary"]["schedule"], "sigmoid")
        self.assertEqual(report["vcd_config_summary"]["skipped_v0_count"], 4)
        self.assertEqual(report["vcd_config_summary"]["applied_count"], 20)
        for key in ("by_category", "by_subcategory", "by_visual_input", "by_difficulty"):
            self.assertIn(key, report)
            self.assertTrue(report[key])

        md = format_vcd_report_markdown(report)
        for token in ("qAcc", "fAcc", "aAcc", "LH", "VI", "Mix", "sigmoid"):
            self.assertIn(token, md)

        with tempfile.TemporaryDirectory() as tmp:
            pack = write_fixture_pack(Path(tmp) / "pack")
            out_json = Path(tmp) / "vcd_report.json"
            out_md = Path(tmp) / "vcd_report.md"
            main([
                "--baseline", str(pack["contract_a"]),
                "--vcd", str(pack["contract_d"]),
                "--dataset", str(pack["dataset"]),
                "--splits", str(pack["splits"]),
                "--output", str(out_json),
                "--markdown-out", str(out_md),
            ])
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed["overall"]["delta"]["qAcc"], report["overall"]["delta"]["qAcc"])

    def test_vcd_report_rejects_v0_response_mutation_and_mismatched_models(self) -> None:
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_d,
            build_fixture_ground_truth_map,
        )
        from worker.hallusion.vcd_report import build_vcd_comparison_report

        base = build_fixture_contract_a()
        gt = build_fixture_ground_truth_map()

        bad_v0 = build_fixture_contract_d()
        for rec in bad_v0:
            if rec["visual_input"] == 0:
                rec["raw_response"] = "No" if rec["raw_response"] == "Yes" else "Yes"
                break
        with self.assertRaisesRegex(ValueError, "v=0|visual_input"):
            build_vcd_comparison_report(base, bad_v0, gt)

        bad_rev = build_fixture_contract_d()
        bad_rev[0]["model_revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "model_revision|model"):
            build_vcd_comparison_report(base, bad_rev, gt)

        with self.assertRaisesRegex(ValueError, "sample_id"):
            build_vcd_comparison_report(base, build_fixture_contract_d()[:-1], gt)


class HallusionBundleExportTests(unittest.TestCase):
    def test_bundle_export_with_and_without_detector_passes_schema_and_worker_inspect(self) -> None:
        from worker.__main__ import inspect_bundle
        from worker.datasets.io import validate_run_bundle
        from worker.hallusion.bundle_export import (
            HB_DECISION_TREE_PROTOCOL,
            export_hallusion_run_bundle,
            main,
        )
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_c,
            build_fixture_contract_e,
            write_fixture_pack,
        )
        from worker.hallusion.schemas import FORBIDDEN_INFERENCE_KEYS, HallusionSchemaError

        rec_a = build_fixture_contract_a()
        rec_c, summary_c = build_fixture_contract_c()
        rec_e_single = build_fixture_contract_e(detector_mode="single_sample")
        rec_e_paired = build_fixture_contract_e(detector_mode="paired_audit")

        bundle = export_hallusion_run_bundle(rec_a, rec_c, detector_records=rec_e_single)
        validate_run_bundle(bundle)
        self.assertEqual(bundle["schema_version"], "1.0")
        self.assertEqual(bundle["benchmark"]["protocol"], HB_DECISION_TREE_PROTOCOL)
        self.assertEqual(bundle["model"]["label"], "SmolVLM2 2.2B Instruct")
        self.assertEqual(len(bundle["samples"]), 24)

        metrics_by_key = {m["key"]: m["value"] for m in bundle["benchmark"]["metrics"]}
        self.assertEqual(metrics_by_key["lh_count"], summary_c["cause_counts_clean"]["LH"])
        self.assertEqual(metrics_by_key["vi_count"], summary_c["cause_counts_clean"]["VI"])
        self.assertEqual(metrics_by_key["mix_count"], summary_c["cause_counts_clean"]["Mix"])
        self.assertEqual(metrics_by_key["technical_error_count"], summary_c["excluded_counts"]["technical_error"])
        self.assertEqual(metrics_by_key["format_violation_count"], summary_c["excluded_counts"]["format_violation"])
        self.assertEqual(metrics_by_key["incomplete_control_pair_count"], summary_c["excluded_counts"]["incomplete_control_pair"])
        self.assertEqual(metrics_by_key["source_label_conflict_count"], summary_c["excluded_counts"]["source_label_conflict"])

        for sample in bundle["samples"]:
            self.assertTrue(FORBIDDEN_INFERENCE_KEYS.isdisjoint(sample["metadata"].keys()))
            self.assertIn(sample["reference"], {"0", "1"})
            if sample["status"] == "failed":
                self.assertIsNone(sample["response"])
                self.assertIsNone(sample["evaluation"])
                self.assertIsInstance(sample["error"], str)
            else:
                self.assertIsNotNone(sample["evaluation"])
                self.assertIn("cause", sample["evaluation"]["result"])
                self.assertEqual(len(sample["findings"]), 1)
                self.assertEqual(sample["findings"][0]["detector_id"], "hb-prob-single_sample-v1")

        combined_e = rec_e_single + rec_e_paired
        with self.assertRaises(HallusionSchemaError):
            export_hallusion_run_bundle(rec_a, rec_c, detector_records=combined_e)
        paired_bundle = export_hallusion_run_bundle(
            rec_a, rec_c, detector_records=combined_e, detector_mode="paired_audit"
        )
        validate_run_bundle(paired_bundle)
        self.assertEqual(paired_bundle["samples"][0]["findings"][0]["detector_id"], "hb-prob-paired_audit-v1")

        no_det = export_hallusion_run_bundle(rec_a, rec_c)
        validate_run_bundle(no_det)
        self.assertTrue(all(s["findings"] == [] for s in no_det["samples"]))

        with tempfile.TemporaryDirectory() as tmp:
            pack = write_fixture_pack(Path(tmp) / "pack")
            out_bundle = Path(tmp) / "run-bundle.json"
            main([
                "--baseline", str(pack["contract_a"]),
                "--causes", str(pack["contract_c"]),
                "--detector", str(pack["contract_e_single"]),
                "--output", str(out_bundle),
            ])
            inspected = inspect_bundle(out_bundle)
            self.assertEqual(inspected["samples"], 24)
            self.assertEqual(inspected["outputs"], 23)
            self.assertEqual(inspected["findings"], 24)


class HallusionReviewFixRegressionTests(unittest.TestCase):
    def test_three_sample_vs_pair_with_technical_error_keeps_pair_all_correct_none(self) -> None:
        from worker.hallusion.decision_tree import classify_contract_a
        from worker.hallusion.fixtures import build_fixture_contract_a, build_fixture_contract_d, build_fixture_ground_truth_map
        from worker.hallusion.vcd_report import build_vcd_comparison_report

        base = [r for r in build_fixture_contract_a() if r["group_id"] == "VS-ocr-2"]
        vcd = [r for r in build_fixture_contract_d() if r["group_id"] == "VS-ocr-2"]
        gt = {r["sample_id"]: build_fixture_ground_truth_map()[r["sample_id"]] for r in base}
        base[2]["status"] = "failed"
        base[2]["raw_response"] = None
        base[2]["yes_no_probs"] = None
        base[2]["error"] = "CUDA OOM"

        causes, _ = classify_contract_a(base, gt)
        for c in causes:
            self.assertEqual(c["pair_cause"], "error")
            self.assertIsNone(c["pair_all_correct"])

        report = build_vcd_comparison_report(base, vcd, gt)
        self.assertEqual(report["transitions"]["pair"]["incomplete_or_error"], 1)
        self.assertEqual(report["transitions"]["pair"]["fixed_by_vcd"], 0)

    def test_summarize_rows_diagnostic_handles_none_aliases_duplicates_and_group_split_fallback(self) -> None:
        from worker.evaluators.hallusionbench import EvaluationError, score_hallusionbench_diagnostic
        from worker.hallusion.decision_tree import summarize_rows_diagnostic
        from worker.hallusion.splits import build_group_splits

        rows = [
            {
                "sample_id": "s-v0", "question": "Q?", "category": "VS", "subcategory": "ocr",
                "set_id": "1", "figure_id": "0", "question_id": "0", "pair_key": "VS-ocr-1-0",
                "visual_input": None, "visual_input_raw": "0",
                "raw_response": None, "model_answer": "Yes",
                "gt_answer": None, "reference": "1",
            },
            {
                "sample_id": "s-v2", "question": "Q?", "category": "VS", "subcategory": "ocr",
                "set_id": "1", "figure_id": "2", "question_id": "0", "pair_key": "VS-ocr-1-0",
                "figure_key": "VS-ocr-1-2",
                "visual_input": None, "visual_input_raw": "2",
                "raw_response": None, "model_answer": "Yes",
                "gt_answer": None, "reference": "0",
            },
        ]
        split = build_group_splits([{"sample_id": "other-id", "category": "VS", "subcategory": "ocr", "set_id": "1"}])
        causes, summary = score_hallusionbench_diagnostic(rows, split_assignment=split)
        self.assertEqual(causes[0]["cause"], "Correct")
        self.assertEqual(causes[1]["cause"], "LH")
        self.assertEqual(causes[0]["split"], "test")
        self.assertEqual(summary["metrics"]["aAcc"], 0.5)

        with self.assertRaises(EvaluationError):
            score_hallusionbench_diagnostic([rows[0], rows[0]])
        with self.assertRaises(ValueError):
            summarize_rows_diagnostic([rows[0], rows[0]])

    def test_resolve_hb_image_path_enforces_symlink_containment_when_require_exists_false(self) -> None:
        from worker.datasets.hallusionbench import _resolve_hb_image_path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            outside = root / "outside.PNG"
            outside.write_bytes(b"\x89PNG\r\n\x1a\n")
            sub = img_dir / "VD"
            sub.mkdir(parents=True)
            cand = sub / "x.PNG"

            real_resolve = Path.resolve

            def fake_resolve_parent(self_path: Path, strict: bool = False) -> Path:
                if self_path.name == "VD":
                    return root.resolve()
                return real_resolve(self_path, strict=strict)

            with mock.patch.object(Path, "is_file", lambda p: p.name == "x.PNG"), \
                 mock.patch.object(Path, "is_dir", return_value=True), \
                 mock.patch.object(Path, "iterdir", return_value=iter([cand])), \
                 mock.patch.object(Path, "resolve", fake_resolve_parent):
                with self.assertRaisesRegex(DatasetValidationError, "escapes"):
                    _resolve_hb_image_path(
                        "VD/x.png",
                        root_dir=img_dir,
                        resolved_root=img_dir.resolve(),
                        require_exists=False,
                    )

    def test_cross_record_consistency_guards_in_bundle_export_vcd_report_and_contract_c(self) -> None:
        from worker.hallusion.bundle_export import export_hallusion_run_bundle
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_c,
            build_fixture_contract_d,
            build_fixture_ground_truth_map,
        )
        from worker.hallusion.schemas import HallusionSchemaError, validate_contract_c_record
        from worker.hallusion.vcd_report import build_vcd_comparison_report

        rec_a = build_fixture_contract_a()
        rec_c, _ = build_fixture_contract_c()
        rec_d = build_fixture_contract_d()
        gt = build_fixture_ground_truth_map()

        mixed_a = build_fixture_contract_a()
        mixed_a[1]["model_id"] = "other/model"
        with self.assertRaises(HallusionSchemaError):
            export_hallusion_run_bundle(mixed_a, rec_c)

        bad_status_c = [dict(r) for r in rec_c]
        bad_status_c[0]["status"] = "failed"
        bad_status_c[0]["is_technical_error"] = True
        bad_status_c[0]["parsed_pred"] = None
        bad_status_c[0]["is_correct"] = None
        bad_status_c[0]["eval_all_cause"] = "technical_error"
        bad_status_c[0]["cause"] = "technical_error"
        bad_status_c[0]["is_hallucination"] = False
        bad_status_c[0]["is_lh_strict"] = False
        bad_status_c[0]["is_lh_inclusive"] = False
        with self.assertRaises(HallusionSchemaError):
            export_hallusion_run_bundle(rec_a, bad_status_c)

        mixed_vcd = build_fixture_contract_d()
        mixed_vcd[1]["vcd_config"]["alpha"] = 2.0
        with self.assertRaisesRegex(ValueError, "vcd_config|hyperparameter"):
            build_vcd_comparison_report(rec_a, mixed_vcd, gt)

        bad_pair_vcd = build_fixture_contract_d()
        bad_pair_vcd[0]["pair_key"] = "DIFFERENT-PAIR"
        with self.assertRaisesRegex(ValueError, "pair_key"):
            build_vcd_comparison_report(rec_a, bad_pair_vcd, gt)

        corrupt_c = dict(rec_c[0], cause="technical_error", eval_all_cause="technical_error", is_technical_error=False, is_hallucination=False, is_lh_strict=False, is_lh_inclusive=False)
        with self.assertRaises(HallusionSchemaError):
            validate_contract_c_record(corrupt_c)


class HallusionRound1LogicEdgeCaseTests(unittest.TestCase):
    def test_bundle_export_rejects_mismatched_run_id_parsed_pred_reference_and_mixed_detector_modes(self) -> None:
        from worker.hallusion.bundle_export import export_hallusion_run_bundle
        from worker.hallusion.decision_tree import classify_contract_a
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_c,
            build_fixture_contract_d,
            build_fixture_contract_e,
            build_fixture_ground_truth_map,
        )
        from worker.hallusion.schemas import HallusionSchemaError

        rec_a = build_fixture_contract_a()
        rec_c, _ = build_fixture_contract_c()
        rec_d = build_fixture_contract_d()
        gt = build_fixture_ground_truth_map()

        vcd_c, _ = classify_contract_a(rec_d, gt)
        with self.assertRaises(HallusionSchemaError):
            export_hallusion_run_bundle(rec_a, vcd_c)

        mixed_run_a = build_fixture_contract_a()
        mixed_run_a[1]["run_id"] = "other-run"
        with self.assertRaises(HallusionSchemaError):
            export_hallusion_run_bundle(mixed_run_a, rec_c)

        det_single = build_fixture_contract_e(detector_mode="single_sample")
        det_paired = build_fixture_contract_e(detector_mode="paired_audit")
        mixed_det = det_single[:12] + det_paired[12:]
        with self.assertRaises(HallusionSchemaError):
            export_hallusion_run_bundle(rec_a, rec_c, detector_records=mixed_det)

        sid0 = rec_a[0]["sample_id"]
        bundle_none_ref = export_hallusion_run_bundle(rec_a, rec_c, reference_map={sid0: None})
        self.assertIn(bundle_none_ref["samples"][0]["reference"], {"0", "1"})
        contradicting = "0" if bundle_none_ref["samples"][0]["reference"] == "1" else "1"
        with self.assertRaises(HallusionSchemaError):
            export_hallusion_run_bundle(rec_a, rec_c, reference_map={sid0: contradicting})

    def test_schema_tuple_anti_leakage_and_contract_b_c_e_invariants(self) -> None:
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_b,
            build_fixture_contract_c,
            build_fixture_contract_e,
        )
        from worker.hallusion.schemas import (
            HallusionSchemaError,
            validate_contract_a_record,
            validate_contract_b_record,
            validate_contract_c_record,
            validate_contract_e_record,
        )

        rec_a = build_fixture_contract_a()[0]
        rec_a["extra"] = ({"gt_answer": "1"},)
        with self.assertRaises(HallusionSchemaError):
            validate_contract_a_record(rec_a)

        rec_b = build_fixture_contract_b()[0]
        rec_b["status"] = "failed"
        rec_b["error"] = "timeout"
        rec_b["gray"] = {"p_yes": float("nan"), "p_no": 0.5, "margin": 0.0}
        with self.assertRaises(HallusionSchemaError):
            validate_contract_b_record(rec_b)

        rec_b_bad_gid = build_fixture_contract_b()[0]
        rec_b_bad_gid["status"] = "failed"
        rec_b_bad_gid["error"] = "partial"
        rec_b_bad_gid["swap"]["swap_source_group_id"] = ""
        with self.assertRaises(HallusionSchemaError):
            validate_contract_b_record(rec_b_bad_gid)

        rec_c_list, _ = build_fixture_contract_c()
        correct_c = next(r for r in rec_c_list if r["cause"] == "Correct")
        with self.assertRaises(HallusionSchemaError):
            validate_contract_c_record(dict(correct_c, cause="LH", is_hallucination=True, is_lh_strict=True, is_lh_inclusive=True))
        with self.assertRaises(HallusionSchemaError):
            validate_contract_c_record(dict(correct_c, pair_cause="Correct", pair_all_correct=False))

        rec_e_list = build_fixture_contract_e()
        tech_e = next(r for r in rec_e_list if r["is_technical_error"])
        with self.assertRaises(HallusionSchemaError):
            validate_contract_e_record(dict(tech_e, p_language_hallucination=0.5))
        normal_e = next(r for r in rec_e_list if not r["is_technical_error"] and not r["is_format_violation"])
        with self.assertRaises(HallusionSchemaError):
            validate_contract_e_record(dict(normal_e, p_hallucination=None, risk_band="high"))
        with self.assertRaises(HallusionSchemaError):
            validate_contract_e_record(dict(normal_e, predicted_cause="technical_error"))

    def test_decision_tree_mixed_pair_categories_contract_d_support_and_evaluator_error_type(self) -> None:
        from worker.evaluators.hallusionbench import EvaluationError, score_hallusionbench_diagnostic
        from worker.hallusion.decision_tree import classify_contract_a
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_d,
            build_fixture_contract_e,
            build_fixture_ground_truth_map,
        )

        rec_a = build_fixture_contract_a()
        mixed = [dict(rec_a[0]), dict(rec_a[12])]
        mixed[1]["pair_key"] = mixed[0]["pair_key"]
        gt = build_fixture_ground_truth_map()
        with self.assertRaisesRegex(ValueError, "Mixed categories"):
            classify_contract_a(mixed, gt)

        rec_d = build_fixture_contract_d()
        causes_d, _ = classify_contract_a(rec_d, gt)
        self.assertEqual(len(causes_d), 24)

        bad_lenient_rows = [{
            "sample_id": "s1", "question": "Q?", "category": "VD", "subcategory": "ocr",
            "set_id": "1", "visual_input": 1, "inference_status": "FAILED",
            "gt_answer": None, "figure_key": None,
        }]
        with self.assertRaises(EvaluationError):
            score_hallusionbench_diagnostic(bad_lenient_rows)

        paired_e = {r["sample_id"]: r for r in build_fixture_contract_e(detector_mode="paired_audit")}
        self.assertEqual(paired_e["hb-VD-chart-1-1-0-v2"]["signals"]["d1_invariant_flag"], 0)

    def test_splits_tampered_json_and_vcd_report_metadata_splits_and_pair_error_bucket(self) -> None:
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_d,
            build_fixture_ground_truth_map,
        )
        from worker.hallusion.splits import build_group_splits, load_splits_json, save_splits_json
        from worker.hallusion.vcd_report import build_vcd_comparison_report, format_vcd_report_markdown

        rec_a = build_fixture_contract_a()
        splits = build_group_splits(rec_a, dev_ratio=0.30, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tampered.json"
            save_splits_json(splits, p)
            raw = json.loads(p.read_text(encoding="utf-8"))
            raw["group_to_split"][raw["dev_group_ids"][0]] = "test"
            p.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_splits_json(p)

            raw2 = splits.to_dict()
            raw2["sample_to_split"][rec_a[0]["sample_id"]] = "train"
            p.write_text(json.dumps(raw2), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_splits_json(p)

        rec_d = build_fixture_contract_d()
        gt = build_fixture_ground_truth_map()
        report = build_vcd_comparison_report(rec_a, rec_d, gt, split_assignment=splits)
        self.assertIn("by_split", report)
        self.assertEqual(set(report["by_split"].keys()), {"dev", "test"})
        self.assertIn("Split:", format_vcd_report_markdown(report))
        self.assertEqual(report["transitions"]["pair"]["incomplete_or_error"], 4)

        bad_meta = build_fixture_contract_d()
        bad_meta[0]["data_quality_flag"] = "source_label_conflict"
        with self.assertRaisesRegex(ValueError, "data_quality_flag"):
            build_vcd_comparison_report(rec_a, bad_meta, gt)


class HallusionRound2PerfAndPipelineTests(unittest.TestCase):
    def test_jsonl_streaming_roundtrip_preserves_unicode_line_separators_and_bom(self) -> None:
        from worker.hallusion.fixtures import build_fixture_contract_a
        from worker.hallusion.schemas import read_jsonl, validate_contract_a_record, write_jsonl

        rec = build_fixture_contract_a()[0]
        rec["raw_response"] = "Yes\u2028LineSep\u2029ParaSep\u0085NextLine"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unicode_sep.jsonl"
            write_jsonl(path, (r for r in [rec]), validator=validate_contract_a_record)
            loaded = read_jsonl(path, validator=validate_contract_a_record)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["raw_response"], rec["raw_response"])

            bom_path = Path(tmp) / "bom_crlf.jsonl"
            bom_path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes().replace(b"\n", b"\r\n"))
            loaded_bom = read_jsonl(bom_path, validator=validate_contract_a_record)
            self.assertEqual(loaded_bom[0]["raw_response"], rec["raw_response"])

    def test_dataset_png_fallback_caches_directory_listing_once_per_parent(self) -> None:
        adapter = get_dataset_adapter("hallusionbench")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_dir = root / "images"
            sub = img_dir / "VD" / "ocr"
            sub.mkdir(parents=True)
            for idx in range(3):
                (sub / f"{idx}_0.PNG").write_bytes(b"\x89PNG\r\n\x1a\n")
            src = root / "hb.json"
            src.write_text(
                json.dumps([
                    {
                        "category": "VD", "subcategory": "ocr", "visual_input": 1,
                        "set_id": str(idx), "figure_id": "0", "question_id": "0",
                        "question": f"Q{idx}?", "gt_answer": "1",
                        "filename": f"VD/ocr/{idx}_0.png",
                    }
                    for idx in range(3)
                ]),
                encoding="utf-8",
            )
            real_is_file = Path.is_file
            real_iterdir = Path.iterdir
            iterdir_calls = 0

            def fake_is_file(self_path: Path) -> bool:
                if self_path.suffix == ".png":
                    return False
                return real_is_file(self_path)

            def counting_iterdir(self_path: Path):
                nonlocal iterdir_calls
                iterdir_calls += 1
                return real_iterdir(self_path)

            with mock.patch.object(Path, "is_file", fake_is_file), \
                 mock.patch.object(Path, "iterdir", counting_iterdir):
                samples = adapter.load(src, image_dir=img_dir, require_images=True)
            self.assertEqual(len(samples), 3)
            self.assertEqual(iterdir_calls, 1)

    def test_contract_e_rejects_nan_in_signals_and_atomic_write_json_rejects_nan(self) -> None:
        from worker.hallusion.fixtures import build_fixture_contract_e
        from worker.hallusion.schemas import (
            HallusionSchemaError,
            atomic_write_json,
            validate_contract_e_record,
        )

        rec_e = build_fixture_contract_e()[0]
        rec_e["signals"] = {"nested": {"delta_p_gray": float("nan")}}
        with self.assertRaises(HallusionSchemaError):
            validate_contract_e_record(rec_e)

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "bad.json"
            with self.assertRaises(HallusionSchemaError):
                atomic_write_json(target, {"score": float("inf")})
            self.assertFalse(target.exists())

    def test_clis_guard_input_equals_output_and_exit_cleanly_on_error(self) -> None:
        from contextlib import redirect_stderr
        import io
        from worker.hallusion import bundle_export, decision_tree, splits, vcd_report
        from worker.hallusion.fixtures import write_fixture_pack

        with tempfile.TemporaryDirectory() as tmp:
            pack = write_fixture_pack(Path(tmp) / "pack")
            orig_bytes = pack["contract_a"].read_bytes()

            with redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    decision_tree.main([
                        "--baseline", str(pack["contract_a"]),
                        "--dataset", str(pack["dataset"]),
                        "--output", str(pack["contract_a"]),
                    ])
                self.assertNotEqual(cm.exception.code, 0)
                self.assertEqual(pack["contract_a"].read_bytes(), orig_bytes)

                out_same = Path(tmp) / "same.json"
                with self.assertRaises(SystemExit) as cm2:
                    vcd_report.main([
                        "--baseline", str(pack["contract_a"]),
                        "--vcd", str(pack["contract_d"]),
                        "--dataset", str(pack["dataset"]),
                        "--output", str(out_same),
                        "--markdown-out", str(out_same),
                    ])
                self.assertNotEqual(cm2.exception.code, 0)

                with self.assertRaises(SystemExit) as cm3:
                    bundle_export.main([
                        "--baseline", str(pack["contract_a"]),
                        "--causes", str(pack["contract_c"]),
                        "--output", str(pack["contract_c"]),
                    ])
                self.assertNotEqual(cm3.exception.code, 0)

                with self.assertRaises(SystemExit) as cm4:
                    splits.main([
                        "--dataset", str(pack["dataset"]),
                        "--output", str(pack["dataset"]),
                    ])
                self.assertNotEqual(cm4.exception.code, 0)

            out_c = Path(tmp) / "causes_out.jsonl"
            out_sum = Path(tmp) / "summary_out.json"
            decision_tree.main([
                "--baseline", str(pack["contract_a"]),
                "--dataset", str(pack["dataset"]),
                "--splits", str(pack["splits"]),
                "--output", str(out_c),
                "--summary-out", str(out_sum),
            ])
            self.assertTrue(out_c.is_file())
            self.assertTrue(out_sum.is_file())

    def test_evaluator_preserves_data_quality_flag_and_wraps_diagnostic_value_error(self) -> None:
        from worker.evaluators.hallusionbench import EvaluationError, score_hallusionbench_rows
        from worker.hallusion.splits import load_splits_json

        rows = [
            {
                "sample_id": "k1", "question": "Q1?", "gt_answer": "0", "model_answer": "Yes",
                "inference_status": "COMPLETED", "category": "VS", "subcategory": "map",
                "visual_input_raw": "2", "pair_key": "VS-map-10-1", "figure_key": "VS-map-10-2",
                "group_id": "VS-map-10", "data_quality_flag": "source_label_conflict",
            },
        ]
        samples, _ = score_hallusionbench_rows(rows)
        self.assertEqual(samples[0]["metadata"]["data_quality_flag"], "source_label_conflict")
        self.assertEqual(samples[0]["metadata"]["group_id"], "VS-map-10")

        mixed_rows = [
            {
                "sample_id": "m1", "question": "Q1?", "gt_answer": "1", "model_answer": "Yes",
                "inference_status": "COMPLETED", "category": "VS", "visual_input_raw": "0", "pair_key": "shared",
            },
            {
                "sample_id": "m2", "question": "Q2?", "gt_answer": "0", "model_answer": "No",
                "inference_status": "COMPLETED", "category": "VD", "visual_input_raw": "1", "pair_key": "shared", "figure_key": "f1",
            },
        ]
        with self.assertRaises(EvaluationError):
            score_hallusionbench_rows(mixed_rows)

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad_strata.json"
            bad.write_text(json.dumps({
                "seed": 42, "dev_ratio": 0.3,
                "dev_group_ids": ["g1"], "test_group_ids": ["g2"],
                "group_to_split": {"g1": "dev", "g2": "test"},
                "sample_to_split": {"s1": "dev", "s2": "test"},
                "strata_summary": None,
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_splits_json(bad)

    def test_clis_expose_non_empty_help_descriptions_without_docstrings(self) -> None:
        from contextlib import redirect_stdout
        import io
        from worker.hallusion import bundle_export, decision_tree, splits, vcd_report

        for mod, expected_token in (
            (splits, "Dev/Test"),
            (decision_tree, "Figure 3"),
            (vcd_report, "VCD"),
            (bundle_export, "Run Bundle"),
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                with self.assertRaises(SystemExit) as cm:
                    mod.main(["--help"])
            self.assertEqual(cm.exception.code, 0)
            self.assertIn(expected_token, " ".join(buf.getvalue().split()))

    def test_unsupported_category_fails_fast_even_when_all_predictions_correct_and_group_metrics_is_public(
        self,
    ) -> None:
        from worker.evaluators.hallusionbench import hallusion_group_metrics
        from worker.hallusion.decision_tree import classify_contract_a
        from worker.hallusion.fixtures import build_fixture_contract_a

        metrics = hallusion_group_metrics([
            {"is_correct": True, "figure_key": "f1", "pair_key": "p1"},
            {"is_correct": True, "figure_key": "f1", "pair_key": "p1"},
        ])
        self.assertEqual(metrics["aAcc"], 1.0)
        self.assertEqual(metrics["qAcc"], 1.0)

        rec = dict(build_fixture_contract_a()[0])
        rec["category"] = "UNKNOWN"
        rec["raw_response"] = "Yes"
        with self.assertRaises(ValueError):
            classify_contract_a(
                [rec],
                {rec["sample_id"]: "yes"},
                strict_contract_a=False,
            )


class TestMitigationRouter(unittest.TestCase):
    def _fixture_inputs(self):
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_d,
            build_fixture_contract_e,
            build_fixture_dataset_rows,
            build_fixture_ground_truth_map,
        )
        from worker.hallusion.splits import build_group_splits

        dataset_rows = build_fixture_dataset_rows()
        base = build_fixture_contract_a()
        splits = build_group_splits(base, dev_ratio=0.30, seed=42)
        vcd = build_fixture_contract_d()
        det = build_fixture_contract_e(detector_mode="single_sample")
        gt_map = build_fixture_ground_truth_map()

        ocr_rows = []
        for rec in base:
            sub = rec["subcategory"]
            vis = rec["visual_input"]
            if vis > 0 and sub in {"ocr", "table"} and rec["status"] == "completed":
                # Mark first visual ocr & table rows as contradicted by OCR for routing tests.
                ocr_rows.append({
                    "run_id": rec["run_id"],
                    "sample_id": rec["sample_id"],
                    "subcategory": sub,
                    "visual_input": vis,
                    "status": "evaluated",
                    "verdict": "contradicted" if vis == 2 else "supported",
                    "ocr_conflict_signal": 1 if vis == 2 else 0,
                })
            elif vis > 0 and sub == "chart":
                # Even if a malformed/adversarial OCR row existed for chart, router MUST exclude chart.
                ocr_rows.append({
                    "run_id": rec["run_id"],
                    "sample_id": rec["sample_id"],
                    "subcategory": sub,
                    "visual_input": vis,
                    "status": "evaluated",
                    "verdict": "contradicted",
                    "ocr_conflict_signal": 1,
                })
            else:
                ocr_rows.append({
                    "run_id": rec["run_id"],
                    "sample_id": rec["sample_id"],
                    "subcategory": sub,
                    "visual_input": vis,
                    "status": "skipped",
                    "verdict": "uncertain",
                    "ocr_conflict_signal": 0,
                })
        return base, vcd, det, ocr_rows, dataset_rows, gt_map, splits

    def test_router_anti_leakage_gt_invariance(self) -> None:
        from copy import deepcopy
        from worker.hallusion.mitigation_router import route_records

        base, vcd, det, ocr_rows, _, _, _ = self._fixture_inputs()
        clean_out = route_records(
            base, vcd, det, ocr_rows,
            policy="hybrid_ocr_selective_vcd", tau=0.45, ocr_mode="override", ocr_scope="ocr_and_table",
        )
        poisoned_base = deepcopy(base)
        poisoned_vcd = deepcopy(vcd)
        poisoned_det = deepcopy(det)
        for row in poisoned_base:
            row["gt_answer"] = "0"
            row["reference"] = "no"
        for row in poisoned_vcd:
            row["gt_answer"] = "1"
        for row in poisoned_det:
            row["gt_answer"] = "1"

        poisoned_out = route_records(
            poisoned_base, poisoned_vcd, poisoned_det, ocr_rows,
            policy="hybrid_ocr_selective_vcd", tau=0.45, ocr_mode="override", ocr_scope="ocr_and_table",
        )
        self.assertEqual(clean_out, poisoned_out)
        for rec in poisoned_out:
            self.assertNotIn("gt_answer", rec)
            self.assertNotIn("reference", rec)

    def test_router_preserves_v0_and_excludes_chart_from_ocr_override(self) -> None:
        from worker.hallusion.mitigation_router import route_records

        base, vcd, det, ocr_rows, _, _, _ = self._fixture_inputs()
        out = route_records(
            base, vcd, det, ocr_rows,
            policy="hybrid_ocr_selective_vcd", tau=0.10, ocr_mode="override", ocr_scope="ocr_and_table",
        )
        by_id_base = {r["sample_id"]: r for r in base}
        v0_rows = [r for r in out if r["visual_input"] == 0]
        self.assertGreater(len(v0_rows), 0)
        for rec in v0_rows:
            self.assertFalse(rec["routing_decision"]["vcd_invoked"])
            self.assertEqual(rec["routing_decision"]["selected_source"], "baseline")
            self.assertEqual(rec["raw_response"], by_id_base[rec["sample_id"]]["raw_response"])

        chart_rows = [r for r in out if r["subcategory"] == "chart"]
        self.assertGreater(len(chart_rows), 0)
        for rec in chart_rows:
            self.assertNotEqual(rec["routing_decision"]["selected_source"], "ocr_override")

    def test_router_ocr_override_clears_yes_no_probs(self) -> None:
        from copy import deepcopy
        from worker.hallusion.mitigation_router import route_records

        base, vcd, det, ocr_rows, _, _, _ = self._fixture_inputs()
        base_snapshot = deepcopy(base)
        out = route_records(
            base, vcd, det, ocr_rows,
            policy="hybrid_ocr_selective_vcd", tau=0.50, ocr_mode="override", ocr_scope="ocr_and_table",
        )
        overrides = [r for r in out if r["routing_decision"]["selected_source"] == "ocr_override"]
        self.assertGreater(len(overrides), 0)
        by_id_base = {r["sample_id"]: r for r in base}
        for rec in overrides:
            orig = by_id_base[rec["sample_id"]]
            self.assertIsNone(rec["yes_no_probs"])
            self.assertFalse(rec["routing_decision"]["vcd_invoked"])
            self.assertNotEqual(rec["raw_response"].strip().lower(), orig["raw_response"].strip().lower())
            self.assertIn(rec["raw_response"], {"Yes", "No"})
        # Must not mutate caller inputs.
        self.assertEqual(base, base_snapshot)

    def test_select_tau_on_dev_respects_budget_and_fallback(self) -> None:
        from copy import deepcopy
        from worker.hallusion.mitigation_router import select_tau_on_dev

        base, vcd, det, _, dataset_rows, _, splits = self._fixture_inputs()
        res = select_tau_on_dev(
            base, vcd, det, dataset_rows, splits, max_vcd_call_rate=0.60,
        )
        self.assertLessEqual(res["vcd_call_rate_dev"], 0.60 + 1e-9)
        self.assertFalse(res["budget_fallback_applied"])

        # Force every dev sample to p_hallucination == 1.0 -> no tau in TAU_GRID satisfies budget <= 0.60.
        all_one_det = deepcopy(det)
        for row in all_one_det:
            if row["p_hallucination"] is not None:
                row["p_hallucination"] = 1.0
        fb = select_tau_on_dev(
            base, vcd, all_one_det, dataset_rows, splits, max_vcd_call_rate=0.60,
        )
        self.assertEqual(fb["selected_tau"], 1.0)
        self.assertTrue(fb["budget_fallback_applied"])
        self.assertEqual(fb["vcd_call_rate_dev"], 0.0)

    def test_report_includes_pareto_and_warning_only_comparison(self) -> None:
        from worker.hallusion.mitigation_router import (
            PARETO_BUDGETS,
            build_selective_mitigation_report,
            render_selective_mitigation_markdown,
        )

        base, vcd, det, ocr_rows, dataset_rows, _, splits = self._fixture_inputs()
        report = build_selective_mitigation_report(
            base, vcd, det, ocr_rows, dataset_rows, splits,
            detector_mode="single_sample", max_vcd_call_rate=0.60,
        )
        policies = report["policies"]
        for key in (
            "baseline",
            "always_vcd",
            "prob_gated_vcd",
            "hybrid_ocr_override_table_only",
            "hybrid_ocr_override_ocr_and_table",
            "hybrid_ocr_warning_only",
        ):
            self.assertIn(key, policies)
            self.assertIn("dev", policies[key])
            self.assertIn("test", policies[key])
            saved = policies[key]["test"]["vcd_compute_saved"]
            self.assertGreaterEqual(saved, 0.0)
            self.assertLessEqual(saved, 1.0)
            self.assertEqual(policies[key]["overall"]["v0_vcd_invoked"], 0)
            self.assertEqual(policies[key]["overall"]["chart_ocr_override"], 0)

        self.assertEqual([item["max_vcd_call_rate"] for item in report["pareto_budgets"]], list(PARETO_BUDGETS))
        md = render_selective_mitigation_markdown(report)
        self.assertIn("Selective Mitigation", md)
        self.assertIn("Pareto", md)

    def test_router_rejects_mismatched_model_identity_and_detector_mode(self) -> None:
        from copy import deepcopy
        from worker.hallusion.mitigation_router import build_selective_mitigation_report, route_records

        base, vcd, det, ocr_rows, dataset_rows, _, splits = self._fixture_inputs()
        bad_vcd = deepcopy(vcd)
        bad_vcd[0]["model_id"] = "Qwen/Qwen3-VL-4B-Instruct"
        with self.assertRaisesRegex(ValueError, "model_id"):
            route_records(base, bad_vcd, det, ocr_rows, policy="always_vcd")

        with self.assertRaisesRegex(ValueError, "detector_mode"):
            build_selective_mitigation_report(
                base, vcd, det, ocr_rows, dataset_rows, splits,
                detector_mode="paired_audit",
            )


class TestValidatePa2Record(unittest.TestCase):
    def _canonical_record(self) -> dict:
        from worker.hallusion.fixtures import build_fixture_contract_a

        rec = dict(next(
            r for r in build_fixture_contract_a()
            if r["visual_input"] in {1, 2} and r["subcategory"] in {"ocr", "table"} and r["status"] == "completed"
        ))
        rec["mode"] = "pa2_ocr_grounded"
        rec["ocr_lines_count"] = 12
        rec["ocr_tags"] = ["LARGE_TITLE", "BODY"]
        return rec

    def _legacy_record(self) -> dict:
        return {
            "sample_id": "hb-VS-table-0-1-0-v1",
            "model": "qwen3-vl-4b-instruct",
            "method": "pa2_ocr_grounded_prompt",
            "subcategory": "table",
            "visual_input": 1,
            "ocr_lines_count": 2,
            "ocr_tags": ["LARGE_TITLE", "BODY"],
            "prompt": "Detected text...\nAnswer with Yes or No only.",
            "status": "completed",
            "error": None,
            "raw_response": "Yes",
            "yes_no_probs": {
                "p_yes": 0.9,
                "p_no": 0.1,
                "margin": 2.197,
            },
            "elapsed_ms": 1200.5,
        }

    def test_accepts_canonical_pa2_record_and_checks_expected_model_id(self) -> None:
        from worker.hallusion.schemas import HallusionSchemaError, validate_pa2_record

        rec = self._canonical_record()
        validated = validate_pa2_record(rec, expected_model_id=rec["model_id"])
        self.assertEqual(validated["mode"], "pa2_ocr_grounded")
        self.assertEqual(validated["ocr_lines_count"], 12)
        self.assertEqual(validated["ocr_tags"], ["LARGE_TITLE", "BODY"])

        with self.assertRaises(HallusionSchemaError):
            validate_pa2_record(rec, expected_model_id="Qwen/Qwen3-VL-4B-Instruct")

    def test_accepts_legacy_kaggle_pa2_record_and_validates_slug_identity(self) -> None:
        from worker.hallusion.schemas import HallusionSchemaError, validate_pa2_record

        rec = self._legacy_record()
        validated = validate_pa2_record(rec, expected_model_id="Qwen/Qwen3-VL-4B-Instruct")
        self.assertEqual(validated["method"], "pa2_ocr_grounded_prompt")
        self.assertEqual(validated["sample_id"], "hb-VS-table-0-1-0-v1")

        # Failed legacy record is also valid when raw_response is None and error is non-empty.
        failed = dict(rec, status="failed", error="CUDA OOM", raw_response=None, yes_no_probs=None)
        validated_failed = validate_pa2_record(failed, expected_model_id="Qwen/Qwen3-VL-4B-Instruct")
        self.assertEqual(validated_failed["status"], "failed")

        # Legacy Kaggle research files may include non-chart visual rows (e.g. map/video) that the router ignores.
        legacy_map = validate_pa2_record(dict(rec, subcategory="map"), expected_model_id="Qwen/Qwen3-VL-4B-Instruct")
        self.assertEqual(legacy_map["subcategory"], "map")

        # Unknown slug must fail.
        with self.assertRaises(HallusionSchemaError):
            validate_pa2_record(dict(rec, model="unknown-model-99b"), expected_model_id="Qwen/Qwen3-VL-4B-Instruct")

        # Slug resolving to a different model_id than expected must fail.
        with self.assertRaises(HallusionSchemaError):
            validate_pa2_record(rec, expected_model_id="HuggingFaceTB/SmolVLM2-2.2B-Instruct")

    def test_rejects_v0_chart_out_of_scope_gt_leakage_and_invalid_fields(self) -> None:
        from worker.hallusion.schemas import HallusionSchemaError, validate_pa2_record

        canonical = self._canonical_record()
        legacy = self._legacy_record()

        # v=0 forbidden
        with self.assertRaises(HallusionSchemaError):
            validate_pa2_record(dict(legacy, visual_input=0))
        with self.assertRaises(HallusionSchemaError):
            validate_pa2_record(dict(canonical, visual_input=0, figure_key=None, image_ref=None))

        # chart and non-ocr/table subcategories forbidden
        with self.assertRaises(HallusionSchemaError):
            validate_pa2_record(dict(legacy, subcategory="chart"))
        with self.assertRaises(HallusionSchemaError):
            validate_pa2_record(dict(canonical, subcategory="illusion"))

        # GT leakage forbidden (top-level and nested)
        with self.assertRaises(HallusionSchemaError):
            validate_pa2_record(dict(legacy, gt_answer="1"))
        with self.assertRaises(HallusionSchemaError):
            validate_pa2_record(dict(canonical, extra={"reference": "yes"}))

        # Invalid ocr_lines_count / ocr_tags / non-finite margin / wrong mode-method
        with self.assertRaises(HallusionSchemaError):
            validate_pa2_record(dict(canonical, ocr_lines_count=-1))
        with self.assertRaises(HallusionSchemaError):
            validate_pa2_record(dict(canonical, ocr_tags=[123]))
        bad_probs = dict(legacy)
        bad_probs["yes_no_probs"] = {"p_yes": 0.5, "p_no": 0.5, "margin": float("nan")}
        with self.assertRaises(HallusionSchemaError):
            validate_pa2_record(bad_probs)
        with self.assertRaises(HallusionSchemaError):
            validate_pa2_record(dict(legacy, method="pa3_observe_then_answer"))


class _StrictNoGtMapping(Mapping):
    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = dict(data)

    def __getitem__(self, key: str) -> Any:
        from worker.hallusion.schemas import FORBIDDEN_INFERENCE_KEYS

        if isinstance(key, str) and key.strip().lower() in FORBIDDEN_INFERENCE_KEYS:
            raise AssertionError(f"Forbidden GT key accessed during routing: {key!r}")
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


class TestStage2OptionARouter(unittest.TestCase):
    def _stage2_fixture_inputs(self):
        from copy import deepcopy
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_b,
            build_fixture_contract_d,
            build_fixture_dataset_rows,
            build_fixture_ground_truth_map,
        )
        from worker.hallusion.splits import build_group_splits

        dataset_rows = build_fixture_dataset_rows()
        base = build_fixture_contract_a()
        splits = build_group_splits(base, dev_ratio=0.30, seed=42)
        vcd = build_fixture_contract_d()
        perturb = build_fixture_contract_b()
        gt_map = build_fixture_ground_truth_map()

        ocr_rows = []
        pa2_rows = []
        for rec in base:
            sid = rec["sample_id"]
            sub = rec["subcategory"]
            vis = rec["visual_input"]
            if vis > 0 and sub == "table" and rec["status"] == "completed":
                ocr_rows.append({
                    "run_id": rec["run_id"],
                    "sample_id": sid,
                    "subcategory": sub,
                    "visual_input": vis,
                    "status": "evaluated",
                    "verdict": "contradicted" if vis == 2 else "supported",
                    "evidence_lines": ["Row A: 10", "Row B: 20"],
                    "finding": {
                        "detector_id": "hb-ocr-v2",
                        "claim": "OCR verifies table row pair comparison for Row A vs Row B",
                        "verdict": "contradicted" if vis == 2 else "supported",
                        "evidence": "Row A: 10; Row B: 20",
                    },
                })
            elif vis > 0 and sub == "ocr" and rec["status"] == "completed":
                # vis==1 -> entity_positive (inferred="yes"), vis==2 -> negative_absence (inferred="no")
                is_entity_pos = vis == 1
                parsed = "yes" if str(rec["raw_response"]).strip().lower().startswith("yes") else "no"
                if is_entity_pos:
                    verdict = "supported" if parsed == "yes" else "contradicted"
                else:
                    verdict = "supported" if parsed == "no" else "contradicted"
                ocr_rows.append({
                    "run_id": rec["run_id"],
                    "sample_id": sid,
                    "subcategory": sub,
                    "visual_input": vis,
                    "status": "evaluated",
                    "verdict": verdict,
                    "evidence_lines": ["Forrest Gump", "From the studio of The Shawshank Redemption"],
                    "finding": {
                        "detector_id": "hb-ocr-v2",
                        "claim": "OCR checked presence of target phrase in image",
                        "verdict": verdict,
                        "evidence": "Forrest Gump",
                    },
                })
            elif vis > 0 and sub == "chart":
                # Adversarial chart OCR row must be ignored by Stage 2 router.
                ocr_rows.append({
                    "run_id": rec["run_id"],
                    "sample_id": sid,
                    "subcategory": sub,
                    "visual_input": vis,
                    "status": "evaluated",
                    "verdict": "contradicted",
                    "evidence_lines": ["Chart 100"],
                    "finding": {
                        "detector_id": "hb-ocr-v2",
                        "claim": "OCR verifies numeric range 100",
                        "verdict": "contradicted",
                        "evidence": "Chart 100",
                    },
                })
            else:
                ocr_rows.append({
                    "run_id": rec["run_id"],
                    "sample_id": sid,
                    "subcategory": sub,
                    "visual_input": vis,
                    "status": "skipped",
                    "verdict": "uncertain",
                    "evidence_lines": [],
                    "finding": None,
                })

            if vis > 0 and sub in {"ocr", "table"} and rec["status"] == "completed":
                pa2_rec = deepcopy(rec)
                pa2_rec["mode"] = "pa2_ocr_grounded"
                pa2_rec["ocr_lines_count"] = 2
                pa2_rec["ocr_tags"] = ["LARGE_TITLE", "SMALL_FINEPRINT"]
                # Make PA-2 strongly vote No on ocr vis==1 (Shawshank trap) to verify divergence from O_pos.
                if sub == "ocr" and vis == 1:
                    pa2_rec["raw_response"] = "No"
                    pa2_rec["yes_no_probs"] = {
                        "p_yes": 0.05,
                        "p_no": 0.95,
                        "p_yes_raw": 0.05,
                        "p_no_raw": 0.95,
                        "logit_yes": -1.5,
                        "logit_no": 1.5,
                        "margin": -3.0,
                    }
                pa2_rows.append(pa2_rec)
        return base, vcd, ocr_rows, pa2_rows, perturb, dataset_rows, gt_map, splits

    def test_stage2_priority_invariants_and_shawshank_divergence(self) -> None:
        from worker.evaluators.hallusionbench import parse_yes_no
        from worker.hallusion.mitigation_router import (
            STAGE2_PRESETS,
            route_stage2_records,
        )

        base, vcd, ocr_rows, pa2_rows, _, _, _, _ = self._stage2_fixture_inputs()
        # Add an explicit format_violation on a non-ocr/table visual sample to verify guard_passthrough -> RED_NEEDS_REVIEW.
        fmt_target = next(
            r for r in base
            if r["visual_input"] > 0 and r["subcategory"] not in {"ocr", "table"} and r["status"] == "completed"
        )
        fmt_target["raw_response"] = "Maybe yes or no"
        params = {"b0": 0.25, "b_base": 0.0, "b_vcd": 0.0, "delta": 2.0, "b_pa2": 0.0}

        by_id_base = {r["sample_id"]: r for r in base}
        for preset in STAGE2_PRESETS:
            routed = route_stage2_records(
                base, params, preset=preset, vcd_records=vcd, ocr_results=ocr_rows, pa2_records=pa2_rows
            )
            self.assertEqual(len(routed), len(base))
            for rec in routed:
                s2 = rec["stage2_routing"]
                orig = by_id_base[rec["sample_id"]]
                self.assertEqual(rec["baseline_raw_response"], orig["raw_response"])
                self.assertIn(
                    rec["routing_decision"]["selected_source"],
                    {"baseline", "vcd", "ocr_override", "pa2_ocr_grounded"},
                )
                if orig["visual_input"] == 0:
                    self.assertEqual(s2["action_source"], "guard_passthrough")
                    self.assertEqual(s2["risk_zone"], "GUARD_UNTOUCHED")
                    self.assertFalse(s2["vcd_invoked"])
                    self.assertFalse(s2["pa2_invoked"])
                    self.assertEqual(rec["raw_response"], orig["raw_response"])
                elif orig["status"] != "completed" or parse_yes_no(orig["raw_response"]) is None:
                    self.assertEqual(s2["action_source"], "guard_passthrough")
                    self.assertEqual(s2["risk_zone"], "RED_NEEDS_REVIEW")
                    self.assertFalse(s2["vcd_invoked"])
                    self.assertFalse(s2["pa2_invoked"])
                elif orig["subcategory"] == "chart":
                    self.assertNotIn(
                        s2["action_source"],
                        {"ocr_u4_structural", "ocr_u4_positive_evidence", "pa2_ocr_grounded_prompt"},
                    )
                    self.assertFalse(s2["pa2_invoked"])

        # Shawshank trap verification: entity_positive OCR sample diverges between P13 and P13+PA2.
        r_p13 = {
            r["sample_id"]: r
            for r in route_stage2_records(
                base, params, preset="P13_Esel_O_pos", vcd_records=vcd, ocr_results=ocr_rows, pa2_records=pa2_rows
            )
        }
        r_pa2 = {
            r["sample_id"]: r
            for r in route_stage2_records(
                base, params, preset="P13_PA2_ocr_table", vcd_records=vcd, ocr_results=ocr_rows, pa2_records=pa2_rows
            )
        }
        entity_pos_sid = next(
            r["sample_id"] for r in base if r["subcategory"] == "ocr" and r["visual_input"] == 1 and r["status"] == "completed"
        )
        self.assertEqual(r_p13[entity_pos_sid]["stage2_routing"]["action_source"], "ocr_u4_positive_evidence")
        self.assertEqual(r_p13[entity_pos_sid]["stage2_routing"]["verified_decision"], "yes")
        self.assertEqual(r_p13[entity_pos_sid]["stage2_routing"]["risk_zone"], "GREEN_VERIFIED")
        self.assertEqual(r_p13[entity_pos_sid]["raw_response"], "Yes")
        self.assertIsNone(r_p13[entity_pos_sid]["yes_no_probs"])

        self.assertEqual(r_pa2[entity_pos_sid]["stage2_routing"]["action_source"], "pa2_ocr_grounded_prompt")
        self.assertEqual(r_pa2[entity_pos_sid]["stage2_routing"]["verified_decision"], "no")
        self.assertTrue(r_pa2[entity_pos_sid]["stage2_routing"]["pa2_invoked"])
        self.assertEqual(r_pa2[entity_pos_sid]["routing_decision"]["selected_source"], "pa2_ocr_grounded")
        self.assertEqual(r_pa2[entity_pos_sid]["raw_response"], "No")
        self.assertIsNone(r_pa2[entity_pos_sid]["yes_no_probs"])

        # Structural table sample stays GREEN_VERIFIED in both P13 and P13+PA2.
        struct_sid = next(
            r["sample_id"] for r in base if r["subcategory"] == "table" and r["visual_input"] == 2 and r["status"] == "completed"
        )
        self.assertEqual(r_p13[struct_sid]["stage2_routing"]["risk_zone"], "GREEN_VERIFIED")
        self.assertEqual(r_pa2[struct_sid]["stage2_routing"]["action_source"], "ocr_u4_structural")
        self.assertEqual(r_pa2[struct_sid]["stage2_routing"]["risk_zone"], "GREEN_VERIFIED")

        # negative_absence OCR sample is NOT overridden by O_pos in P13.
        neg_abs_sid = next(
            r["sample_id"] for r in base if r["subcategory"] == "ocr" and r["visual_input"] == 2 and r["status"] == "completed"
        )
        self.assertEqual(r_p13[neg_abs_sid]["stage2_routing"]["ocr_evidence_tier"], "negative_absence")
        self.assertNotIn(
            r_p13[neg_abs_sid]["stage2_routing"]["action_source"],
            {"ocr_u4_structural", "ocr_u4_positive_evidence"},
        )

    def test_stage2_zero_test_leakage_strict_no_gt_and_kuroshio_exclusion(self) -> None:
        from copy import deepcopy
        from worker.hallusion.mitigation_router import (
            fit_stage2_params_on_dev,
            route_stage2_records,
        )

        base, vcd, ocr_rows, pa2_rows, perturb, _, gt_map, splits = self._stage2_fixture_inputs()
        params_clean = fit_stage2_params_on_dev(
            base, gt_map, splits,
            vcd_records=vcd, ocr_results=ocr_rows, pa2_records=pa2_rows, perturb_records=perturb,
        )
        mutated_gt = dict(gt_map)
        for rec in base:
            if splits.split_for_sample(rec["sample_id"]) == "test":
                mutated_gt[rec["sample_id"]] = "no" if str(gt_map[rec["sample_id"]]).lower() in {"1", "yes"} else "yes"
        params_mutated = fit_stage2_params_on_dev(
            base, mutated_gt, splits,
            vcd_records=vcd, ocr_results=ocr_rows, pa2_records=pa2_rows, perturb_records=perturb,
        )
        self.assertEqual(params_clean, params_mutated)

        # Marking a dev sample as source_label_conflict excludes it from dev fitting.
        dev_visual_sid = next(
            r["sample_id"] for r in base
            if splits.split_for_sample(r["sample_id"]) == "dev" and r["visual_input"] > 0 and r["status"] == "completed"
        )
        flagged_base = deepcopy(base)
        for r in flagged_base:
            if r["sample_id"] == dev_visual_sid:
                r["data_quality_flag"] = "source_label_conflict"
        params_flagged = fit_stage2_params_on_dev(
            flagged_base, gt_map, splits,
            vcd_records=vcd, ocr_results=ocr_rows, pa2_records=pa2_rows, perturb_records=perturb,
        )
        self.assertEqual(
            params_flagged["dev_counts"]["visual_base_fitted"],
            params_clean["dev_counts"]["visual_base_fitted"] - 1,
        )

        # Strict no-GT wrapper must never trigger forbidden GT key access during routing.
        strict_base = [_StrictNoGtMapping(r) for r in base]
        strict_vcd = [_StrictNoGtMapping(r) for r in vcd]
        strict_ocr = [_StrictNoGtMapping(r) for r in ocr_rows]
        strict_pa2 = [_StrictNoGtMapping(r) for r in pa2_rows]
        routed = route_stage2_records(
            strict_base, params_clean, preset="P13_PA2_ocr_table",
            vcd_records=strict_vcd, ocr_results=strict_ocr, pa2_records=strict_pa2,
        )
        self.assertEqual(len(routed), len(base))

    def test_stage2_graceful_degradation_partial_missing_and_nan(self) -> None:
        from copy import deepcopy
        from worker.hallusion.mitigation_router import (
            fit_stage2_params_on_dev,
            route_stage2_records,
        )

        base, _, ocr_rows, pa2_rows, _, _, gt_map, splits = self._stage2_fixture_inputs()

        # 1) Missing VCD & perturb -> b0=0.0, b_vcd=0.0, delta=0.0; P13 degrades cleanly to P10.
        params_no_vcd = fit_stage2_params_on_dev(
            base, gt_map, splits, vcd_records=None, ocr_results=ocr_rows, pa2_records=None, perturb_records=None
        )
        self.assertEqual(params_no_vcd["b0"], 0.0)
        self.assertEqual(params_no_vcd["b_vcd"], 0.0)
        self.assertEqual(params_no_vcd["delta"], 0.0)
        routed_p13 = route_stage2_records(base, params_no_vcd, preset="P13_Esel_O_pos", vcd_records=None, ocr_results=ocr_rows)
        self.assertTrue(all(not r["stage2_routing"]["vcd_invoked"] for r in routed_p13))

        # 2) Missing/failed PA-2 on entity_positive sample under P13_PA2_ocr_table falls back to O_pos.
        entity_pos_sid = next(
            r["sample_id"] for r in base if r["subcategory"] == "ocr" and r["visual_input"] == 1 and r["status"] == "completed"
        )
        partial_pa2 = [deepcopy(r) for r in pa2_rows if r["sample_id"] != entity_pos_sid]
        routed_fb = route_stage2_records(
            base, {"b0": 0.0, "b_base": 0.0, "b_vcd": 0.0, "delta": 1.0, "b_pa2": 0.0},
            preset="P13_PA2_ocr_table", vcd_records=None, ocr_results=ocr_rows, pa2_records=partial_pa2,
        )
        fb_row = next(r for r in routed_fb if r["sample_id"] == entity_pos_sid)
        self.assertEqual(fb_row["stage2_routing"]["action_source"], "ocr_u4_positive_evidence")
        self.assertEqual(fb_row["stage2_routing"]["risk_zone"], "GREEN_VERIFIED")
        self.assertFalse(fb_row["stage2_routing"]["pa2_invoked"])

        # 3) Non-finite baseline margin -> degraded_passthrough + RED_NEEDS_REVIEW.
        from worker.evaluators.hallusionbench import parse_yes_no
        nan_base = deepcopy(base)
        nan_sid = next(
            r["sample_id"] for r in nan_base
            if r["visual_input"] > 0 and r["subcategory"] == "chart"
            and r["status"] == "completed" and parse_yes_no(r["raw_response"]) is not None
        )
        for r in nan_base:
            if r["sample_id"] == nan_sid:
                r["yes_no_probs"]["margin"] = float("nan")
        routed_nan = route_stage2_records(nan_base, params_no_vcd, preset="P10_C1_O_pos", ocr_results=ocr_rows)
        nan_row = next(r for r in routed_nan if r["sample_id"] == nan_sid)
        self.assertEqual(nan_row["stage2_routing"]["action_source"], "degraded_passthrough")
        self.assertEqual(nan_row["stage2_routing"]["risk_zone"], "RED_NEEDS_REVIEW")

    def test_u5_custom_thresholds_and_selective_vcd_id_export(self) -> None:
        from worker.hallusion.mitigation_router import (
            export_selective_vcd_candidate_ids,
            risk_zone_from_score,
        )

        self.assertEqual(risk_zone_from_score(None, is_guard=True), "GUARD_UNTOUCHED")
        self.assertEqual(risk_zone_from_score(0.1, is_ocr_verified=True), "GREEN_VERIFIED")
        self.assertEqual(risk_zone_from_score(1.5), "GREEN_AUTO_ACCEPT")
        self.assertEqual(risk_zone_from_score(0.8), "YELLOW_MITIGATE")
        self.assertEqual(risk_zone_from_score(0.49), "RED_NEEDS_REVIEW")
        self.assertEqual(risk_zone_from_score(float("nan")), "RED_NEEDS_REVIEW")
        # Custom thresholds
        self.assertEqual(risk_zone_from_score(1.8, green_min=2.0, yellow_min=0.75), "YELLOW_MITIGATE")
        self.assertEqual(risk_zone_from_score(0.7, green_min=2.0, yellow_min=0.75), "RED_NEEDS_REVIEW")

        base, _, ocr_rows, _, _, _, _, splits = self._stage2_fixture_inputs()
        # delta == 0.0 -> 0 candidates
        self.assertEqual(
            export_selective_vcd_candidate_ids(
                base, {"b_base": 0.0, "delta": 0.0}, ocr_results=ocr_rows, splits=splits, target_split="test"
            ),
            [],
        )
        # With large delta, candidates exclude v=0, dev rows, failed rows, and O_pos-resolved rows.
        cands = export_selective_vcd_candidate_ids(
            base, {"b_base": 0.0, "delta": 3.0}, ocr_results=ocr_rows, splits=splits, target_split="test"
        )
        by_id_base = {r["sample_id"]: r for r in base}
        for sid in cands:
            self.assertEqual(splits.split_for_sample(sid), "test")
            self.assertGreater(by_id_base[sid]["visual_input"], 0)
            self.assertEqual(by_id_base[sid]["status"], "completed")
            # Structural table / entity_positive ocr rows should not be in VCD candidates.
            self.assertNotEqual(by_id_base[sid]["subcategory"], "table")

    def test_stage2_report_oof_markdown_and_cli(self) -> None:
        from worker.hallusion.mitigation_router import (
            STAGE2_PRESETS,
            build_stage2_mitigation_report,
            main,
            render_stage2_mitigation_markdown,
        )
        from worker.hallusion.schemas import read_jsonl, write_jsonl
        from worker.hallusion.splits import save_splits_json

        base, vcd, ocr_rows, pa2_rows, perturb, dataset_rows, gt_map, splits = self._stage2_fixture_inputs()
        report = build_stage2_mitigation_report(
            base, gt_map, splits,
            vcd_records=vcd, ocr_results=ocr_rows, pa2_records=pa2_rows, perturb_records=perturb,
            include_dev_oof=True, oof_folds=3,
        )
        self.assertEqual(report["stage"], "stage2_option_a")
        self.assertEqual(report["default_preset"], "P13_Esel_O_pos")
        self.assertIn("baseline", report["presets"])
        for preset in STAGE2_PRESETS:
            self.assertIn(preset, report["presets"])
            t = report["presets"][preset]["test"]
            self.assertIn("qAcc", t)
            self.assertIn("bal_acc", t)
            self.assertIn("mcc", t)
            self.assertIn("mcnemar_p", t)
            self.assertIn("risk_zones_visual", t)
            self.assertEqual(t["v0_violations"], 0)
            self.assertEqual(t["chart_ocr_or_pa2_violations"], 0)
            self.assertIn("full_honest", report["presets"][preset])

        md = render_stage2_mitigation_markdown(report)
        self.assertIn("Stage 2", md)
        self.assertIn("P13_Esel_O_pos", md)
        self.assertIn("P13_PA2_ocr_table", md)

        # CLI --stage2 works WITHOUT --detector and supports --export-selective-vcd-ids
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p_base = write_jsonl(tmp_dir / "base.jsonl", base)
            p_vcd = write_jsonl(tmp_dir / "vcd.jsonl", vcd)
            p_ocr = write_jsonl(tmp_dir / "ocr.jsonl", ocr_rows)
            p_pa2 = write_jsonl(tmp_dir / "pa2.jsonl", pa2_rows)
            p_ds = tmp_dir / "HallusionBench.json"
            p_ds.write_text(json.dumps(dataset_rows), encoding="utf-8")
            p_splits = save_splits_json(splits, tmp_dir / "splits_v1.json")
            out_json = tmp_dir / "stage2_report.json"
            out_md = tmp_dir / "stage2_report.md"
            out_routed = tmp_dir / "routed_stage2.jsonl"
            out_ids = tmp_dir / "sel_vcd_ids.json"

            main([
                "--stage2",
                "--baseline", str(p_base),
                "--vcd", str(p_vcd),
                "--ocr", str(p_ocr),
                "--pa2", str(p_pa2),
                "--dataset", str(p_ds),
                "--splits", str(p_splits),
                "--output-json", str(out_json),
                "--output-md", str(out_md),
                "--preset", "P13_PA2_ocr_table",
                "--routed-out", str(out_routed),
                "--export-selective-vcd-ids", str(out_ids),
            ])
            loaded_report = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded_report["stage"], "stage2_option_a")
            self.assertTrue(out_md.is_file())
            routed_rows = read_jsonl(out_routed)
            self.assertEqual(len(routed_rows), len(base))
            exported_ids = json.loads(out_ids.read_text(encoding="utf-8"))
            self.assertIsInstance(exported_ids, list)


class TestStage2WebBridge(unittest.TestCase):
    def _build_stage2_bridge_fixture(self, tmp: Path, *, include_stage2: bool = True):
        from worker.hallusion.bundle_export import export_hallusion_run_bundle
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_c,
            build_fixture_contract_d,
            build_fixture_contract_e,
            build_fixture_ground_truth_map,
            write_fixture_pack,
        )
        from worker.hallusion.mitigation_router import (
            build_stage2_mitigation_report,
            route_stage2_records,
        )
        from worker.hallusion.schemas import atomic_write_json, write_jsonl
        from worker.hallusion.splits import build_group_splits

        art_dir = tmp / "artifacts"
        write_fixture_pack(art_dir)
        base = build_fixture_contract_a()
        causes, _ = build_fixture_contract_c()
        vcd = build_fixture_contract_d()
        det_single = build_fixture_contract_e(detector_mode="single_sample")
        gt_map = build_fixture_ground_truth_map()
        splits = build_group_splits(base, dev_ratio=0.30, seed=42)

        write_jsonl(art_dir / "baseline_records.jsonl", base)
        write_jsonl(art_dir / "cause_labels.jsonl", causes)
        write_jsonl(art_dir / "detector_single_sample.jsonl", det_single)
        write_jsonl(
            art_dir / "routed_hybrid_single_sample.jsonl",
            [dict(r, routing_decision={"policy": "hybrid", "selected_source": "baseline", "vcd_invoked": False}) for r in base],
        )

        if include_stage2:
            s2_report = build_stage2_mitigation_report(
                base, gt_map, splits, vcd_records=vcd, include_dev_oof=False
            )
            atomic_write_json(art_dir / "stage2_mitigation_report.json", s2_report)
            routed_s2 = route_stage2_records(
                base, s2_report["dev_params"], preset="P13_PA2_ocr_table", vcd_records=vcd
            )
            write_jsonl(art_dir / "routed_stage2_P13_PA2_ocr_table.jsonl", routed_s2)

        bundle = export_hallusion_run_bundle(base, causes, detector_records=None)
        return bundle, art_dir

    def test_detect_hallusion_surfaces_stage2_sidecars_and_preserves_stage1(self) -> None:
        from worker.detect_hallusion import run_hallusion_detection

        with tempfile.TemporaryDirectory() as tmp:
            bundle, art_dir = self._build_stage2_bridge_fixture(Path(tmp), include_stage2=True)
            result = run_hallusion_detection(bundle, backend="single_sample", artifacts_dir=art_dir)

            s2_summary = result["run_summary"]["stage2_mitigation"]
            self.assertIsNotNone(s2_summary)
            self.assertEqual(s2_summary["stage"], "stage2_option_a")
            self.assertEqual(s2_summary["active_routed_file"], "routed_stage2_P13_PA2_ocr_table.jsonl")

            for row in result["rows"]:
                for finding in row["findings"]:
                    self.assertEqual(set(finding.keys()), {"detector_id", "claim", "verdict", "evidence"})
                audit = row["audit"]
                self.assertIsNotNone(audit["mitigation_routing"])
                s2_audit = audit["stage2_mitigation"]
                self.assertIsNotNone(s2_audit)
                for key in (
                    "preset",
                    "action_source",
                    "verified_decision",
                    "cal_score",
                    "risk_zone",
                    "vcd_invoked",
                    "pa2_invoked",
                ):
                    self.assertIn(key, s2_audit)

    def test_detect_hallusion_stage1_only_and_degraded_return_none_stage2(self) -> None:
        from worker.detect_hallusion import run_hallusion_detection

        with tempfile.TemporaryDirectory() as tmp:
            bundle, art_dir = self._build_stage2_bridge_fixture(Path(tmp), include_stage2=False)
            res_s1 = run_hallusion_detection(bundle, backend="single_sample", artifacts_dir=art_dir)
            self.assertIsNone(res_s1["run_summary"]["stage2_mitigation"])
            self.assertTrue(all(r["audit"]["stage2_mitigation"] is None for r in res_s1["rows"]))

            res_deg = run_hallusion_detection(bundle, backend="single_sample", artifacts_dir=None)
            self.assertIsNone(res_deg["run_summary"]["stage2_mitigation"])
            self.assertTrue(all(r["audit"]["stage2_mitigation"] is None for r in res_deg["rows"]))

    def test_detect_hallusion_rejects_mismatched_stage2_model_id(self) -> None:
        from worker.detect_hallusion import run_hallusion_detection
        from worker.hallusion.schemas import atomic_write_json, read_jsonl, write_jsonl

        with tempfile.TemporaryDirectory() as tmp:
            bundle, art_dir = self._build_stage2_bridge_fixture(Path(tmp), include_stage2=True)
            # Case 1: mismatched model_id in stage2_mitigation_report.json
            rep_path = art_dir / "stage2_mitigation_report.json"
            bad_rep = json.loads(rep_path.read_text(encoding="utf-8"))
            bad_rep["model"]["id"] = "Qwen/Qwen3-VL-4B-Instruct"
            atomic_write_json(rep_path, bad_rep)
            with self.assertRaisesRegex(ValueError, "model_id"):
                run_hallusion_detection(bundle, backend="single_sample", artifacts_dir=art_dir)

        with tempfile.TemporaryDirectory() as tmp:
            bundle, art_dir = self._build_stage2_bridge_fixture(Path(tmp), include_stage2=True)
            # Case 2: mismatched model_id in routed_stage2_*.jsonl
            routed_path = art_dir / "routed_stage2_P13_PA2_ocr_table.jsonl"
            rows = read_jsonl(routed_path)
            rows[0]["model_id"] = "microsoft/Phi-4-multimodal-instruct"
            write_jsonl(routed_path, rows)
            with self.assertRaisesRegex(ValueError, "model_id"):
                run_hallusion_detection(bundle, backend="single_sample", artifacts_dir=art_dir)

    def test_register_web_runs_records_stage2_artifacts_flags(self) -> None:
        from worker.datasets import validate_run_bundle
        from worker.hallusion.register_web_runs import register_hallusion_web_run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, art_dir = self._build_stage2_bridge_fixture(root, include_stage2=True)
            out_dir = register_hallusion_web_run(
                art_dir, root / "no_images", root / "runs", slug="smolvlm2"
            )
            bundle_on_disk = json.loads((out_dir / "run-bundle.json").read_text(encoding="utf-8"))
            validate_run_bundle(bundle_on_disk)
            manifest = json.loads((out_dir / "hallusion-artifacts.json").read_text(encoding="utf-8"))
            self.assertIn("stage2_artifacts", manifest)
            s2_flags = manifest["stage2_artifacts"]
            self.assertTrue(s2_flags["stage2_mitigation_report.json"])
            self.assertTrue(s2_flags["routed_stage2_P13_PA2_ocr_table.jsonl"])
            self.assertFalse(s2_flags["routed_stage2_P13_Esel_O_pos.jsonl"])
            self.assertFalse(s2_flags["pa2_records.jsonl"])


class TestStage2CodeReviewFixes(unittest.TestCase):
    def test_equality_claim_is_structural_and_explicit_entity_is_not_false_positive(self) -> None:
        from worker.hallusion.mitigation_router import _fallback_classify_ocr_evidence_tier

        eq_row = {
            "subcategory": "ocr",
            "visual_input": 1,
            "status": "evaluated",
            "verdict": "contradicted",
            "evidence_lines": ["10", "12"],
            "finding": {
                "detector_id": "hb-ocr-v2",
                "claim": "OCR evidence for 10 == 12 is contradicted.",
                "verdict": "contradicted",
                "evidence": "10; 12",
            },
        }
        tier_eq, inferred_eq, _ = _fallback_classify_ocr_evidence_tier(eq_row, "yes")
        self.assertEqual(tier_eq, "structural_positive")
        self.assertEqual(inferred_eq, "no")

        entity_equal_row = {
            "subcategory": "ocr",
            "visual_input": 1,
            "status": "evaluated",
            "verdict": "supported",
            "evidence_lines": ["equal pay"],
            "finding": {
                "detector_id": "hb-ocr-v2",
                "claim": "OCR evidence for explicit entity 'equal pay' is supported.",
                "verdict": "supported",
                "evidence": "equal pay",
            },
        }
        tier_ent, inferred_ent, _ = _fallback_classify_ocr_evidence_tier(entity_equal_row, "yes")
        self.assertEqual(tier_ent, "entity_positive")
        self.assertEqual(inferred_ent, "yes")

        target_gt_row = {
            "subcategory": "ocr",
            "visual_input": 1,
            "status": "evaluated",
            "verdict": "supported",
            "evidence_lines": ["other text"],
            "finding": {
                "detector_id": "hb-ocr-v2",
                "claim": "OCR evidence for explicit target 'a > b' is supported.",
                "verdict": "supported",
                "evidence": "other text",
            },
        }
        tier_tgt, inferred_tgt, _ = _fallback_classify_ocr_evidence_tier(target_gt_row, "no")
        self.assertEqual(tier_tgt, "negative_absence")
        self.assertIsNone(inferred_tgt)

    def test_format_violation_excluded_from_red_zone_scored_denominator(self) -> None:
        from copy import deepcopy
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_ground_truth_map,
        )
        from worker.hallusion.mitigation_router import build_stage2_mitigation_report
        from worker.hallusion.splits import build_group_splits

        base = deepcopy(build_fixture_contract_a())
        gt_map = build_fixture_ground_truth_map()
        splits = build_group_splits(base, dev_ratio=0.30, seed=42)

        # Force every completed test visual sample to high confidence, then convert 1 into format_violation.
        for r in base:
            if splits.split_for_sample(r["sample_id"]) == "test" and r["visual_input"] > 0 and r["status"] == "completed":
                r["raw_response"] = "Yes"
                r["yes_no_probs"]["margin"] = 5.0
                r["yes_no_probs"]["logit_yes"] = 5.0
                r["yes_no_probs"]["logit_no"] = 0.0
        target = next(
            r for r in base
            if splits.split_for_sample(r["sample_id"]) == "test"
            and r["visual_input"] > 0 and r["status"] == "completed"
        )
        target["raw_response"] = "Yes or No, hard to tell"

        report = build_stage2_mitigation_report(base, gt_map, splits, include_dev_oof=False)
        red = report["presets"]["P10_C1_O_pos"]["test"]["risk_zones_visual"]["RED_NEEDS_REVIEW"]
        # Only technical_error + our 1 format_violation are in RED_NEEDS_REVIEW -> scored MUST be 0.
        self.assertGreaterEqual(red["count"], 1)
        self.assertEqual(red["scored"], 0)

    def test_strict_canonical_pa2_cross_checks_and_vcd_perturb_nan_gt_rejection(self) -> None:
        from copy import deepcopy
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_b,
            build_fixture_contract_d,
            build_fixture_ground_truth_map,
        )
        from worker.hallusion.mitigation_router import (
            fit_stage2_params_on_dev,
            route_stage2_records,
        )
        from worker.hallusion.schemas import HallusionSchemaError
        from worker.hallusion.splits import build_group_splits

        base = build_fixture_contract_a()
        vcd = build_fixture_contract_d()
        perturb = build_fixture_contract_b()
        gt_map = build_fixture_ground_truth_map()
        splits = build_group_splits(base, dev_ratio=0.30, seed=42)
        params = {"b0": 0.0, "b_base": 0.0, "b_vcd": 0.0, "delta": 1.0, "b_pa2": 0.0}

        sample_ocr = deepcopy(next(
            r for r in base if r["visual_input"] > 0 and r["subcategory"] in {"ocr", "table"} and r["status"] == "completed"
        ))
        sample_ocr["mode"] = "pa2_ocr_grounded"
        sample_ocr["ocr_lines_count"] = 1
        sample_ocr["ocr_tags"] = ["BODY"]

        # Mismatched model_revision on canonical PA-2 must fail.
        bad_rev_pa2 = deepcopy(sample_ocr)
        bad_rev_pa2["model_revision"] = "0" * 40
        with self.assertRaisesRegex(ValueError, "model_revision"):
            route_stage2_records(base, params, preset="P13_PA2_ocr_table", pa2_records=[bad_rev_pa2])

        # Mismatched pair_key on canonical PA-2 must fail.
        bad_pair_pa2 = deepcopy(sample_ocr)
        bad_pair_pa2["pair_key"] = "DIFFERENT-PAIR"
        with self.assertRaisesRegex(ValueError, "pair_key"):
            route_stage2_records(base, params, preset="P13_PA2_ocr_table", pa2_records=[bad_pair_pa2])

        # Non-finite margin or forbidden GT key in vcd_records must fail loudly.
        bad_vcd_nan = deepcopy(vcd)
        v_vis = next(r for r in bad_vcd_nan if r["visual_input"] > 0 and r["status"] == "completed")
        v_vis["yes_no_probs"]["margin"] = float("inf")
        with self.assertRaises(HallusionSchemaError):
            route_stage2_records(base, params, preset="P13_Esel_O_pos", vcd_records=bad_vcd_nan)

        bad_vcd_gt = deepcopy(vcd)
        bad_vcd_gt[0]["gt_answer"] = "1"
        with self.assertRaises(HallusionSchemaError):
            route_stage2_records(base, params, preset="P13_Esel_O_pos", vcd_records=bad_vcd_gt)

        # Non-finite margin or forbidden GT key in perturb_records must fail loudly.
        bad_pert = deepcopy(perturb)
        bad_pert[0]["gray"]["margin"] = float("nan")
        with self.assertRaises(HallusionSchemaError):
            fit_stage2_params_on_dev(base, gt_map, splits, perturb_records=bad_pert)

    def test_nonzero_calibration_math_delta_gate_baseline_only_cli_and_bridge_precedence(self) -> None:
        from copy import deepcopy
        from worker.detect_hallusion import run_hallusion_detection
        from worker.hallusion.fixtures import build_fixture_contract_a, build_fixture_contract_d, build_fixture_dataset_rows
        from worker.hallusion.mitigation_router import (
            main,
            route_stage2_records,
        )
        from worker.hallusion.schemas import atomic_write_json, read_jsonl, write_jsonl
        from worker.hallusion.splits import build_group_splits, save_splits_json

        base = deepcopy(build_fixture_contract_a())
        vcd = deepcopy(build_fixture_contract_d())

        # Pick 2 visual chart samples (never OCR/PA-2) to test exact non-zero math inside & outside delta.
        vis_non_ocr = [
            r for r in base
            if r["visual_input"] > 0 and r["subcategory"] not in {"ocr", "table"} and r["status"] == "completed"
        ]
        s_in = vis_non_ocr[0]
        s_out = vis_non_ocr[1]
        s_in["raw_response"] = "Yes"
        s_in["yes_no_probs"]["margin"] = 1.75  # m_cal = 1.75 - 1.25 = +0.50 (|m_cal| <= delta=1.0 -> VCD invoked)
        s_out["raw_response"] = "Yes"
        s_out["yes_no_probs"]["margin"] = 3.25  # m_cal = 3.25 - 1.25 = +2.00 (|m_cal| > delta=1.0 -> VCD skipped)
        for v in vcd:
            if v["sample_id"] == s_in["sample_id"]:
                v["raw_response"] = "No"
                v["yes_no_probs"]["margin"] = -1.25  # m_vcd - b_vcd = -1.25 - 0.75 = -2.00 -> sc = 0.5*0.5 + 0.5*(-2.0) = -0.75 -> "no"

        s_ocr = next(
            r for r in base if r["visual_input"] > 0 and r["subcategory"] == "ocr" and r["status"] == "completed"
        )
        s_ocr["raw_response"] = "Yes"
        pa2_one = deepcopy(s_ocr)
        pa2_one["mode"] = "pa2_ocr_grounded"
        pa2_one["ocr_lines_count"] = 2
        pa2_one["ocr_tags"] = ["LARGE_TITLE", "BODY"]
        pa2_one["yes_no_probs"] = {
            "p_yes": 0.562177,
            "p_no": 0.437823,
            "p_yes_raw": 0.562177,
            "p_no_raw": 0.437823,
            "logit_yes": 0.25,
            "logit_no": 0.0,
            "margin": 0.25,  # sc = 0.25 - 0.50 = -0.25 -> "no"
        }

        params = {"b0": 0.40, "b_base": 1.25, "b_vcd": 0.75, "delta": 1.0, "b_pa2": 0.50}

        # P08: sc = 1.75 - 0.40 = +1.35
        r_p08 = {r["sample_id"]: r for r in route_stage2_records(base, params, preset="P08_C0_O_pos")}
        self.assertAlmostEqual(r_p08[s_in["sample_id"]]["stage2_routing"]["cal_score"], 1.35, places=6)
        self.assertEqual(r_p08[s_in["sample_id"]]["stage2_routing"]["verified_decision"], "yes")

        # P10: sc = 1.75 - 1.25 = +0.50
        r_p10 = {r["sample_id"]: r for r in route_stage2_records(base, params, preset="P10_C1_O_pos")}
        self.assertAlmostEqual(r_p10[s_in["sample_id"]]["stage2_routing"]["cal_score"], 0.50, places=6)
        self.assertEqual(r_p10[s_in["sample_id"]]["stage2_routing"]["risk_zone"], "YELLOW_MITIGATE")

        # P13: s_in invokes VCD (sc = -0.75 -> "no"), s_out skips VCD (sc = +2.00 -> "yes")
        r_p13 = {r["sample_id"]: r for r in route_stage2_records(base, params, preset="P13_Esel_O_pos", vcd_records=vcd)}
        self.assertTrue(r_p13[s_in["sample_id"]]["stage2_routing"]["vcd_invoked"])
        self.assertAlmostEqual(r_p13[s_in["sample_id"]]["stage2_routing"]["cal_score"], -0.75, places=6)
        self.assertEqual(r_p13[s_in["sample_id"]]["stage2_routing"]["verified_decision"], "no")
        self.assertEqual(r_p13[s_in["sample_id"]]["raw_response"], "No")
        self.assertIsNone(r_p13[s_in["sample_id"]]["yes_no_probs"])

        self.assertFalse(r_p13[s_out["sample_id"]]["stage2_routing"]["vcd_invoked"])
        self.assertAlmostEqual(r_p13[s_out["sample_id"]]["stage2_routing"]["cal_score"], 2.00, places=6)
        self.assertEqual(r_p13[s_out["sample_id"]]["stage2_routing"]["risk_zone"], "GREEN_AUTO_ACCEPT")

        # P13+PA2: sc = 0.25 - 0.50 = -0.25 -> "no", RED_NEEDS_REVIEW
        r_pa2 = {
            r["sample_id"]: r
            for r in route_stage2_records(base, params, preset="P13_PA2_ocr_table", vcd_records=vcd, pa2_records=[pa2_one])
        }
        self.assertTrue(r_pa2[s_ocr["sample_id"]]["stage2_routing"]["pa2_invoked"])
        self.assertAlmostEqual(r_pa2[s_ocr["sample_id"]]["stage2_routing"]["cal_score"], -0.25, places=6)
        self.assertEqual(r_pa2[s_ocr["sample_id"]]["stage2_routing"]["verified_decision"], "no")
        self.assertEqual(r_pa2[s_ocr["sample_id"]]["stage2_routing"]["risk_zone"], "RED_NEEDS_REVIEW")

        # Baseline-only CLI --stage2 --no-oof renders markdown cleanly without Full Honest section.
        splits = build_group_splits(base, dev_ratio=0.30, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p_base = write_jsonl(tmp_dir / "base.jsonl", base)
            p_ds = tmp_dir / "hb.json"
            p_ds.write_text(json.dumps(build_fixture_dataset_rows()), encoding="utf-8")
            p_splits = save_splits_json(splits, tmp_dir / "splits.json")
            out_json = tmp_dir / "s2.json"
            out_md = tmp_dir / "s2.md"
            main([
                "--stage2",
                "--no-oof",
                "--baseline", str(p_base),
                "--dataset", str(p_ds),
                "--splits", str(p_splits),
                "--output-json", str(out_json),
                "--output-md", str(out_md),
            ])
            md_text = out_md.read_text(encoding="utf-8")
            self.assertIn("Frozen Test Split Comparison", md_text)
            self.assertNotIn("Full Honest Comparison", md_text)

        # Web Bridge: routed_stage2_default.jsonl precedence + model_revision mismatch check.
        bridge_helper = TestStage2WebBridge()
        with tempfile.TemporaryDirectory() as tmp:
            bundle, art_dir = bridge_helper._build_stage2_bridge_fixture(Path(tmp), include_stage2=True)
            # Add routed_stage2_default.jsonl alongside routed_stage2_P13_PA2_ocr_table.jsonl
            p13_rows = read_jsonl(art_dir / "routed_stage2_P13_PA2_ocr_table.jsonl")
            write_jsonl(art_dir / "routed_stage2_default.jsonl", p13_rows)
            res = run_hallusion_detection(bundle, backend="single_sample", artifacts_dir=art_dir)
            self.assertEqual(res["run_summary"]["stage2_mitigation"]["active_routed_file"], "routed_stage2_default.jsonl")

            # Mismatched model_revision on stage2_mitigation_report.json must raise ValueError.
            rep_path = art_dir / "stage2_mitigation_report.json"
            bad_rep = json.loads(rep_path.read_text(encoding="utf-8"))
            bad_rep["model"]["revision"] = "deadbeef" * 5
            atomic_write_json(rep_path, bad_rep)
            with self.assertRaisesRegex(ValueError, "model_revision"):
                run_hallusion_detection(bundle, backend="single_sample", artifacts_dir=art_dir)


class TestStage3ACoreMitigation(unittest.TestCase):
    def test_c1_bal_fitter_balances_imbalanced_dev_and_handles_empty(self) -> None:
        from worker.hallusion.mitigation_router import _fit_best_bias, _fit_bias_c1_bal

        self.assertEqual(_fit_bias_c1_bal([]), 0.0)

        # Imbalanced dataset: 12 "no" rows around margin 0.2..1.6, 4 "yes" rows around margin 0.8..1.2.
        # Raw accuracy fitter pushes b >= 1.75 (predicts all No -> TPR=0.0, TNR=1.0, aAcc=0.75, BalAcc=0.50).
        # C1-Bal maximizes BalAcc(b) - 0.005*b^2 -> picks b around 0.75 (TPR=1.0, TNR>0.5, BalAcc>0.75).
        pairs = (
            [(0.10, "no"), (0.20, "no"), (0.30, "no"), (0.40, "no"), (0.50, "no"), (0.60, "no")]
            + [(0.90, "no"), (1.00, "no"), (1.10, "no"), (1.20, "no"), (1.30, "no"), (1.40, "no")]
            + [(0.85, "yes"), (0.95, "yes"), (1.05, "yes"), (1.15, "yes")]
        )
        b_raw = _fit_best_bias(pairs)
        b_bal = _fit_bias_c1_bal(pairs)
        self.assertGreaterEqual(b_raw, 1.50)
        self.assertAlmostEqual(b_bal, 0.75, places=2)

    def test_eb_pa2_shrinkage_formula_with_kappa_60(self) -> None:
        from worker.hallusion.mitigation_router import EB_KAPPA_PA2, _shrink_pa2_bias_eb

        self.assertEqual(EB_KAPPA_PA2, 60.0)
        # At n == kappa == 60, shrunk estimate is exact midpoint of MLE and prior b_base.
        self.assertAlmostEqual(_shrink_pa2_bias_eb(2.50, 1.00, n_pa2=60), 1.75, places=6)
        # At n == 0, shrinks completely to b_base.
        self.assertAlmostEqual(_shrink_pa2_bias_eb(2.50, 1.00, n_pa2=0), 1.00, places=6)
        # At n == 180, weight on MLE is 180 / 240 = 0.75.
        self.assertAlmostEqual(_shrink_pa2_bias_eb(2.50, 0.50, n_pa2=180), 2.00, places=6)

    def test_stage3_vcd_margin_clamp_prevents_pm100_blowup(self) -> None:
        from copy import deepcopy
        from worker.hallusion.fixtures import build_fixture_contract_a, build_fixture_contract_d
        from worker.hallusion.mitigation_router import (
            STAGE3_VCD_MARGIN_CLAMP,
            route_stage3_records,
        )

        self.assertEqual(STAGE3_VCD_MARGIN_CLAMP, 8.0)
        base = deepcopy(build_fixture_contract_a())
        vcd = deepcopy(build_fixture_contract_d())
        target = next(
            r for r in base
            if r["visual_input"] > 0 and r["subcategory"] not in {"ocr", "table"} and r["status"] == "completed"
        )
        target["raw_response"] = "Yes"
        target["yes_no_probs"]["margin"] = 1.00  # m_cal = 1.00 - 0.50 = +0.50 (inside delta=1.5)
        for v in vcd:
            if v["sample_id"] == target["sample_id"]:
                v["raw_response"] = "No"
                v["yes_no_probs"]["margin"] = -100.0  # legacy VCD beta=0.1 LOG_PROB_FLOOR blowup
                v["yes_no_probs"]["logit_yes"] = -100.0
                v["yes_no_probs"]["logit_no"] = 0.0

        params = {"b0": 0.0, "b_base": 0.50, "b_vcd": 0.0, "delta": 1.5, "b_pa2": 0.50}
        routed = {
            r["sample_id"]: r
            for r in route_stage3_records(base, params, preset="S3_C1Bal_O_pos", vcd_records=vcd)
        }
        s3 = routed[target["sample_id"]]["stage2_routing"]
        self.assertTrue(s3["vcd_invoked"])
        # Clamped: 0.5 * (+0.50) + 0.5 * (-8.0 - 0.0) = -3.75 (NOT -49.75!)
        self.assertAlmostEqual(s3["cal_score"], -3.75, places=6)
        self.assertEqual(s3["verified_decision"], "no")

    def test_stage3_format_violation_recovery_visual_only_and_low_mass_red_guard(self) -> None:
        from copy import deepcopy
        from worker.hallusion.fixtures import build_fixture_contract_a
        from worker.hallusion.mitigation_router import route_stage2_records, route_stage3_records

        base = deepcopy(build_fixture_contract_a())
        vis_rows = [
            r for r in base
            if r["visual_input"] > 0 and r["subcategory"] not in {"ocr", "table"} and r["status"] == "completed"
        ]
        v_hi, v_low = vis_rows[0], vis_rows[1]
        v0_row = next(r for r in base if r["visual_input"] == 0 and r["status"] == "completed")

        # (a) Visual format_violation with healthy prob mass -> recovered and GREEN_AUTO_ACCEPT
        v_hi["raw_response"] = "I cannot be sure whether it is yes or no."
        v_hi["yes_no_probs"] = {
            "p_yes": 0.924142, "p_no": 0.075858,
            "p_yes_raw": 0.80, "p_no_raw": 0.06,
            "logit_yes": 2.50, "logit_no": 0.0, "margin": 2.50,
        }
        # (b) Visual format_violation with tiny prob mass (< 0.10) -> recovered decision BUT forced RED_NEEDS_REVIEW
        v_low["raw_response"] = "Maybe something else entirely."
        v_low["yes_no_probs"] = {
            "p_yes": 0.924142, "p_no": 0.075858,
            "p_yes_raw": 0.04, "p_no_raw": 0.01,
            "logit_yes": 2.50, "logit_no": 0.0, "margin": 2.50,
        }
        # (c) v=0 format_violation -> NEVER recovered, strictly GUARD_UNTOUCHED
        v0_row["raw_response"] = "Uncertain text only answer."
        v0_row["yes_no_probs"] = {
            "p_yes": 0.924142, "p_no": 0.075858,
            "p_yes_raw": 0.80, "p_no_raw": 0.06,
            "logit_yes": 2.50, "logit_no": 0.0, "margin": 2.50,
        }

        params = {"b0": 0.0, "b_base": 0.0, "b_vcd": 0.0, "delta": 0.0, "b_pa2": 0.0}
        s3_map = {r["sample_id"]: r for r in route_stage3_records(base, params, preset="S3_C1Bal_O_pos")}
        s2_map = {r["sample_id"]: r for r in route_stage2_records(base, params, preset="P13_Esel_O_pos")}

        # Stage 3 recovers v_hi cleanly
        r_hi = s3_map[v_hi["sample_id"]]
        self.assertEqual(r_hi["raw_response"], "Yes")
        self.assertEqual(r_hi["stage2_routing"]["action_source"], "format_violation_logit_recovery")
        self.assertEqual(r_hi["stage2_routing"]["verified_decision"], "yes")
        self.assertEqual(r_hi["stage2_routing"]["risk_zone"], "GREEN_AUTO_ACCEPT")
        self.assertTrue(r_hi["stage2_routing"]["recovered_format_violation"])

        # Stage 3 recovers v_low decision but forces RED_NEEDS_REVIEW due to low raw prob mass
        r_low = s3_map[v_low["sample_id"]]
        self.assertEqual(r_low["raw_response"], "Yes")
        self.assertEqual(r_low["stage2_routing"]["verified_decision"], "yes")
        self.assertEqual(r_low["stage2_routing"]["risk_zone"], "RED_NEEDS_REVIEW")
        self.assertEqual(r_low["stage2_routing"]["guard_reason"], "format_violation_low_prob_mass")
        self.assertTrue(r_low["stage2_routing"]["recovered_format_violation"])

        # Stage 3 NEVER touches v=0 format_violation
        r_v0 = s3_map[v0_row["sample_id"]]
        self.assertEqual(r_v0["raw_response"], "Uncertain text only answer.")
        self.assertEqual(r_v0["stage2_routing"]["action_source"], "guard_passthrough")
        self.assertIsNone(r_v0["stage2_routing"]["verified_decision"])
        self.assertEqual(r_v0["stage2_routing"]["risk_zone"], "GUARD_UNTOUCHED")

        # Stage 2 legacy preset MUST stay untouched (does NOT recover v_hi or v_low)
        self.assertIsNone(s2_map[v_hi["sample_id"]]["stage2_routing"]["verified_decision"])
        self.assertEqual(s2_map[v_hi["sample_id"]]["stage2_routing"]["guard_reason"], "format_violation")

    def test_stage3_report_invariants_aurc_zero_leakage_and_stage2_parity(self) -> None:
        from copy import deepcopy
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_d,
            build_fixture_ground_truth_map,
        )
        from worker.hallusion.mitigation_router import (
            STAGE3_PRESETS,
            build_stage2_mitigation_report,
            build_stage3_mitigation_report,
            route_stage3_records,
        )
        from worker.hallusion.schemas import _assert_no_forbidden_keys
        from worker.hallusion.splits import build_group_splits

        self.assertEqual(STAGE3_PRESETS, ("S3_C1Bal_O_pos", "S3_FastVCD_PA2"))
        base = deepcopy(build_fixture_contract_a())
        vcd = deepcopy(build_fixture_contract_d())
        gt_map = build_fixture_ground_truth_map()
        splits = build_group_splits(base, dev_ratio=0.30, seed=42)

        rep2_before = build_stage2_mitigation_report(base, gt_map, splits, vcd_records=vcd, include_dev_oof=True)
        rep3 = build_stage3_mitigation_report(base, gt_map, splits, vcd_records=vcd, include_dev_oof=True)
        rep2_after = build_stage2_mitigation_report(base, gt_map, splits, vcd_records=vcd, include_dev_oof=True)

        # Stage 2 legacy report is 100% unchanged
        self.assertEqual(rep2_before, rep2_after)
        self.assertEqual(rep3["stage"], "stage3a_core")
        self.assertEqual(rep3["default_preset"], "S3_C1Bal_O_pos")
        self.assertEqual(rep3["opt_in_preset"], "S3_FastVCD_PA2")
        for preset in STAGE3_PRESETS:
            for split_name in ("dev", "test", "full_honest"):
                sl = rep3["presets"][preset][split_name]
                self.assertEqual(sl["v0_violations"], 0)
                self.assertEqual(sl["chart_ocr_or_pa2_violations"], 0)
                self.assertGreaterEqual(sl["aurc"], 0.0)
                self.assertLessEqual(sl["aurc"], 1.0)
                self.assertGreaterEqual(sl["e_aurc"], 0.0)
                self.assertLessEqual(sl["e_aurc"], sl["aurc"] + 1e-9)
                self.assertIn("yes_rate", sl)

            routed = route_stage3_records(base, rep3["dev_params"], preset=preset, vcd_records=vcd)
            for row in routed:
                _assert_no_forbidden_keys(row, f"stage3_routed[{row['sample_id']}]")

    def test_stage3_cli_end_to_end_outputs_json_md_and_routed_jsonl(self) -> None:
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_d,
            build_fixture_dataset_rows,
        )
        from worker.hallusion.mitigation_router import main
        from worker.hallusion.schemas import _assert_no_forbidden_keys, read_jsonl, write_jsonl
        from worker.hallusion.splits import build_group_splits, save_splits_json

        base = build_fixture_contract_a()
        vcd = build_fixture_contract_d()
        splits = build_group_splits(base, dev_ratio=0.30, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p_base = write_jsonl(tmp_dir / "base.jsonl", base)
            p_vcd = write_jsonl(tmp_dir / "vcd.jsonl", vcd)
            p_ds = tmp_dir / "hb.json"
            p_ds.write_text(json.dumps(build_fixture_dataset_rows()), encoding="utf-8")
            p_splits = save_splits_json(splits, tmp_dir / "splits.json")
            out_json = tmp_dir / "s3.json"
            out_md = tmp_dir / "s3.md"
            out_routed = tmp_dir / "routed_s3.jsonl"
            main([
                "--stage3",
                "--baseline", str(p_base),
                "--vcd", str(p_vcd),
                "--dataset", str(p_ds),
                "--splits", str(p_splits),
                "--output-json", str(out_json),
                "--output-md", str(out_md),
                "--routed-out", str(out_routed),
                "--preset", "S3_FastVCD_PA2",
            ])
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["stage"], "stage3a_core")
            md = out_md.read_text(encoding="utf-8")
            self.assertIn("S3_C1Bal_O_pos", md)
            self.assertIn("S3_FastVCD_PA2", md)
            self.assertIn("AURC", md)
            routed_rows = read_jsonl(out_routed)
            self.assertEqual(len(routed_rows), len(base))
            for r in routed_rows:
                _assert_no_forbidden_keys(r, f"cli_s3[{r['sample_id']}]")

    def test_stage3_fmt_recovery_transitions_mcnemar_zero_gpu_and_fail_closed_mass(self) -> None:
        from copy import deepcopy
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_d,
            build_fixture_ground_truth_map,
        )
        from worker.hallusion.mitigation_router import (
            _evaluate_stage3_slice,
            _mcnemar_exact_two_sided,
            route_stage3_records,
        )
        from worker.hallusion.decision_tree import classify_contract_a
        from worker.hallusion.splits import build_group_splits

        base = deepcopy(build_fixture_contract_a())
        vcd = deepcopy(build_fixture_contract_d())
        gt_map = build_fixture_ground_truth_map()
        splits = build_group_splits(base, dev_ratio=0.30, seed=42)

        # Normalize all completed visual rows so baseline predictions match calibrated margins (0 flips except format_violation).
        for r in base:
            if r["visual_input"] > 0 and r["status"] == "completed":
                r["raw_response"] = "Yes"
                r["yes_no_probs"] = {
                    "p_yes": 0.99, "p_no": 0.01, "p_yes_raw": 0.95, "p_no_raw": 0.01,
                    "logit_yes": 4.0, "logit_no": 0.0, "margin": 4.0,
                }
        vis_rows = [r for r in base if r["visual_input"] > 0 and r["status"] == "completed"]
        # Turn 2 visual rows into format_violation: one recovers correctly (0->1), one recovers wrong (0->0).
        r_good, r_bad = vis_rows[0], vis_rows[1]
        gt_good = str(gt_map[r_good["sample_id"]]).strip().lower()
        gt_bad = str(gt_map[r_bad["sample_id"]]).strip().lower()
        # Pick margin sign matching gt_good and opposite gt_bad; put |margin| <= delta=1.5 to verify VCD is NOT invoked!
        m_good = 0.8 if gt_good in {"1", "yes"} else -0.8
        m_bad = -0.8 if gt_bad in {"1", "yes"} else 0.8
        r_good["raw_response"] = "Unclear text answer"
        r_good["yes_no_probs"] = {
            "p_yes": 0.69, "p_no": 0.31, "p_yes_raw": 0.50, "p_no_raw": 0.25,
            "logit_yes": m_good, "logit_no": 0.0, "margin": m_good,
        }
        # Missing p_yes_raw/p_no_raw on r_bad -> must fail closed to RED_NEEDS_REVIEW
        r_bad["raw_response"] = "Maybe yes maybe no"
        r_bad["yes_no_probs"] = {"p_yes": 0.69, "p_no": 0.31, "margin": m_bad}
        # Also create 1 failed technical_error and 1 missing-margin format_violation -> neither recovered.
        r_fail, r_nomargin = vis_rows[2], vis_rows[3]
        r_fail["status"] = "failed"
        r_fail["error"] = "oom"
        r_fail["raw_response"] = None
        r_fail["yes_no_probs"] = None
        r_nomargin["raw_response"] = "Cannot decide"
        r_nomargin["yes_no_probs"] = None

        params = {"b0": 0.0, "b_base": 0.0, "b_vcd": 0.0, "delta": 1.5, "b_pa2": 0.0}
        routed = route_stage3_records(base, params, preset="S3_FastVCD_PA2", vcd_records=vcd)
        by_id = {r["sample_id"]: r for r in routed}

        # Recovered format_violation must NEVER invoke VCD or PA-2 (0-GPU guarantee) and must clear yes_no_probs.
        self.assertEqual(by_id[r_good["sample_id"]]["stage2_routing"]["action_source"], "format_violation_logit_recovery")
        self.assertFalse(by_id[r_good["sample_id"]]["stage2_routing"]["vcd_invoked"])
        self.assertFalse(by_id[r_good["sample_id"]]["stage2_routing"]["pa2_invoked"])
        self.assertIsNone(by_id[r_good["sample_id"]]["yes_no_probs"])

        # Missing raw prob mass on recovered format_violation fails closed to RED_NEEDS_REVIEW.
        self.assertEqual(by_id[r_bad["sample_id"]]["stage2_routing"]["risk_zone"], "RED_NEEDS_REVIEW")
        self.assertEqual(by_id[r_bad["sample_id"]]["stage2_routing"]["guard_reason"], "format_violation_low_prob_mass")
        self.assertIsNone(by_id[r_bad["sample_id"]]["yes_no_probs"])

        # Technical error and missing-margin format_violation stay unrecovered.
        self.assertIsNone(by_id[r_fail["sample_id"]]["stage2_routing"]["verified_decision"])
        self.assertEqual(by_id[r_fail["sample_id"]]["stage2_routing"]["guard_reason"], "technical_error")
        self.assertIsNone(by_id[r_nomargin["sample_id"]]["stage2_routing"]["verified_decision"])
        self.assertEqual(by_id[r_nomargin["sample_id"]]["stage2_routing"]["guard_reason"], "format_violation")

        # Critical #1: recovered wrong format_violation is (0->0), NOT broken (1->0)!
        base_causes, _ = classify_contract_a(base, gt_map, split_assignment=splits, strict_contract_a=False)
        ev = _evaluate_stage3_slice(routed, base_causes, gt_map, splits, vcd_by_id={}, pa2_by_id={})
        self.assertEqual(ev["fixed"], 1)
        self.assertEqual(ev["broken"], 0)
        self.assertEqual(ev["net"], 1)
        self.assertEqual(ev["mcnemar_p"], _mcnemar_exact_two_sided(1, 0))
        self.assertEqual(ev["recovered_format_correct"], 1)
        self.assertEqual(ev["recovered_format_wrong"], 1)

    def test_stage3_aurc_tie_invariance_and_low_mass_guard_ranking(self) -> None:
        from worker.hallusion.mitigation_router import _compute_aurc_metrics

        rows = [
            {"sample_id": "s1", "visual_input": 1, "stage2_routing": {"risk_zone": "GREEN_VERIFIED", "cal_score": None, "guard_reason": None}},
            {"sample_id": "s2", "visual_input": 1, "stage2_routing": {"risk_zone": "GREEN_AUTO_ACCEPT", "cal_score": 2.0, "guard_reason": None}},
            {"sample_id": "s3", "visual_input": 1, "stage2_routing": {"risk_zone": "GREEN_AUTO_ACCEPT", "cal_score": 2.0, "guard_reason": None}},
            {"sample_id": "s4", "visual_input": 1, "stage2_routing": {"risk_zone": "RED_NEEDS_REVIEW", "cal_score": 9.0, "guard_reason": "format_violation_low_prob_mass"}},
        ]
        causes = {
            "s1": {"is_technical_error": False, "is_format_violation": False, "is_correct": True},
            "s2": {"is_technical_error": False, "is_format_violation": False, "is_correct": True},
            "s3": {"is_technical_error": False, "is_format_violation": False, "is_correct": False},
            "s4": {"is_technical_error": False, "is_format_violation": False, "is_correct": False},
        }
        aurc_fwd, e_fwd = _compute_aurc_metrics(rows, causes)
        aurc_rev, e_rev = _compute_aurc_metrics(list(reversed(rows)), causes)
        # Must be strictly permutation-invariant on tied scores (s2 & s3 both at 2.0).
        self.assertEqual(aurc_fwd, aurc_rev)
        self.assertEqual(e_fwd, e_rev)
        # Expected ordering: s1 (inf, err=0), {s2, s3} (tie 2.0, mean err=0.5 each), s4 (low_mass -> -1.0, err=1).
        # Cumulative errors: [0, 0.5, 1.0, 2.0] -> risks: [0/1, 0.5/2, 1.0/3, 2.0/4] = [0.0, 0.25, 0.333333, 0.5]
        # AURC = (0 + 0.25 + 1/3 + 0.5) / 4 = 0.270833
        self.assertAlmostEqual(aurc_fwd, (0.0 + 0.25 + 1.0 / 3.0 + 0.5) / 4.0, places=5)

    def test_stage3_pa2_eb_ocr_routing_dev_only_no_test_gt_and_numeric_validation(self) -> None:
        from copy import deepcopy
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_ground_truth_map,
        )
        from worker.hallusion.mitigation_router import (
            _clamp_vcd_margin,
            _fit_bias_c1_bal,
            _shrink_pa2_bias_eb,
            build_stage3_mitigation_report,
            render_stage3_mitigation_markdown,
            route_stage3_records,
        )
        from worker.hallusion.splits import build_group_splits

        base = deepcopy(build_fixture_contract_a())
        gt_map = build_fixture_ground_truth_map()
        splits = build_group_splits(base, dev_ratio=0.30, seed=42)

        # Build canonical PA-2 rows for visual ocr/table samples
        pa2_rows = []
        for r in base:
            if r["visual_input"] > 0 and r["subcategory"] in {"ocr", "table"} and r["status"] == "completed":
                p = deepcopy(r)
                p["mode"] = "pa2_ocr_grounded"
                p["ocr_lines_count"] = 2
                p["ocr_tags"] = ["BODY", "BODY"]
                p["yes_no_probs"]["margin"] = 1.25
                p["yes_no_probs"]["logit_yes"] = 1.25
                p["yes_no_probs"]["logit_no"] = 0.0
                pa2_rows.append(p)

        # eval_test=False MUST work even when Test ground-truth labels are completely omitted (proves 0% Test peek).
        dev_only_gt = {sid: gt_map[sid] for sid in gt_map if splits.split_for_sample(sid) == "dev"}
        rep_dev = build_stage3_mitigation_report(
            base, dev_only_gt, splits, pa2_records=pa2_rows, include_dev_oof=False, eval_test=False
        )
        self.assertFalse(rep_dev["eval_test"])
        self.assertNotIn("test", rep_dev["presets"]["S3_FastVCD_PA2"])
        self.assertIn("dev", rep_dev["presets"]["S3_FastVCD_PA2"])
        self.assertTrue(rep_dev["dev_params"]["pa2_dev_available"])
        self.assertGreater(rep_dev["presets"]["S3_FastVCD_PA2"]["dev"]["pa2_invoked_count"], 0)
        # Markdown for --dev-only --no-oof MUST still render an In-Sample Dev table (not header-only).
        md_dev = render_stage3_mitigation_markdown(rep_dev)
        self.assertIn("S3_FastVCD_PA2", md_dev)
        self.assertIn("| `S3_C1Bal_O_pos` |", md_dev)

        # Numeric validation guards
        with self.assertRaises(ValueError):
            _clamp_vcd_margin(1.0, limit=0.0)
        with self.assertRaises(ValueError):
            _clamp_vcd_margin(1.0, limit=float("nan"))
        with self.assertRaises(ValueError):
            _clamp_vcd_margin(True, limit=8.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            _shrink_pa2_bias_eb(1.0, 0.5, n_pa2=10, kappa=-1.0)
        with self.assertRaises(ValueError):
            _fit_bias_c1_bal([(1.0, "yes")], reg_lambda=-0.01)
        with self.assertRaises(ValueError):
            route_stage3_records(base, {"b_base": float("nan"), "b_vcd": 0.0, "delta": 0.0, "b_pa2": 0.0})
        with self.assertRaises(ValueError):
            route_stage3_records(base, {"b_base": True, "b_vcd": 0.0, "delta": 0.0, "b_pa2": 0.0})

    def test_stage3_cli_validation_guards_dev_only_and_export_ids(self) -> None:
        from worker.hallusion.fixtures import (
            build_fixture_contract_a,
            build_fixture_contract_d,
            build_fixture_dataset_rows,
        )
        from worker.hallusion.mitigation_router import main
        from worker.hallusion.schemas import write_jsonl
        from worker.hallusion.splits import build_group_splits, save_splits_json

        base = build_fixture_contract_a()
        vcd = build_fixture_contract_d()
        splits = build_group_splits(base, dev_ratio=0.30, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p_base = write_jsonl(tmp_dir / "base.jsonl", base)
            p_vcd = write_jsonl(tmp_dir / "vcd.jsonl", vcd)
            p_ds = tmp_dir / "hb.json"
            p_ds.write_text(json.dumps(build_fixture_dataset_rows()), encoding="utf-8")
            p_splits = save_splits_json(splits, tmp_dir / "splits.json")

            # --stage2 --dev-only must error (never silently evaluate Frozen Test)
            with self.assertRaises(SystemExit) as ctx_s2_dev:
                main([
                    "--stage2", "--dev-only",
                    "--baseline", str(p_base), "--dataset", str(p_ds),
                    "--splits", str(p_splits), "--output-json", str(tmp_dir / "bad1.json"),
                ])
            self.assertNotEqual(ctx_s2_dev.exception.code, 0)

            # --stage2 --stage3 must error
            with self.assertRaises(SystemExit) as ctx_both:
                main([
                    "--stage2", "--stage3",
                    "--baseline", str(p_base), "--dataset", str(p_ds),
                    "--splits", str(p_splits), "--output-json", str(tmp_dir / "bad2.json"),
                ])
            self.assertNotEqual(ctx_both.exception.code, 0)

            # --stage3 --export-selective-vcd-ids MUST write the JSON file (not silently ignore it)
            out_ids = tmp_dir / "s3_cand_ids.json"
            main([
                "--stage3", "--dev-only", "--no-oof",
                "--baseline", str(p_base), "--vcd", str(p_vcd),
                "--dataset", str(p_ds), "--splits", str(p_splits),
                "--output-json", str(tmp_dir / "s3_dev.json"),
                "--output-md", str(tmp_dir / "s3_dev.md"),
                "--export-selective-vcd-ids", str(out_ids),
            ])
            self.assertTrue(out_ids.is_file())
            cand_ids = json.loads(out_ids.read_text(encoding="utf-8"))
            self.assertIsInstance(cand_ids, list)
            self.assertIn("| `S3_C1Bal_O_pos` |", (tmp_dir / "s3_dev.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
