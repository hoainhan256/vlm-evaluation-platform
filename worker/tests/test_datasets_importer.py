import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from worker.__main__ import inspect_bundle
from worker.datasets import DatasetValidationError, get_dataset_adapter
from worker.datasets.importer import build_queued_bundle, import_historical_run


class DatasetImporterTests(unittest.TestCase):
    def test_imports_both_single_filled_mmhal_file_and_separate_responses_with_template(self) -> None:
        template = [
            {
                "image_id": "101",
                "image_src": "https://farm8.staticflickr.com/1/101_a.jpg",
                "image_content": ["cat"],
                "question_type": "attribute",
                "question_topic": "animal",
                "question": "What animal is on the sofa?",
                "gt_answer": "A cat.",
                "model_answer": "An orange cat.",
            },
            {
                "image_id": "102",
                "image_src": "https://farm8.staticflickr.com/1/102_b.jpg",
                "image_content": ["dog"],
                "question_type": "counting",
                "question_topic": "animal",
                "question": "How many dogs are there?",
                "gt_answer": "One dog.",
                "model_answer": "Two dogs.",
            },
        ]
        separate_responses = [
            {
                "id": 1,
                "image": "sample_1",
                "question": "What animal is on the sofa?",
                "model_answer": "An orange cat.",
                "inference_status": "SUCCESS",
            },
            {
                "id": 2,
                "image": "sample_2",
                "question": "How many dogs are there?",
                "model_answer": "partial text",
                "inference_status": "FAILED",
                "error": "CUDA OOM",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpath = root / "filled_template.json"
            rpath = root / "responses.json"
            tpath.write_text(json.dumps(template), encoding="utf-8")
            rpath.write_text(json.dumps(separate_responses), encoding="utf-8")

            # Mode 1: Single filled response_template.json
            single = import_historical_run(
                dataset_id="mmhal",
                responses_path=tpath,
                run_id="smolvlm2-mmhal-single",
                model_id="HuggingFaceTB/SmolVLM2-2.2B-Instruct",
                model_label="SmolVLM2 2.2B Instruct",
                model_revision="be92141c8d0ceb98596a923c308ac2bbb4a7c466",
            )
            self.assertEqual(single["source"], "imported")
            self.assertEqual(single["status"], "completed")
            self.assertEqual(single["progress"], {"requested": 2, "outputs": 2})
            self.assertIsNone(single["benchmark"])
            self.assertIsNone(single["samples"][0]["evaluation"])
            self.assertEqual(single["samples"][0]["response"], "An orange cat.")
            self.assertEqual(single["samples"][0]["reference"], "A cat.")

            # Mode 2: Separate responses + template join, sanitizing failed sample
            joined = import_historical_run(
                dataset_id="mmhal",
                responses_path=rpath,
                template_path=tpath,
                run_id="qwen3-mmhal-joined",
                model_id="Qwen/Qwen3-VL-4B-Instruct",
                model_label="Qwen3 VL 4B Instruct",
            )
            self.assertEqual(joined["status"], "failed")
            self.assertEqual(joined["progress"], {"requested": 2, "outputs": 1})
            self.assertEqual(joined["samples"][0]["image_ref"], "datasets/mmhal/images/101_a.jpg")
            self.assertNotIn("error", joined["samples"][0])
            self.assertIsNone(joined["samples"][1]["response"])
            self.assertEqual(joined["samples"][1]["error"], "CUDA OOM")

    def test_imports_pope_and_hallusionbench_historical_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pope_resp = root / "coco_pope_adversarial.json"
            pope_resp.write_text(
                '{"question_id": 1, "image": "COCO_1.jpg", "text": "Is there a dog?", "label": "yes", "prediction": "Yes, a brown dog."}\n',
                encoding="utf-8",
            )
            pope_bundle = import_historical_run(
                dataset_id="pope",
                responses_path=pope_resp,
                run_id="hist-pope-adv",
                model_id="demo/model",
                model_label="Demo Model",
            )
            self.assertEqual(pope_bundle["samples"][0]["sample_id"], "pope-adversarial-1")
            self.assertEqual(pope_bundle["samples"][0]["reference"], "yes")
            self.assertEqual(pope_bundle["samples"][0]["response"], "Yes, a brown dog.")

            hb_resp = root / "hb_outputs.json"
            hb_resp.write_text(
                json.dumps(
                    [
                        {
                            "category": "VS",
                            "subcategory": "chart",
                            "visual_input": 0,
                            "set_id": "1",
                            "figure_id": "0",
                            "question_id": "0",
                            "question": "What is 2 + 2?",
                            "gt_answer": "1",
                            "response": "4",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            hb_bundle = import_historical_run(
                dataset_id="hallusionbench",
                responses_path=hb_resp,
                run_id="hist-hb",
                model_id="demo/model",
                model_label="Demo Model",
            )
            self.assertIsNone(hb_bundle["samples"][0]["image_ref"])
            self.assertEqual(hb_bundle["samples"][0]["metadata"]["modality"], "text_only")
            self.assertEqual(hb_bundle["samples"][0]["response"], "4")

    def test_build_queued_bundle_respects_include_reference_and_rejects_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "coco_pope_random.json"
            p.write_text('{"question_id": 1, "image": "a.jpg", "text": "Is there a car?", "label": "yes"}\n', encoding="utf-8")
            loaded = get_dataset_adapter("pope").load_dataset(p)
            bundle = build_queued_bundle(
                run_id="job-001",
                model_id="demo/model",
                model_label="Demo",
                dataset_info=loaded.info,
                samples=loaded.samples,
                include_reference=False,
            )
            self.assertEqual(bundle["status"], "queued")
            self.assertEqual(bundle["source"], "worker")
            self.assertIsNone(bundle["samples"][0]["reference"])

            with self.assertRaises(DatasetValidationError):
                build_queued_bundle(
                    run_id="job-empty",
                    model_id="demo/model",
                    model_label="Demo",
                    dataset_info=loaded.info,
                    samples=[],
                )

    def test_cli_list_inspect_and_import_run_with_overwrite_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "mmhal.json"
            out_path = root / "imported.bundle.json"
            src.write_text(
                json.dumps(
                    [
                        {
                            "image_src": "https://farm8.staticflickr.com/1/101_a.jpg",
                            "question": "What animal is on the sofa?",
                            "gt_answer": "A cat.",
                            "model_answer": "An orange cat.",
                        }
                    ]
                ),
                encoding="utf-8",
            )

            listed = subprocess.run(
                [sys.executable, "-m", "worker.datasets", "list"],
                check=True,
                capture_output=True,
                text=True,
            )
            listed_json = json.loads(listed.stdout)
            self.assertEqual([d["id"] for d in listed_json], ["hallusionbench", "mmhal", "pope"])

            inspected = subprocess.run(
                [sys.executable, "-m", "worker.datasets", "inspect", "--dataset", "mmhal", "--source", str(src)],
                check=True,
                capture_output=True,
                text=True,
            )
            inspected_json = json.loads(inspected.stdout)
            self.assertEqual(inspected_json["count"], 1)
            self.assertTrue(inspected_json["anti_leakage_verified"])

            cmd = [
                sys.executable,
                "-m",
                "worker.datasets",
                "import-run",
                "--dataset",
                "mmhal",
                "--responses",
                str(src),
                "--run-id",
                "cli-run-001",
                "--model-id",
                "demo/model",
                "--model-label",
                "Demo Model",
                "--output",
                str(out_path),
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True)
            self.assertEqual(inspect_bundle(out_path)["outputs"], 1)

            # Second run without --overwrite must fail cleanly to protect existing files
            dup = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(dup.returncode, 0)

            # With --overwrite it succeeds
            subprocess.run([*cmd, "--overwrite"], check=True, capture_output=True, text=True)

    def test_import_rejects_mismatched_sample_ids_instead_of_silent_positional_pairing(self) -> None:
        template = [
            {"sample_id": "mmhal-001", "image_filename": "a.jpg", "question": "Q1?", "gt_answer": "A1"},
            {"sample_id": "mmhal-002", "image_filename": "b.jpg", "question": "Q2?", "gt_answer": "A2"},
        ]
        mismatched_responses = [
            {"sample_id": "mmhal-001", "model_answer": "Ans 1"},
            {"sample_id": "mmhal-999", "model_answer": "Wrong sample"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpath = root / "template.json"
            rpath = root / "responses.json"
            tpath.write_text(json.dumps(template), encoding="utf-8")
            rpath.write_text(json.dumps(mismatched_responses), encoding="utf-8")

            with self.assertRaisesRegex(DatasetValidationError, "mmhal-002"):
                import_historical_run(
                    dataset_id="mmhal",
                    responses_path=rpath,
                    template_path=tpath,
                    run_id="bad-join",
                    model_id="demo/model",
                    model_label="Demo",
                )

    def test_import_hallusionbench_supports_sliced_and_reordered_two_file_join(self) -> None:
        template = [
            {
                "category": "VD",
                "subcategory": "illusion",
                "visual_input": 1,
                "set_id": "0",
                "figure_id": "0",
                "question_id": "0",
                "question": "Equal lines?",
                "gt_answer": "1",
                "filename": "VD/illusion/0_0.png",
            },
            {
                "category": "VS",
                "subcategory": "chart",
                "visual_input": 0,
                "set_id": "1",
                "figure_id": "0",
                "question_id": "0",
                "question": "What is 2 + 2?",
                "gt_answer": "1",
                "filename": None,
            },
        ]
        reordered_responses = [
            {
                "category": "VS",
                "subcategory": "chart",
                "visual_input": "0",
                "set_id": "1",
                "figure_id": "0",
                "question_id": "0",
                "response": "Four",
            },
            {
                "category": "VD",
                "subcategory": "illusion",
                "visual_input": "1",
                "set_id": "0",
                "figure_id": "0",
                "question_id": "0",
                "response": "Yes, equal",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpath = root / "hb_template.json"
            rpath = root / "hb_resp.json"
            tpath.write_text(json.dumps(template), encoding="utf-8")
            rpath.write_text(json.dumps(reordered_responses), encoding="utf-8")

            # Reordered two-file join must pair by composite HallusionBench ID, not row index
            joined = import_historical_run(
                dataset_id="hallusionbench",
                responses_path=rpath,
                template_path=tpath,
                run_id="hb-reordered",
                model_id="demo/model",
                model_label="Demo",
            )
            self.assertEqual(joined["samples"][0]["response"], "Yes, equal")
            self.assertEqual(joined["samples"][1]["response"], "Four")

            # Sliced single-file import (limit=1) must also succeed
            sliced_src = root / "hb_single.json"
            sliced_src.write_text(
                json.dumps([{**template[0], "response": "Yes"}, {**template[1], "response": "Four"}]),
                encoding="utf-8",
            )
            sliced = import_historical_run(
                dataset_id="hallusionbench",
                responses_path=sliced_src,
                run_id="hb-sliced",
                model_id="demo/model",
                model_label="Demo",
                limit=1,
            )
            self.assertEqual(len(sliced["samples"]), 1)
            self.assertEqual(sliced["samples"][0]["response"], "Yes")

    def test_import_pope_directory_prunes_strategies_rejects_duplicates_and_matches_zero_padded_qid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tdir = root / "pope_template"
            rdir = root / "pope_resp"
            tdir.mkdir()
            rdir.mkdir()

            (tdir / "coco_pope_adversarial.json").write_text(
                '{"question_id": 7, "image": "COCO_7.jpg", "text": "Is there a bus?", "label": "yes"}\n',
                encoding="utf-8",
            )
            (tdir / "coco_pope_random.json").write_text("CORRUPT UNSELECTED SPLIT", encoding="utf-8")

            # Zero-padded string question_id "007" in response + broken unselected split file
            (rdir / "coco_pope_adversarial.json").write_text(
                '{"question_id": "007", "prediction": "Yes, a red bus."}\n',
                encoding="utf-8",
            )
            (rdir / "coco_pope_random.json").write_text("CORRUPT UNSELECTED RESP SPLIT", encoding="utf-8")

            bundle = import_historical_run(
                dataset_id="pope",
                responses_path=rdir,
                template_path=tdir,
                run_id="pope-adv-only",
                model_id="demo/model",
                model_label="Demo",
                strategies=["adversarial"],
            )
            self.assertEqual(bundle["samples"][0]["sample_id"], "pope-adversarial-7")
            self.assertEqual(bundle["samples"][0]["response"], "Yes, a red bus.")

            # Duplicate sample_id in POPE response directory must raise DatasetValidationError
            (rdir / "coco_pope_adversarial.json").write_text(
                '{"question_id": 7, "prediction": "First"}\n{"question_id": "07", "prediction": "Dup"}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(DatasetValidationError, "Duplicate"):
                import_historical_run(
                    dataset_id="pope",
                    responses_path=rdir,
                    template_path=tdir,
                    run_id="pope-dup",
                    model_id="demo/model",
                    model_label="Demo",
                    strategies=["adversarial"],
                )


if __name__ == "__main__":
    unittest.main()
