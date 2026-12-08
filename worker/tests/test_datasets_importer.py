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
                "id": 0,
                "image": "sample_1",
                "question": "What animal is on the sofa?",
                "model_answer": "An orange cat.",
                "inference_status": "SUCCESS",
            },
            {
                "id": 1,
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

            dup = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(dup.returncode, 0)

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

    def test_import_idless_mmhal_supports_slicing_reordering_and_rejects_partial_two_file_or_whitespace(self) -> None:
        template = [
            {
                "image_filename": "001.jpg",
                "question": "First question?",
                "gt_answer": "First GT",
                "model_answer": "First ans",
            },
            {
                "image_filename": "002.jpg",
                "question": "Second question?",
                "gt_answer": "Second GT",
                "model_answer": "Second ans",
            },
            {
                "image_filename": "003.jpg",
                "question": "Third question?",
                "gt_answer": "Third GT",
                "model_answer": "Third ans",
            },
        ]
        idless_responses_no_q = [
            {"model_answer": "First ans"},
            {"model_answer": "Second ans"},
            {"model_answer": "Third ans"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpath = root / "mmhal_idless.json"
            rpath = root / "mmhal_resp_full.json"
            tpath.write_text(json.dumps(template), encoding="utf-8")
            rpath.write_text(json.dumps(idless_responses_no_q), encoding="utf-8")

            limited = import_historical_run(
                dataset_id="mmhal",
                responses_path=tpath,
                run_id="mmhal-limit-1",
                model_id="demo/model",
                model_label="Demo",
                limit=1,
            )
            self.assertEqual([s["sample_id"] for s in limited["samples"]], ["mmhal-000"])
            self.assertEqual(limited["samples"][0]["response"], "First ans")

            offset_one = import_historical_run(
                dataset_id="mmhal",
                responses_path=tpath,
                run_id="mmhal-offset-1",
                model_id="demo/model",
                model_label="Demo",
                offset=1,
                limit=1,
            )
            self.assertEqual([s["sample_id"] for s in offset_one["samples"]], ["mmhal-001"])
            self.assertEqual(offset_one["samples"][0]["response"], "Second ans")

            reordered = import_historical_run(
                dataset_id="mmhal",
                responses_path=rpath,
                template_path=tpath,
                run_id="mmhal-reordered",
                model_id="demo/model",
                model_label="Demo",
                sample_ids=["mmhal-002", "mmhal-000"],
            )
            self.assertEqual([s["sample_id"] for s in reordered["samples"]], ["mmhal-002", "mmhal-000"])
            self.assertEqual(reordered["samples"][0]["response"], "Third ans")
            self.assertEqual(reordered["samples"][1]["response"], "First ans")

            partial_rpath = root / "mmhal_resp_partial.json"
            partial_rpath.write_text(json.dumps([{"model_answer": "Only one"}]), encoding="utf-8")
            with self.assertRaisesRegex(DatasetValidationError, "Missing response record"):
                import_historical_run(
                    dataset_id="mmhal",
                    responses_path=partial_rpath,
                    template_path=tpath,
                    run_id="mmhal-partial-fail",
                    model_id="demo/model",
                    model_label="Demo",
                    limit=1,
                )

            whitespace_tpl = root / "mmhal_ws.json"
            whitespace_tpl.write_text(
                json.dumps([{"image_filename": "001.jpg", "question": "Q?", "gt_answer": "A", "model_answer": "   \t "}]),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(DatasetValidationError, "unfilled"):
                import_historical_run(
                    dataset_id="mmhal",
                    responses_path=whitespace_tpl,
                    run_id="mmhal-ws",
                    model_id="demo/model",
                    model_label="Demo",
                )

    def test_cli_inspect_and_import_run_subset_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "mmhal.json"
            out_path = root / "subset.bundle.json"
            src.write_text(
                json.dumps(
                    [
                        {"image_filename": "001.jpg", "question": "Q1?", "gt_answer": "A1", "model_answer": "R1"},
                        {"image_filename": "002.jpg", "question": "Q2?", "gt_answer": "A2", "model_answer": "R2"},
                        {"image_filename": "003.jpg", "question": "Q3?", "gt_answer": "A3", "model_answer": "R3"},
                    ]
                ),
                encoding="utf-8",
            )

            inspected = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "worker.datasets",
                    "inspect",
                    "--dataset",
                    "mmhal",
                    "--source",
                    str(src),
                    "--sample-id",
                    "mmhal-002",
                    "--sample-id",
                    "mmhal-000",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            inspected_json = json.loads(inspected.stdout)
            self.assertEqual([p["sample_id"] for p in inspected_json["preview"]], ["mmhal-002", "mmhal-000"])

            imported = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "worker.datasets",
                    "import-run",
                    "--dataset",
                    "mmhal",
                    "--responses",
                    str(src),
                    "--run-id",
                    "cli-subset",
                    "--model-id",
                    "demo/model",
                    "--model-label",
                    "Demo",
                    "--sample-id",
                    "mmhal-002",
                    "--sample-id",
                    "mmhal-001",
                    "--limit",
                    "1",
                    "--output",
                    str(out_path),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            summary = json.loads(imported.stdout)
            self.assertEqual(summary["progress"], {"requested": 1, "outputs": 1})
            bundle = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual([s["sample_id"] for s in bundle["samples"]], ["mmhal-002"])
            self.assertEqual(bundle["samples"][0]["response"], "R3")

    def test_import_smollvlm_historical_ids_and_raw_responses(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            template = folder / "response_template.json"
            responses = folder / "predictions.jsonl"
            template.write_text(
                json.dumps(
                    [
                        {"image_filename": "a.jpg", "question": "Q0?", "gt_answer": "A0"},
                        {"image_filename": "b.jpg", "question": "Q1?", "gt_answer": "A1"},
                    ]
                ),
                encoding="utf-8",
            )
            rows = [
                {"sample_id": "mmhal-001", "question": "Q1?", "raw_prediction": " raw 1 "},
                {"sample_id": "mmhal-000", "question": "Q0?", "raw_prediction": " raw 0 "},
            ]

            def write_rows() -> None:
                responses.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

            def import_run() -> dict:
                return import_historical_run(
                    dataset_id="mmhal",
                    responses_path=responses,
                    template_path=template,
                    run_id="historical",
                    model_id="demo/model",
                    model_label="Demo",
                )

            write_rows()
            bundle = import_run()
            self.assertEqual(
                [(row["sample_id"], row["response"]) for row in bundle["samples"]],
                [("mmhal-000", " raw 0 "), ("mmhal-001", " raw 1 ")],
            )
            rows[0]["question"] = "Wrong question"
            write_rows()
            with self.assertRaisesRegex(DatasetValidationError, "question does not match"):
                import_run()


    def test_import_smollvlm_historical_ids_and_raw_responses(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            template = folder / "response_template.json"
            responses = folder / "predictions.jsonl"
            template.write_text(json.dumps([
                {"image_filename": "a.jpg", "question": "Q0?", "gt_answer": "A0"},
                {"image_filename": "b.jpg", "question": "Q1?", "gt_answer": "A1"},
            ]), encoding="utf-8")
            rows = [
                {"sample_id": "mmhal-001", "question": "Q1?", "raw_prediction": " raw 1 "},
                {"sample_id": "mmhal-000", "question": "Q0?", "raw_prediction": " raw 0 "},
            ]
            def write_rows():
                responses.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            def import_run():
                return import_historical_run(
                    dataset_id="mmhal", responses_path=responses, template_path=template,
                    run_id="historical", model_id="demo/model", model_label="Demo",
                )
            write_rows()
            bundle = import_run()
            self.assertEqual(
                [(row["sample_id"], row["response"]) for row in bundle["samples"]],
                [("mmhal-000", " raw 0 "), ("mmhal-001", " raw 1 ")],
            )
            rows[0]["question"] = "Wrong question"
            write_rows()
            with self.assertRaisesRegex(DatasetValidationError, "question does not match"):
                import_run()


if __name__ == "__main__":
    unittest.main()
