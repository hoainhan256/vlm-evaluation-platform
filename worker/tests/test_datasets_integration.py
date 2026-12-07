import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from worker.datasets import (
    build_queued_bundle,
    get_dataset_adapter,
    import_historical_run,
    validate_run_bundle,
)
from worker.evaluators import (
    evaluate_historical_bundle,
    join_worker_outputs,
    score_hallusionbench_records,
    score_pope_records,
)
from worker.model_adapters import GenerationRequest


class DatasetCrossModuleIntegrationTests(unittest.TestCase):
    def test_b05_to_b04_real_generation_request_across_all_datasets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"

            mmhal_img = artifacts / "datasets" / "mmhal" / "images" / "m0.jpg"
            mmhal_img.parent.mkdir(parents=True)
            mmhal_img.write_bytes(b"\xff\xd8\xff\xd9")
            mmhal_src = root / "mmhal.json"
            mmhal_src.write_text(
                json.dumps(
                    [
                        {
                            "image_filename": "m0.jpg",
                            "question": "What color is the mug?",
                            "gt_answer": "Blue.",
                        }
                    ]
                ),
                encoding="utf-8",
            )

            pope_img = artifacts / "datasets" / "pope" / "images" / "p1.jpg"
            pope_img.parent.mkdir(parents=True)
            pope_img.write_bytes(b"\xff\xd8\xff\xd9")
            pope_src = root / "coco_pope_random.json"
            pope_src.write_text(
                json.dumps(
                    {
                        "question_id": 1,
                        "image": "p1.jpg",
                        "text": "Is there a cup?",
                        "label": "yes",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            hb_img = artifacts / "datasets" / "hallusionbench" / "images" / "VD" / "1_0.png"
            hb_img.parent.mkdir(parents=True)
            hb_img.write_bytes(b"\x89PNG\r\n\x1a\n")
            hb_src = root / "hb.json"
            hb_src.write_text(
                json.dumps(
                    [
                        {
                            "category": "VD",
                            "subcategory": "illusion",
                            "visual_input": 1,
                            "set_id": "1",
                            "figure_id": "0",
                            "question_id": "0",
                            "question": "Are the circles equal?",
                            "gt_answer": "1",
                            "gt_answer_details": "Equal radius.",
                            "filename": "VD/1_0.png",
                        },
                        {
                            "category": "VS",
                            "subcategory": "chart",
                            "visual_input": 0,
                            "set_id": "1",
                            "figure_id": "0",
                            "question_id": "0",
                            "question": "Is 5 greater than 3?",
                            "gt_answer": "1",
                            "gt_answer_details": "Text control.",
                            "filename": None,
                        },
                    ]
                ),
                encoding="utf-8",
            )

            mmhal_samples = get_dataset_adapter("mmhal").load(
                mmhal_src, artifact_root=artifacts, require_images=True
            )
            pope_samples = get_dataset_adapter("pope").load(
                pope_src, artifact_root=artifacts, require_images=True
            )
            hb_samples = get_dataset_adapter("hallusionbench").load(
                hb_src, artifact_root=artifacts, require_images=True
            )

            all_requests = [
                sample.to_model_input().to_generation_request(max_new_tokens=64)
                for sample in [*mmhal_samples, *pope_samples, *hb_samples]
            ]
            self.assertEqual(len(all_requests), 4)
            for req in all_requests:
                self.assertIsInstance(req, GenerationRequest)
                req_dict = asdict(req)
                self.assertNotIn("reference", req_dict)
                self.assertNotIn("reference_details", req_dict)
                self.assertNotIn("metadata", req_dict)
                self.assertEqual(req.max_new_tokens, 64)

            self.assertEqual(all_requests[0].image_path, mmhal_img)
            self.assertEqual(all_requests[1].image_path, pope_img)
            self.assertEqual(all_requests[2].image_path, hb_img)
            self.assertIsNone(all_requests[3].image_path)

    def test_b05_to_b06_pope_direct_join_and_bundle_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pope_dir = root / "pope"
            pope_dir.mkdir()
            (pope_dir / "coco_pope_random.json").write_text(
                "\n".join(
                    [
                        json.dumps({"question_id": 1, "image": "1.jpg", "text": "Is there a cat?", "label": "yes"}),
                        json.dumps({"question_id": 2, "image": "2.jpg", "text": "Is there a bus?", "label": "no"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (pope_dir / "coco_pope_adversarial.json").write_text(
                json.dumps({"question_id": 3, "image": "3.jpg", "text": "Is there a dog?", "label": "yes"}) + "\n",
                encoding="utf-8",
            )

            adapter = get_dataset_adapter("pope")
            eval_map = adapter.load_evaluation_map(pope_dir)
            worker_outputs = [
                {"sample_id": "pope-random-1", "status": "completed", "response": "yes"},
                {"sample_id": "pope-random-2", "status": "completed", "response": "yes"},
                {"sample_id": "pope-adversarial-3", "status": "completed", "response": "no"},
            ]
            records = join_worker_outputs(worker_outputs, eval_map)
            scored_samples, direct_summary = score_pope_records(records)
            self.assertEqual(len(scored_samples), 3)
            self.assertEqual(direct_summary["overall"]["tp"], 1)
            self.assertEqual(direct_summary["overall"]["fp"], 1)
            self.assertEqual(direct_summary["overall"]["fn"], 1)
            self.assertEqual(direct_summary["overall"]["tn"], 0)
            self.assertAlmostEqual(direct_summary["overall"]["accuracy"], 1 / 3)
            self.assertAlmostEqual(direct_summary["overall"]["f1"], 0.5)
            self.assertAlmostEqual(direct_summary["by_strategy"]["random"]["accuracy"], 0.5)
            self.assertAlmostEqual(direct_summary["by_strategy"]["adversarial"]["accuracy"], 0.0)

            resp_dir = root / "pope_resp"
            resp_dir.mkdir()
            (resp_dir / "coco_pope_random.json").write_text(
                "\n".join(
                    [
                        json.dumps({"question_id": 1, "prediction": "yes"}),
                        json.dumps({"question_id": 2, "prediction": "yes"}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (resp_dir / "coco_pope_adversarial.json").write_text(
                json.dumps({"question_id": 3, "prediction": "no"}) + "\n",
                encoding="utf-8",
            )
            imported = import_historical_run(
                dataset_id="pope",
                responses_path=resp_dir,
                template_path=pope_dir,
                run_id="pope-hist-001",
                model_id="demo/model",
                model_label="Demo",
            )
            evaluated, bundle_summary = evaluate_historical_bundle(imported)
            validate_run_bundle(evaluated)
            self.assertEqual(evaluated["benchmark"]["evaluated_samples"], 3)
            self.assertEqual(bundle_summary["overall"], direct_summary["overall"])

    def test_b05_to_b06_hallusionbench_direct_join_and_bundle_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "hb.json"
            rows = [
                {
                    "category": "VD",
                    "subcategory": "illusion",
                    "visual_input": 1,
                    "set_id": "1",
                    "figure_id": "0",
                    "question_id": "0",
                    "question": "Is line A longer than B?",
                    "gt_answer": "1",
                    "gt_answer_details": "Original figure shows A longer.",
                    "filename": "VD/illusion/1_0.png",
                    "difficulty": "Easy",
                },
                {
                    "category": "VD",
                    "subcategory": "illusion",
                    "visual_input": 2,
                    "set_id": "1",
                    "figure_id": "1",
                    "question_id": "0",
                    "question": "Is line A longer than B?",
                    "gt_answer": "0",
                    "gt_answer_details": "Edited figure makes lines equal.",
                    "filename": "VD/illusion/1_1.png",
                    "difficulty": "Easy",
                },
                {
                    "category": "VS",
                    "subcategory": "chart",
                    "visual_input": 0,
                    "set_id": "2",
                    "figure_id": "0",
                    "question_id": "0",
                    "question": "Is 10 greater than 2?",
                    "gt_answer": "1",
                    "gt_answer_details": "Text control question.",
                    "filename": None,
                    "difficulty": "Hard",
                },
            ]
            src.write_text(json.dumps(rows), encoding="utf-8")

            adapter = get_dataset_adapter("hallusionbench")
            loaded = adapter.load_dataset(src)
            for sample in loaded.samples:
                self.assertNotIn("gt_answer_details", sample.metadata)
            self.assertEqual(loaded.samples[0].to_evaluation_input().reference_details, "Original figure shows A longer.")

            eval_map = adapter.load_evaluation_map(src)
            worker_outputs = [
                {"sample_id": "hb-VD-illusion-1-0-0-v1", "status": "completed", "response": "Yes, A is longer."},
                {"sample_id": "hb-VD-illusion-1-1-0-v2", "status": "completed", "response": "No, they are equal."},
                {"sample_id": "hb-VS-chart-2-0-0-v0", "status": "completed", "response": "No."},
            ]
            records = join_worker_outputs(worker_outputs, eval_map)
            scored_samples, direct_summary = score_hallusionbench_records(records)
            self.assertEqual(len(scored_samples), 3)
            self.assertAlmostEqual(direct_summary["metrics"]["aAcc"], 0.666667)
            self.assertEqual(direct_summary["metrics"]["fAcc"], 1.0)
            self.assertEqual(direct_summary["metrics"]["qAcc"], 1.0)
            self.assertEqual(direct_summary["summary_counts"]["scored_figures"], 2)
            self.assertEqual(direct_summary["summary_counts"]["scored_complete_pairs"], 1)
            self.assertEqual(direct_summary["summary_counts"]["incomplete_pairs_skipped"], 1)
            self.assertEqual(direct_summary["by_difficulty"]["easy"]["aAcc"], 1.0)
            self.assertEqual(direct_summary["by_difficulty"]["hard"]["aAcc"], 0.0)

            resp_path = root / "hb_resp.json"
            resp_path.write_text(
                json.dumps(
                    [
                        {**rows[0], "raw_prediction": "Yes, A is longer."},
                        {**rows[1], "raw_prediction": "No, they are equal."},
                        {**rows[2], "raw_prediction": "No."},
                    ]
                ),
                encoding="utf-8",
            )
            imported = import_historical_run(
                dataset_id="hallusionbench",
                responses_path=resp_path,
                template_path=src,
                run_id="hb-hist-001",
                model_id="demo/model",
                model_label="Demo",
            )
            evaluated, bundle_summary = evaluate_historical_bundle(imported)
            validate_run_bundle(evaluated)
            self.assertEqual(bundle_summary["metrics"], direct_summary["metrics"])
            self.assertEqual(evaluated["benchmark"]["evaluated_samples"], 3)

    def test_b05_to_b06_mmhal_zero_based_ids_and_raw_prediction_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpl_path = root / "response_template.json"
            tpl_path.write_text(
                json.dumps(
                    [
                        {
                            "image_filename": "000.jpg",
                            "question": "Who sits on the bench?",
                            "gt_answer": "No one.",
                            "question_type": "adversarial",
                        },
                        {
                            "image_filename": "001.jpg",
                            "question": "What color is the lid?",
                            "gt_answer": "Silver.",
                            "question_type": "attribute",
                        },
                    ]
                ),
                encoding="utf-8",
            )
            resp_path = root / "smolvlm2_mmhal.jsonl"
            resp_path.write_text(
                "\n".join(
                    [
                        json.dumps({"sample_id": "mmhal-001", "question": "What color is the lid?", "raw_prediction": "Silver."}),
                        json.dumps({"sample_id": "mmhal-000", "question": "Who sits on the bench?", "raw_prediction": "A boy."}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            imported = import_historical_run(
                dataset_id="mmhal",
                responses_path=resp_path,
                template_path=tpl_path,
                run_id="mmhal-hist-001",
                model_id="HuggingFaceTB/SmolVLM2-2.2B-Instruct",
                model_label="SmolVLM2",
            )
            self.assertEqual([s["sample_id"] for s in imported["samples"]], ["mmhal-000", "mmhal-001"])
            self.assertEqual([s["response"] for s in imported["samples"]], ["A boy.", "Silver."])

            eval_map = get_dataset_adapter("mmhal").load_evaluation_map(tpl_path)
            joined = join_worker_outputs(imported["samples"], eval_map)
            self.assertEqual([r.sample_id for r in joined], ["mmhal-000", "mmhal-001"])
            self.assertEqual(joined[0].reference, "No one.")
            self.assertEqual(joined[1].response, "Silver.")

    def test_b05_to_b03_queued_bundle_revision_fingerprint_and_missing_image_deferral(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            existing_img = artifacts / "datasets" / "mmhal" / "images" / "present.jpg"
            existing_img.parent.mkdir(parents=True)
            existing_img.write_bytes(b"\xff\xd8\xff\xd9")

            src = root / "mmhal.json"
            rows = [
                {"image_filename": "present.jpg", "question": "Q0?", "gt_answer": "A0"},
                {"image_filename": "missing.jpg", "question": "Q1?", "gt_answer": "A1"},
            ]
            src.write_text(json.dumps(rows), encoding="utf-8")

            adapter = get_dataset_adapter("mmhal")
            loaded_first = adapter.load_dataset(
                src, artifact_root=artifacts, require_images=False
            )
            loaded_second = adapter.load_dataset(
                src, artifact_root=artifacts, require_images=False
            )
            self.assertEqual(loaded_first.info.revision, loaded_second.info.revision)
            self.assertTrue(loaded_first.samples[0].image_path.is_file())
            self.assertFalse(loaded_first.samples[1].image_path.is_file())

            queued_bundle = build_queued_bundle(
                run_id="runner-pilot-001",
                model_id="HuggingFaceTB/SmolVLM2-2.2B-Instruct",
                model_label="SmolVLM2 2.2B Instruct",
                model_revision="be92141c8d0ceb98596a923c308ac2bbb4a7c466",
                dataset_info=loaded_first.info,
                samples=loaded_first.samples,
            )
            validate_run_bundle(queued_bundle)
            self.assertEqual(queued_bundle["status"], "queued")
            self.assertEqual(queued_bundle["progress"], {"requested": 2, "outputs": 0})
            self.assertEqual([s["sample_id"] for s in queued_bundle["samples"]], ["mmhal-000", "mmhal-001"])

            rows[0]["question"] = "Q0 edited?"
            src.write_text(json.dumps(rows), encoding="utf-8")
            loaded_changed = adapter.load_dataset(
                src, artifact_root=artifacts, require_images=False
            )
            self.assertNotEqual(loaded_first.info.revision, loaded_changed.info.revision)


if __name__ == "__main__":
    unittest.main()
