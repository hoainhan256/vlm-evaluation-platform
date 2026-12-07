"""Unit tests for multi-source, multi-format ingestion and fault isolation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from d02.worker.ingest import ingest_sources
from d02.worker.registry import SourceEntry, SourceRegistry


class TestMultiSourceIngest(unittest.TestCase):
    def test_multi_format_and_fault_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Valid run_bundle JSON
            bundle = {
                "schema_version": "1.0",
                "run_id": "run-bundle-01",
                "source": "imported",
                "model": {"id": "model-a", "label": "Model A", "revision": "v1"},
                "dataset": {"id": "mmhal", "label": "MMHal-Bench", "revision": "2024"},
                "status": "completed",
                "progress": {"requested": 1, "outputs": 1},
                "benchmark": None,
                "samples": [
                    {
                        "sample_id": "s1",
                        "question": "Is there a cat?",
                        "image_ref": "cat.png",
                        "reference": "No.",
                        "metadata": {"type": "adversarial"},
                        "status": "completed",
                        "response": "Yes, a black cat.",
                        "evaluation": None,
                        "findings": [],
                    }
                ],
            }
            p_bundle = root / "bundle.json"
            p_bundle.write_text(json.dumps(bundle), encoding="utf-8")

            # 2. Valid POPE JSONL
            p_pope = root / "pope.jsonl"
            p_pope.write_text(
                json.dumps({"question_id": "p1", "image": "dog.png", "text": "Is there a dog?", "response": "Yes", "label": "yes", "category": "popular"})
                + "\n",
                encoding="utf-8",
            )

            # 3. Valid HallusionBench CSV
            p_hall = root / "hallusion.csv"
            p_hall.write_text(
                "id,set_id,category,subcategory,image_path,question,model_answer,gt_answer,status\n"
                "h1,set42,VD,illusion,ill1.png,Are lines equal?,No,Yes,completed\n",
                encoding="utf-8",
            )

            # 4. Broken source (invalid JSON)
            p_broken = root / "broken.json"
            p_broken.write_text("{not valid json", encoding="utf-8")

            reg = SourceRegistry(
                [
                    SourceEntry.from_dict({"source_id": "s-bundle", "adapter": "run_bundle", "source_path": str(p_bundle)}),
                    SourceEntry.from_dict({"source_id": "s-pope", "adapter": "pope", "source_path": str(p_pope), "run_id": "run-pope-01", "dataset_id": "pope", "model_id": "model-b"}),
                    SourceEntry.from_dict({"source_id": "s-hall", "adapter": "hallusion_bench", "source_path": str(p_hall), "run_id": "run-hall-01", "dataset_id": "hallusion", "model_id": "model-c"}),
                    SourceEntry.from_dict({"source_id": "s-broken", "adapter": "mmhal_inference", "source_path": str(p_broken), "run_id": "run-bad"}),
                ]
            )

            batch = ingest_sources(reg)
            self.assertEqual(len(batch.records), 3)
            self.assertEqual(len(batch.errors), 1)
            self.assertEqual(batch.errors[0]["source_id"], "s-broken")
            self.assertEqual(reg.get("s-broken").processing_status, "failed")
            self.assertEqual(reg.get("s-pope").processing_status, "ingested")
            hall_rec = next(r for r in batch.records if r.source_id == "s-hall")
            self.assertEqual(hall_rec.group_id, "hallusion::VD::illusion::set42")

    def test_mmhal_inference_joins_template_metadata_and_keeps_missing_image(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            resp = root / "responses.json"
            resp.write_text(
                json.dumps([{"id": "abc123", "image": "sample_abc123", "question": "Q?", "ground_truth": "GT", "model_answer": "Ans", "inference_status": "SUCCESS"}]),
                encoding="utf-8",
            )
            tpl = root / "template.json"
            tpl.write_text(
                json.dumps([{"image_id": "abc123", "image_src": "https://example.com/12345_o.jpg", "image_content": ["Dog"], "question_type": "attribute", "question_topic": "indoor"}]),
                encoding="utf-8",
            )
            reg = SourceRegistry(
                [
                    SourceEntry.from_dict(
                        {
                            "source_id": "mmhal-qwen",
                            "adapter": "mmhal_inference",
                            "source_path": str(resp),
                            "dataset_source_path": str(tpl),
                            "run_id": "run-qwen",
                            "dataset_id": "mmhal",
                            "model_id": "qwen3",
                        }
                    )
                ]
            )
            batch = ingest_sources(reg)
            self.assertEqual(len(batch.records), 1)
            rec = batch.records[0]
            self.assertEqual(rec.image_id, "abc123")
            self.assertEqual(rec.image_ref, "https://example.com/12345_o.jpg")
            self.assertEqual(rec.metadata["question_topic"], "indoor")

    def test_pope_and_hallusion_real_schemas_with_config_and_aux_join(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # POPE predictions with repeated question_id across categories, unique id, and summary config
            pope_pred = root / "vlm_predictions.jsonl"
            pope_pred.write_text(
                "\n".join(
                    [
                        json.dumps({"id": 10, "question_id": 1, "question": "Is there a person?", "prediction": "Yes", "image_source": "COCO_val2014_000000000001", "category": "random", "status": "ok", "latency_ms": 12.5}),
                        json.dumps({"id": 11, "question_id": 1, "question": "Is there a person?", "prediction": "No", "image_source": "COCO_val2014_000000000001", "category": "popular", "status": "ok", "latency_ms": 11.0}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            pope_csv = root / "pope_questions.csv"
            pope_csv.write_text(
                "id,question_id,question,answer,image_source,category\n"
                "10,1,Is there a person?,yes,COCO_val2014_000000000001,random\n"
                "11,1,Is there a person?,no,COCO_val2014_000000000001,popular\n",
                encoding="utf-8",
            )
            pope_cfg = root / "inference_summary.json"
            pope_cfg.write_text(
                json.dumps({"model_name": "microsoft/Phi-4-multimodal-instruct", "dataset_name": "lmms-lab/POPE", "dataset_revision": "rev-pope", "subset_name": "pope_900"}),
                encoding="utf-8",
            )

            # HallusionBench responses + evaluation.json + run_metadata.json (including visual_input: false)
            hb_resp = root / "hb_responses.json"
            hb_resp.write_text(
                json.dumps(
                    [
                        {"sample_id": "hb_01", "category": "VS", "subcategory": "chart", "visual_input": True, "set_id": "11", "figure_id": "1", "question_id": "0", "filename": "./VS/chart/11_1.png", "question": "Does blue exceed red?", "model_answer": "Yes", "inference_status": "ok"},
                        {"sample_id": "hb_02", "category": "VS", "subcategory": "chart", "visual_input": False, "set_id": "11", "figure_id": "1", "question_id": "1", "filename": None, "question": "Text only?", "model_answer": "No", "inference_status": "ok"},
                    ]
                ),
                encoding="utf-8",
            )
            hb_eval = root / "hb_eval.json"
            hb_eval.write_text(
                json.dumps([{"sample_id": "hb_01", "gt_answer": "yes", "difficulty": "easy", "is_correct": True}]),
                encoding="utf-8",
            )
            hb_cfg = root / "run_metadata.json"
            hb_cfg.write_text(
                json.dumps({"run_id": "pilot_smolvlm2", "model_id": "HuggingFaceTB/SmolVLM2-2.2B-Instruct", "resolved_model_revision": "rev-smol", "dataset_source": "rayguan/HallusionBench", "dataset_revision": "rev-hb"}),
                encoding="utf-8",
            )

            reg = SourceRegistry(
                [
                    SourceEntry.from_dict({"source_id": "pope-real", "adapter": "pope", "source_path": str(pope_pred), "dataset_source_path": str(pope_csv), "config_source_path": str(pope_cfg)}),
                    SourceEntry.from_dict({"source_id": "hb-real", "adapter": "hallusion_bench", "source_path": str(hb_resp), "dataset_source_path": str(hb_eval), "config_source_path": str(hb_cfg)}),
                ]
            )
            batch = ingest_sources(reg)
            self.assertEqual(batch.errors, [])
            self.assertEqual(len(batch.records), 4)

            pope_recs = [r for r in batch.records if r.source_id == "pope-real"]
            self.assertEqual([r.sample_id for r in pope_recs], ["10", "11"])
            self.assertEqual([r.reference for r in pope_recs], ["yes", "no"])
            self.assertEqual(pope_recs[0].run_id, "pope_900")
            self.assertEqual(pope_recs[0].model_id, "microsoft/Phi-4-multimodal-instruct")
            self.assertEqual(pope_recs[0].dataset_id, "lmms-lab/POPE")

            hb_recs = [r for r in batch.records if r.source_id == "hb-real"]
            self.assertEqual(hb_recs[0].reference, "yes")
            self.assertEqual(hb_recs[0].model_id, "HuggingFaceTB/SmolVLM2-2.2B-Instruct")
            self.assertEqual(hb_recs[1].metadata.get("modality"), "text_only")


if __name__ == "__main__":
    unittest.main()
