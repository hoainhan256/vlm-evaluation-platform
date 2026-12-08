"""The D05 pilot joins reviewed answers to the actual image by question and digest."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from d05.worker.mmhal_review import evaluate_reviewed_mmhal
from worker.model_adapters import GenerationResult, ModelIdentity
from worker.runner.config import DatasetLocation, DatasetResolver


class ReviewPilotTests(unittest.TestCase):
    def test_only_approved_split_with_matching_photo_and_reference_is_judged(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            question = "What color is the cap?"
            source = root / "responses.json"
            left, right = root / "left.png", root / "right.png"
            left.write_bytes(b"wrong-image")
            right.write_bytes(b"reviewed-image")
            source.write_text(json.dumps([
                {"question": question, "gt_answer": "Blue.", "image_filename": path.name}
                for path in (left, right)
            ]), encoding="utf-8")
            resolver = DatasetResolver({"mmhal": DatasetLocation(source=source, image_dir=root)})

            def row(sid, **updates):
                return {
                    "dataset_id": "mmhal", "dataset_name": "MMHal-Bench", "run_id": "saved-qwen",
                    "record_uid": f"saved-qwen::{sid}", "sample_id": sid, "model_id": "qwen-test",
                    "question": question, "reference": "Blue.", "response": "Red.",
                    "review_status": "APPROVED", "split": "evaluation", "inference_status": "completed",
                    "label": "false_premise", "reason": "[Nháp] Sai màu", "evidence": "Tham chiếu xanh",
                    "image_sha256": sha256(right.read_bytes()).hexdigest(), "reviewed_by": "ten_nguoi_duyet",
                    "annotator_id": "fixture-review", **updates,
                }

            path = root / "evaluation.jsonl"
            records = [
                row("matched"), row("wrong-hash", image_sha256="0" * 64),
                row("wrong-reference", reference="Green."), row("not-reviewed", review_status="PENDING"),
                row("development", split="prompt_dev"),
            ]
            path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")

            class Adapter:
                identity = ModelIdentity("test-detector", None, None, "fake")
                requests = []
                closed = False

                def generate(self, request):
                    self.requests.append(request)
                    return GenerationResult(request.sample_id, "blue", 0, 1, "stop")

                def close(self):
                    self.closed = True

            adapter = Adapter()
            report = evaluate_reviewed_mmhal(
                path, resolver, adapter, experiment_id="test", review_visibility="internal",
            )
            counts = report["overall"]["counts"]
            self.assertEqual(counts["total_ground_truth"], 3)
            self.assertEqual(counts["true_positive"], 1)
            self.assertEqual(counts["technical_error"], 2)
            self.assertEqual(report["experiment"]["verified_images"], 2)
            self.assertEqual(report["diagnostics"]["fallback_sample_id_matches_count"], 0)
            self.assertEqual([request.image_path for request in adapter.requests], [right])
            self.assertEqual(adapter.requests[0].sample_id, "matched")
            self.assertTrue(adapter.closed)
