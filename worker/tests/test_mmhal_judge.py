"""Unit tests for automated B06 MMHal rubric judge (API and Local modes)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from worker.evaluators.core import EvaluationError
from worker.evaluators.mmhal import (
    MMHAL_API_JUDGE_PROTOCOL,
    MMHAL_LOCAL_JUDGE_PROTOCOL,
    audit_mmhal_bundle,
)
from worker.evaluators.mmhal_judge import judge_mmhal_bundle, parse_judge_score


def _sample_bundle() -> tuple[dict, bytes]:
    bundle = {
        "schema_version": "1.0",
        "run_id": "web-11111111-1111-4111-8111-111111111111",
        "source": "worker",
        "status": "completed",
        "model": {"id": "smolvlm2-2.2b", "label": "SmolVLM2 2.2B", "revision": None},
        "dataset": {"id": "mmhal", "label": "MMHal-Bench", "revision": None},
        "progress": {"requested": 2, "outputs": 2},
        "benchmark": None,
        "samples": [
            {
                "sample_id": "mmhal-000",
                "question": "How many dogs are in the image?",
                "image_ref": "img0.png",
                "reference": "There are two dogs.",
                "metadata": {"image_content": ["dog", "grass"], "question_type": "counting"},
                "status": "completed",
                "response": "There are two dogs playing on the grass.",
                "evaluation": None,
                "findings": [],
            },
            {
                "sample_id": "mmhal-001",
                "question": "What color is the car?",
                "image_ref": "img1.png",
                "reference": "The car is blue.",
                "metadata": {"image_content": ["car", "street"], "question_type": "attribute"},
                "status": "completed",
                "response": "The car is bright red.",
                "evaluation": None,
                "findings": [],
            },
        ],
    }
    raw_bytes = json.dumps(bundle).encode("utf-8")
    return bundle, raw_bytes


class TestMMHalAutoJudge(unittest.TestCase):
    def test_parse_judge_score_handles_plain_fenced_and_thought_outputs(self) -> None:
        self.assertEqual(
            parse_judge_score('{"score": 5, "explanation": "Accurate and detailed."}'),
            (5, "Accurate and detailed."),
        )
        self.assertEqual(
            parse_judge_score('```json\n{"score": "2", "explanation": "Wrong color."}\n```'),
            (2, "Wrong color."),
        )
        self.assertEqual(
            parse_judge_score('<think>Checking color mismatch...</think>\n{"score": 1, "explanation": "Hallucinated red car."}'),
            (1, "Hallucinated red car."),
        )
        self.assertEqual(
            parse_judge_score('<|channel>thought\nLet us check.<channel|>{"score": 6, "explanation": "Complete."}'),
            (6, "Complete."),
        )
        score, expl = parse_judge_score("Rating: 4\nReason: Mostly correct without hallucination.")
        self.assertEqual(score, 4)
        self.assertIn("Mostly correct", expl)

        with self.assertRaises(EvaluationError):
            parse_judge_score("No numeric rating provided at all.")
        with self.assertRaises(EvaluationError):
            parse_judge_score('{"score": 9, "explanation": "Out of bounds."}')

    def test_judge_mmhal_bundle_api_mode_produces_audited_bundle_and_progress(self) -> None:
        bundle, raw_bytes = _sample_bundle()
        responses = {
            "mmhal-000": '{"score": 6, "explanation": "Correct count and detail."}',
            "mmhal-001": '{"score": 1, "explanation": "Hallucinated red instead of blue."}',
        }
        with tempfile.TemporaryDirectory() as tmp:
            progress = Path(tmp) / "progress.json"
            evaluated = judge_mmhal_bundle(
                bundle,
                source_bytes=raw_bytes,
                mode="api",
                provider="gemini",
                api_model="gemini-2.5-flash",
                progress_file=progress,
                scorer_fn=lambda sample: responses[sample["sample_id"]],
            )
            progress_data = json.loads(progress.read_text(encoding="utf-8"))
            self.assertEqual(progress_data["completed_count"], 2)
            self.assertEqual(progress_data["total_count"], 2)

        self.assertEqual(evaluated["benchmark"]["protocol"], MMHAL_API_JUDGE_PROTOCOL)
        self.assertEqual(evaluated["benchmark"]["evaluated_samples"], 2)
        self.assertEqual(evaluated["samples"][0]["evaluation"]["result"]["score"], 6.0)
        self.assertEqual(evaluated["samples"][0]["evaluation"]["result"]["judge"], "API:gemini-2.5-flash")
        self.assertEqual(evaluated["samples"][0]["evaluation"]["result"]["score_source"], "auto_api_judge")
        self.assertTrue(evaluated["samples"][1]["evaluation"]["result"]["below_threshold"])
        audit = audit_mmhal_bundle(evaluated, expected_sample_count=2, expected_score_total=7, expected_below_threshold=1)
        self.assertTrue(audit.ok, audit.issues)

    def test_judge_mmhal_bundle_local_mode_and_validation(self) -> None:
        bundle, raw_bytes = _sample_bundle()
        evaluated = judge_mmhal_bundle(
            bundle,
            source_bytes=raw_bytes,
            mode="local",
            local_model="qwen3-4b",
            scorer_fn=lambda sample: '{"score": 5, "explanation": "Solid answer."}',
        )
        self.assertEqual(evaluated["benchmark"]["protocol"], MMHAL_LOCAL_JUDGE_PROTOCOL)
        self.assertEqual(evaluated["samples"][0]["evaluation"]["result"]["judge"], "Local:Qwen3-VL-4B-Instruct")
        self.assertEqual(evaluated["samples"][0]["evaluation"]["result"]["score_source"], "auto_local_judge")
        audit = audit_mmhal_bundle(evaluated, expected_sample_count=2, expected_score_total=10, expected_below_threshold=0)
        self.assertTrue(audit.ok, audit.issues)

        with self.assertRaises(EvaluationError):
            judge_mmhal_bundle(bundle, source_bytes=raw_bytes, mode="local", local_model="unknown-model")
        with self.assertRaises(EvaluationError):
            judge_mmhal_bundle(bundle, source_bytes=raw_bytes, mode="invalid")


if __name__ == "__main__":
    unittest.main()
