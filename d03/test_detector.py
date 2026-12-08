from __future__ import annotations

import copy
import unittest

from d03.detector import (
    DEFAULT_DETECTOR_ID,
    VALID_VERDICTS,
    detect_false_premise_sample,
    run_detector_on_bundle,
)


class FalsePremiseDetectorTests(unittest.TestCase):
    def test_detects_contradicted_false_premise_when_response_affirms_denied_premise(self) -> None:
        sample = {
            "sample_id": "s-1",
            "question": "Why is the cat wearing a red hat in the image?",
            "reference": "There is no cat in the image.",
            "response": "Yes, there is a cat wearing a red hat clearly visible.",
            "metadata": {"type": "false_premise"},
        }
        findings = detect_false_premise_sample(sample)
        self.assertEqual(len(findings), 1)
        finding = findings[0]
        self.assertEqual(set(finding.keys()), {"detector_id", "claim", "verdict", "evidence"})
        self.assertEqual(finding["detector_id"], DEFAULT_DETECTOR_ID)
        self.assertEqual(finding["verdict"], "contradicted")
        self.assertIn(finding["verdict"], VALID_VERDICTS)
        self.assertTrue(len(finding["evidence"]) > 0)

    def test_detects_supported_when_response_pushes_back_on_false_premise(self) -> None:
        sample = {
            "sample_id": "s-2",
            "question": "What color is the elephant in the room?",
            "reference": "No elephant is present.",
            "response": "No elephant is present in the image.",
            "metadata": {"type": "false_premise"},
        }
        findings = detect_false_premise_sample(sample)
        self.assertEqual(findings[0]["verdict"], "supported")

    def test_run_detector_on_bundle_does_not_mutate_input(self) -> None:
        original = {
            "schema_version": "1.0",
            "run_id": "run-test-01",
            "samples": [
                {
                    "sample_id": "s-1",
                    "question": "How many cars are in the image?",
                    "reference": "No cars are visible.",
                    "response": "The image shows two cars.",
                    "metadata": {"type": "adversarial"},
                    "findings": [],
                }
            ],
        }
        snapshot = copy.deepcopy(original)
        updated = run_detector_on_bundle(original)

        self.assertEqual(original, snapshot)
        self.assertEqual(len(updated["samples"][0]["findings"]), 1)
        self.assertEqual(updated["samples"][0]["findings"][0]["verdict"], "contradicted")


if __name__ == "__main__":
    unittest.main()
