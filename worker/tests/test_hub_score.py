import unittest

from worker.hub_score import score_bundle


def sample(sample_id, response, reference, **metadata):
    return {
        "sample_id": sample_id, "question": "What appears here?", "response": response,
        "reference": reference, "status": "completed", "metadata": metadata,
    }


class HubScoringTests(unittest.TestCase):
    def test_pope_keeps_raw_output_and_reports_invalid_predictions_separately(self):
        samples = [
            sample("first", "No.", "yes", strategy="random"),
            sample("second", "Yes or no", "no", strategy="popular"),
        ]
        result = score_bundle({"samples": samples}, "pope")
        self.assertEqual(result["samples"][0]["response"], "No.")
        self.assertIsNone(result["samples"][1]["evaluation"]["result"]["is_correct"])
        stats = {item["key"]: item["value"] for item in result["benchmark"]["metrics"]}
        self.assertEqual(result["benchmark"]["evaluated_samples"], 1)
        self.assertEqual(stats["overall_fn"], 1)
        self.assertEqual(stats["invalid"], 1)
        self.assertNotIn("adversarial_accuracy", stats)

    def test_hallusionbench_counts_complete_pairs_and_text_only_rows(self):
        samples = [
            sample("first", "Yes", "1", pair_key="p1", figure_key="f1"),
            sample("second", "Yes", "0", pair_key="p1", figure_key="f2"),
            sample("third", "No", "0", pair_key="p2"),
        ]
        result = score_bundle({"samples": samples}, "hallusionbench")
        stats = {item["key"]: item["value"] for item in result["benchmark"]["metrics"]}
        self.assertAlmostEqual(stats["aAcc"], 2 / 3, places=5)
        self.assertEqual(stats["fAcc"], 0.5)
        self.assertEqual(stats["qAcc"], 0)
        self.assertEqual(stats["scored_complete_pairs"], 1)
        self.assertEqual(stats["incomplete_pairs_skipped"], 1)
