import copy
import unittest

from d05.worker.compare_visual import compare_paired


class PairedComparisonTests(unittest.TestCase):
    def setUp(self):
        self.before = {
            "experiment": {
                "ground_truth_sha256": "review-digest", "experiment_id": "baseline", "dataset_revision": "test-snapshot",
                "detector_model_id": "test-model", "detector_model_revision": "test-revision",
            },
            "per_sample_rows": [{
                "record_uid": "run::sample", "run_id": "run", "sample_id": "sample",
                "question": "Question", "response": "Answer", "reference": "Reference", "gt_label": "correct",
            }],
        }
        self.after = copy.deepcopy(self.before)
        self.after["experiment"]["experiment_id"] = "improved"

    def test_pairs_same_records(self):
        result = compare_paired(self.before, self.after)
        self.assertEqual(result["baseline_experiment_id"], "baseline")
        self.assertEqual(result["after"]["experiment"]["experiment_id"], "improved")

    def test_rejects_same_id_with_changed_answer(self):
        self.after["per_sample_rows"][0]["response"] = "Changed answer"
        with self.assertRaisesRegex(ValueError, "đã thay đổi"):
            compare_paired(self.before, self.after)

    def test_rejects_changed_label_file(self):
        self.after["experiment"]["ground_truth_sha256"] = "another-review"
        with self.assertRaisesRegex(ValueError, "cùng nhãn"):
            compare_paired(self.before, self.after)
