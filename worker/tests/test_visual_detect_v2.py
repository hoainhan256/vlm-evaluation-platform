"""D03 v2 tests scope, sight-line caution and localized attribute evidence."""

from pathlib import Path
import unittest

from d03.visual_v2 import check_visual_answer


class VisualChecks(unittest.TestCase):
    def test_comparison_asks_only_for_one_attribute_not_the_candidate_colors(self):
        prompts = []

        def observe(request):
            prompts.append(request.question)
            self.assertEqual(request.image_path, Path("image.jpg"))
            return "orange"

        [finding] = check_visual_answer(
            {"sample_id": "sample", "question": "Compare the tools in the photo.",
             "reference": "A brush with an orange handle.",
             "response": "The brush, scraper, and rake have rubber handles (black, blue, orange respectively)."},
            Path("image.jpg"), observe,
        )
        self.assertEqual(finding["verdict"], "contradicted")
        self.assertIn("«black»", finding["evidence"])
        self.assertEqual(len(prompts), 1)
        self.assertIn("handle of the brush", prompts[0])
        self.assertNotIn("black", prompts[0])
        self.assertNotIn("orange", prompts[0])

    def test_counts_use_direct_answer_instead_of_numbers_in_explanation(self):
        sample = {
            "sample_id": "sample", "question": "How many bikes can you see?",
            "response": "There are three bikes. Two are on the left and one is on the right.",
            "reference": "There are three bikes.",
        }
        self.assertEqual(check_visual_answer(sample, Path("image.jpg"), lambda _: "3")[0]["verdict"], "supported")

    def test_count_disagreement_with_partial_object_remains_uncertain(self):
        sample = {
            "sample_id": "sample", "question": "How many trees are there?",
            "response": "There are four trees. One is partially visible at the edge.",
            "reference": "There are three trees.",
        }
        [finding] = check_visual_answer(sample, Path("image.jpg"), lambda _: "3")
        self.assertEqual(finding["verdict"], "uncertain")
        self.assertIn("bị cắt khung", finding["evidence"])

    def test_setting_and_empty_container_are_evaluated_without_yes_no(self):
        cases = [
            ("Is this indoors or outdoors?", "This is indoors. Outdoor items are not visible.", "Inside a room.", "indoors"),
            ("What is in the bowl?", "The bowl is empty.", "Nothing is in the bowl.", "Nothing."),
        ]
        for question, response, reference, observation in cases:
            with self.subTest(question=question):
                sample = {"sample_id": "sample", "question": question, "response": response, "reference": reference}
                self.assertEqual(check_visual_answer(sample, Path("image.jpg"), lambda _: observation)[0]["verdict"], "supported")

    def test_reference_and_image_disagreement_cannot_confirm_the_answer(self):
        sample = {
            "sample_id": "sample", "question": "Which building is taller?",
            "response": "The one on the left appears taller.",
            "reference": "The right building is taller.",
        }
        self.assertEqual(check_visual_answer(sample, Path("image.jpg"), lambda _: "Left")[0]["verdict"], "uncertain")
