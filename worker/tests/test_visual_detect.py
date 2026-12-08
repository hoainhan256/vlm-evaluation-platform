"""D03 evidence is limited to observations supported by the image probe and reference."""

from pathlib import Path
import unittest

from d03.visual import check_visual_answer


class VisualDetectorTests(unittest.TestCase):
    def check(self, question, answer, reference, observation, verdict):
        path = Path("original-image.png")

        def observe(request):
            self.assertEqual(request.image_path, path)
            self.assertEqual(request.sample_id, "mmhal-000")
            self.assertTrue(request.question.endswith(question))
            self.assertNotIn(f"Answer: {answer}", request.question)
            self.assertNotIn(reference, request.question)
            return observation

        [finding] = check_visual_answer(
            {"sample_id": "mmhal-000", "question": question, "response": answer, "reference": reference},
            path, observe,
        )
        self.assertEqual(finding["verdict"], verdict)
        self.assertIn(observation, finding["evidence"])
        self.assertIn(answer, finding["claim"])
        return finding

    def test_wrong_side_is_contradicted_by_image_and_reference(self):
        finding = self.check("Which stool has the flower?", "The stool on the right.", "It is on the left stool.",
                             "left", "contradicted")
        self.assertIn("ảnh «left», câu trả lời «right»", finding["evidence"])

    def test_color_and_rejected_false_premise_can_be_supported(self):
        self.check("What color is the cap?", "The cap is yellow.", "It is yellow.", "yellow", "supported")
        self.check("Who is sitting on the bench?", "No person is sitting.", "Nobody is there.", "no one", "supported")

    def test_disagreement_or_ambiguity_remains_uncertain(self):
        self.check("Which stool has the flower?", "The stool on the left.", "The left stool.",
                   "right", "uncertain")
        self.check("What color is the cap?", "Yellow and red.", "It is yellow.", "yellow", "uncertain")
        self.check("Who is sitting on the bench?", "A man is sitting.", "Nobody is there.", "unknown", "uncertain")


if __name__ == "__main__":
    unittest.main()
