from pathlib import Path
import unittest

from d03.claims import check_claims, colors


class ClaimTests(unittest.TestCase):
    def test_colors(self):
        self.assertEqual(colors("The bus is red. The sky is blue."), {"bus": "red", "sky": "blue"})
        self.assertEqual(colors("The bus is red. The bus is blue. It is green. The car is not white."), {})

    def test_two_details(self):
        sample = dict(sample_id="test", question="Describe this image.", response="The car is red. The sky is blue.",
                      reference="The car is white. The sky is blue.")

        def answer(request):
            self.assertNotIn("red", request.question)
            self.assertNotIn("white", request.question)
            return "white" if "car" in request.question else "blue"

        results = check_claims(sample, Path("fixture"), answer, detector_id="test")
        self.assertEqual([f["verdict"] for f in results[:2]], ["contradicted", "supported"])

    def test_no_reference(self):
        sample = dict(sample_id="test", question="How many cats?", response="two", reference=None)
        results = check_claims(sample, Path("fixture"), lambda request: "one", detector_id="test")
        self.assertEqual(results[0]["verdict"], "uncertain")
        self.assertIn("khác nhau", results[0]["evidence"])
