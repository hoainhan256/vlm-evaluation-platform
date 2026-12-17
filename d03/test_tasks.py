import unittest
from pathlib import Path
from d03.tasks import check_tasks


class TaskChecks(unittest.TestCase):
    def check(self, tasks, question, response, reference, observations):
        prompts = []
        replies = iter(observations)

        def read(request):
            prompts.append(request.question)
            return next(replies)

        rows = check_tasks(dict(sample_id="test", question=question, response=response,
                               reference=reference), Path("fixture"), read, tasks, "test")
        return [r["verdict"] for r in rows], prompts

    def test_independent_checks(self):
        verdicts, prompts = self.check(["count", "attribute"], "How many balls and what color?",
                                       "Two red balls", "Two blue balls", ["2", "blue"])
        self.assertEqual(verdicts, ["supported", "contradicted"])
        self.assertNotIn("blue", str(prompts))
        self.assertNotIn("red", str(prompts))

    def test_transcription_preserves_digits(self):
        self.assertEqual(self.check(["ocr"], "Read the sign", "101", "001", ["001"])[0], ["contradicted"])
        self.assertEqual(self.check(["ocr"], "Read the sign", "101", None, ["001"])[0], ["uncertain"])

    def test_claim_bindings(self):
        results, _ = self.check(["claims"], "Describe the photo.",
            "There are two cars. The cat is under the table. There is a bus. The sky is blue.",
            "There are three cars. The cat is above the table. There is no bus. The sky is blue.",
            ["3", "above", "no", "blue"])
        self.assertEqual(results, ["contradicted"] * 3 + ["supported"])

    def test_ambiguous_count(self):
        self.assertEqual(self.check(["count"], "How many?", "2-3", "1", ["1"])[0], ["uncertain"])
        self.assertEqual(self.check(["count"], "How many?", "3", "1", ["2"])[0], ["uncertain"])
