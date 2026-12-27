import unittest
from unittest.mock import Mock

from PIL import Image

from d03 import mmhal_v7 as v7, mmhal_v8 as v8


class TestCounterexamples(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (640, 480))
        self.models = Mock()
        self.models.regions.boxes.return_value = [
            (.8, [10, 10, 210, 400]), (.7, [250, 20, 500, 410])]
        self.audit = dict(main="correct", direct="Green", regions=[], outcome="supported")
        self.rows = [dict(claim="[color] Green", verdict="supported", evidence="Green shirt")]

    def test_wrong_clause_does_not_trigger(self):
        self.models.ask.return_value = "1 | Black | White shirt at center"
        report = v7.challenge("Color?", "Green. Black.", self.image, self.models)
        self.assertEqual(report["status"], "invalid")

    def test_only_first_reader_disagrees(self):
        self.models.ask.side_effect = ["2 | Black | White shirt at center", "unknown"]
        report = v7.challenge("Color?", "Green. Black.", self.image, self.models)
        self.assertEqual(report["status"], "unconfirmed")

    def check_answer(self, answer):
        return v8.refine("Shirt color?", answer, self.image, self.models, self.audit, self.rows)

    def test_counterexample_keeps_direct_answer(self):
        self.models.ask.return_value = "bare hair is directly visible on his head"
        audit, rows = self.check_answer("Green. Both men are wearing helmets.")
        self.assertEqual(rows[0]["verdict"], "contradicted")
        self.assertEqual(audit["main"], "correct")
        self.assertEqual(audit["regions"][0]["boxes"], [[250, 20, 500, 150]])
        self.assertFalse(self.audit["regions"])
        self.assertEqual(len(self.rows), 1)
        for call in self.models.ask.call_args_list:
            self.assertNotIn("Green", str(call.args))

    def test_disagreement_abstains_from_new_warning(self):
        self.models.ask.side_effect = ["bare hair on right", "covered by a hat", "unknown"]
        a, rows = self.check_answer("Green. Both men are wearing helmets.")
        self.assertEqual(len(rows), 1)
        self.assertFalse(a["regions"])

    def test_negation_and_hedging(self):
        for answer in ("Not all men are wearing helmets.", "Both men might be wearing helmets.",
                       "One of the men is wearing a helmet.", "The photo has no ceiling."):
            self.assertFalse(list(v8.probes(answer)))

    def test_missing_box_is_not_evidence(self):
        self.models.regions.boxes.return_value = []
        a, rows = self.check_answer("Both men are wearing helmets.")
        self.assertFalse(a["regions"])
        self.models.ask.assert_not_called()


class TestLocalReading(unittest.TestCase):
    def test_disagreeing_text_crops_do_not_trigger(self):
        from d03.mmhal_v9 import read_twice
        m = Mock()
        m.ask.side_effect = ["123", "128"]
        self.assertIsNone(read_twice(m, Image.new("RGB", (80, 80)), [12, 10, 40, 40], "Read digits"))

    def test_two_readings_for_another_number(self):
        from d03.mmhal_v9 import local_conflicts
        m = Mock()
        m.regions.boxes.return_value = [(.9, [12, 10, 40, 40])]
        m.ask.return_value = "278"
        answer = "The runner in the blue shirt is wearing number 278."
        self.assertEqual(list(local_conflicts(answer, Image.new("RGB", (80, 80)), m)), [])
        conflict, = local_conflicts(answer.replace("278", "224"), Image.new("RGB", (80, 80)), m)
        self.assertIn("278", conflict[-1])
        self.assertNotIn("224", str(m.ask.call_args))

    def test_conflicting_counts_do_not_prove_absence(self):
        from d03.mmhal_v9 import refine
        claim = "[count] four books"
        audit = dict(observation="There are four books near the chair.", regions=[dict(claim=claim)])
        item = dict(claim=claim, evidence="book · DINO có 3 vùng", verdict="contradicted")
        a, rows = refine("Describe.", "four books", None, None, audit, [item])
        self.assertEqual(rows[0]["verdict"], "uncertain")
        self.assertFalse(a["regions"])
        self.assertEqual(item["verdict"], "contradicted")

class TestOwnership(unittest.TestCase):
    def test_unique_head_inside_upper_body(self):
        from d03.mmhal_v10 import owner
        p = [20, 20, 200, 400]
        self.assertEqual(owner([50, 30, 110, 100], [p], True), p)
        self.assertIsNone(owner([50, 220, 110, 270], [p], True))

    def test_overlap_or_tiny_bib(self):
        from d03.mmhal_v10 import owner
        people = [[20, 20, 200, 400], [90, 20, 300, 400]]
        self.assertIsNone(owner([100, 90, 170, 160], people))
        self.assertIsNone(owner([50, 100, 59, 109], people))
        self.assertIsNone(owner([1, 1, 40, 40], people))

    def test_unbound_counterexample_is_withdrawn(self):
        from d03.mmhal_v10 import refine
        model = Mock()
        model.regions.boxes.return_value = []
        sentence = "Both men are wearing hats."
        claim = "[attribute] " + sentence
        a = dict(regions=[dict(claim=claim, conflict=True, evidence="bare")])
        previous = [dict(claim=claim, verdict="contradicted", evidence="bare")]
        report, rows = refine("", sentence, Image.new("RGB", (64, 64)), model, a, previous)
        self.assertEqual(rows[0]["verdict"], "uncertain")
        self.assertFalse(report["regions"])
        self.assertTrue(a["regions"])
