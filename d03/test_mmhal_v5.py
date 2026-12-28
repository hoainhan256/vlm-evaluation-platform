import unittest
from unittest.mock import Mock
from PIL import Image

from d03.mmhal_v5 import METHOD, probe, resolve, review, targets


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.image = Image.new("RGB", (500, 500))

    def test_false_extra_claim_does_not_erase_correct_main(self):
        self.model.regions.boxes.return_value = [(.84, [20, 10, 240, 200])]
        self.model.ask.return_value = "1. One cat on the left"
        a, f = review("Color?", "White. There are two cats.", self.image, self.model,
                      dict(main="correct", direct="White"), [])
        self.assertEqual(a["main"], "correct")
        self.assertEqual(a["outcome"], "regional")
        self.assertEqual(f[0]["detector_id"], METHOD)
        self.assertIn("two cats", f[0]["claim"])

    def test_no_box_does_not_prove_absence(self):
        self.model.regions.boxes.return_value = []
        self.assertEqual(list(probe(self.model, self.image, "count", "dog", "one dog", 1)), [])

    def test_no_count_if_readings_disagree(self):
        self.model.regions.boxes.return_value = [(.81, [20, 10, 240, 200])]
        self.model.ask.return_value = "2. Two cats on the left"
        self.assertFalse(list(probe(self.model, self.image, "count", "cat", "three cats", 3)))

    def test_hidden_object_requires_two_views(self):
        self.model.regions.boxes.return_value = [(.4, [25, 25, 140, 140])]
        self.model.ask.side_effect = ["yes spotted head visible", "unknown no recognizable object"]
        self.assertFalse(list(probe(self.model, self.image, "count", "cat", "no cats", 0)))

    def test_comparison_requires_aligned_bases(self):
        self.model.regions.boxes.return_value = [(.8,[10,90,200,400]),(.9,[250,30,450,480])]
        args = next(targets("Which chair is taller?", "Left"))
        self.assertFalse(list(probe(self.model, self.image, *args)))
        self.model.regions.boxes.return_value[0][1][3] = 480
        self.assertTrue(next(probe(self.model, self.image, *args))[0])

    def test_no_reversal_of_negation(self):
        self.assertFalse(list(targets("Which cat is taller?", "Not the left cat.")))
        self.assertFalse(list(targets("Count?", "There are at least two cats.")))

    def test_weather_without_evidence(self):
        a, f = resolve("Weather?", dict(regions=[], direct="Sunny"), [
            dict(claim="[other] Sunny", verdict="contradicted", evidence="No sky visible")])
        self.assertEqual(a["outcome"], "limited")
        self.assertEqual(f[0]["verdict"], "uncertain")

