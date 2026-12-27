import unittest

from d03.mmhal_audit import baseline, iou, matches, outcome, probe_metrics, summarize, vocabulary


class AuditTests(unittest.TestCase):
    def test_name_boundaries_and_negation(self):
        lexicon = vocabulary([{"metadata": {"image_content": ["Car", "Teddy bear", "Bear", "Bus"]}}])
        self.assertEqual(baseline("Carpet, no bears.", ["Car"], lexicon)[0], "uncertain")
        self.assertEqual(baseline("Two teddy bears.", ["Teddy bear"], lexicon),
                         ("supported", ["teddy bear"], []))
        self.assertEqual(baseline("A car and two buses.", ["Car"], lexicon)[2], ["bus"])

    def test_decision_does_not_use_correctness(self):
        lexicon = ["dog"]
        self.assertEqual(baseline("Six dogs.", ["Dog"], lexicon)[0], "supported")
        self.assertEqual(baseline("A dog.", ["Person"], lexicon)[0], "contradicted")

    def test_exact_target_and_refusal(self):
        target = dict(object="dogs", kind="count", value="3")
        self.assertTrue(matches(target, [dict(claim="[count] dog · 3 — «three»")]))
        self.assertFalse(matches(target, [dict(claim="[number] dog · 3 — «three»")]))
        self.assertIsNone(matches(dict(object=""), []))

    def test_location_vs_crop(self):
        self.assertEqual(iou([0, 0, 2, 2], [0, 0, 4, 2]), .5)
        row = dict(obj="dog", negative="horse", scores=[.2, .05], candidates=[
            dict(name="dog", iou=.5, dino=.35, siglip=.3),
            dict(name="horse", iou=0, dino=.7, siglip=.02)])
        r = probe_metrics(row, .35, .5)
        self.assertTrue(r["dino_hit"] and r["dino_false_alarm"] and r["siglip_rank"])
        self.assertFalse(r["cascade_hit"] or r["cascade_false_alarm"] or r["siglip_hit"])

    def test_exclusions_and_abstention(self):
        self.assertEqual(outcome("incomplete", "contradicted"), "EX")
        self.assertEqual(outcome("correct", "technical"), "ERR")
        self.assertEqual(summarize(["TP", "FN", "UP", "EX"])["recall"], 1/3)
        self.assertIsNone(summarize(["UN", "UP"])["precision"])
