import unittest
from unittest.mock import Mock, patch

from PIL import Image

from d03 import mmhal_v6 as v6


class TestRefinement(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.image = Image.new("RGB", (100, 100))
        self.audit = dict(main="correct", direct="Blue", observation="Blue cup.", regions=[])

    def test_subgroup_not_total(self):
        for answer, quote in [
            ("On the left: 2 zebras", "2 zebras"),
            ("There are 5 hats.\n- 2 top hats", "2 top hats"),
            ("In front of the other two pillows", "two pillows"),
            ("Two color groups", "Two color groups")]:
            self.assertTrue(v6.scope(answer, "[count] " + quote))
        self.assertIsNone(v6.scope("There are two cats.", "[count] two cats"))

    def test_presence(self):
        self.assertTrue(v6.scope("", "[presence] The stadium is filled with rows of seats."))
        self.assertIsNone(v6.scope("", "[presence] The stands are full of spectators."))

    def test_direction(self):
        question = "List objects from right to left"
        answer = "1. **Cup**\n2. **Plate**"
        self.assertTrue(v6.ordered_match(question, answer, "Right to left: cup, plate."))
        self.assertFalse(v6.ordered_match(question, answer, "Right to left: plate, cup."))

    def test_calculation_does_not_change_visual_verdict(self):
        s = "$2 per hour. 3 hours for $2."
        self.assertTrue(v6.rate_issue(s))
        self.assertFalse(v6.rate_issue("$2 per hour. 3 hours for $6."))
        a, rows = v6.refine("Rate?", s, self.image, self.model, self.audit,
                            [v6.finding("[text] $2", "supported", "Sign")])
        self.assertTrue(a["scope_notes"])
        self.assertEqual(rows[0]["verdict"], "supported")

    def test_short_zero_keeps_question_context(self):
        with patch.object(v6.v5, "probe", return_value=[(True, [[5,5,90,90]], "A dog")]) as check:
            a, rows = v6.refine("How many dogs are visible?", "0", self.image, self.model, self.audit, [])
            self.assertEqual(check.call_args.args[3], "dog")
            self.assertEqual(a["main"], "wrong")
            self.assertEqual(rows[0]["verdict"], "contradicted")

    def test_recovery_needs_verbatim_text(self):
        self.model.ask.return_value = "conflict | red | blue paint"
        with self.assertRaises(ValueError):
            v6.recover("Color?", "yellow", self.image, self.model)

    def test_correct_core_and_extra(self):
        answer = "Blue. All the children in the room are wearing red hats as they play near the cup."
        self.model.reader.read.return_value = "The child on the left has a bare head."
        self.model.ask.side_effect = ['{"verdict":"conflict","evidence":"The left child is bare headed."}', "confirmed"]
        a, rows = v6.refine("Color?", answer, self.image, self.model, self.audit,
                            [v6.finding("[color] Blue", "supported", "Blue cup")])
        self.assertNotIn("red hats", self.model.reader.read.call_args.args[1])
        self.assertEqual(a["main"], "correct")
        self.assertEqual(rows[0]["verdict"], "contradicted")

