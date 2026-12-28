import unittest
from unittest.mock import Mock

from d03.mmhal_pairs import evaluate, views


class PairTests(unittest.TestCase):
    def test_no_proposal_has_no_crop_decision(self):
        image = Mock(width=200, height=100)
        self.assertEqual(list(views(image, [])), [("full", image)])

    def test_threshold_union_and_padding(self):
        image = Mock(width=200, height=100)
        boxes = [(.2, [0, 10, 40, 30]), (.35, [100, 10, 180, 100])]
        self.assertEqual(list(dict(views(image, boxes))), ["full", "0.20", "0.35"])
        self.assertEqual(image.crop.call_args_list[0].args[0], (0, 0, 200, 100))
        self.assertEqual(image.crop.call_args_list[1].args[0], (88, 0, 192, 100))

    def test_no_position_preference(self):
        def scorer(image, prompts):
            return [2 if p.endswith("left") else 1 for p in prompts]
        for a, b, result in [("left", "right", True), ("right", "left", False), ("left", "left", False)]:
            row = {"yes": a, "no": b}
            self.assertEqual(evaluate(None, row, [], scorer)["full"]["correct"], result)

class PresenceTests(unittest.TestCase):
    def test_quote_negation_and_action_scope(self):
        from d03.mmhal_presence_probe import parse
        self.assertEqual(parse('["bus","car","dog"]', 'No bus, a car.'), {'bus':False, 'car':True})
        self.assertEqual(parse('["person"]', 'No person is sitting.'), {})
        self.assertEqual(parse('["tree"]', 'There might be a tree.'), {})

    def test_candidate_and_box_veto(self):
        from d03.mmhal_presence_gate import eligible, check
        self.assertFalse(eligible("red", True, [-1]*3))
        self.assertFalse(eligible("dog", True, [-1, 1, -2]))
        self.assertTrue(eligible("dog", True, [-1]*3))
        model = Mock()
        model.boxes.return_value = [(.7,[0,0,10,10])]
        model.scores.return_value = [.6,.5]
        self.assertFalse(check(model, Mock(), "dog")["warning"])
