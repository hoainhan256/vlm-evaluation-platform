import json
import unittest
from unittest.mock import Mock

from d03.mmhal import verify, COLORS


class MMHalTests(unittest.TestCase):
    def setUp(self):
        self.models = Mock()
        self.models.boxes.return_value = [(.81, [0, 0, 20, 20])]
        self.models.scores.side_effect = lambda crop, texts: (
            [.95] if len(texts) == 1 else [.1, .9] if len(texts) == 2 else [.9 if c == "red" else .02 for c in COLORS])

    def check(self, answer, facts, question="What color is the car?"):
        self.models.extract.return_value = json.dumps(facts)
        rows = verify(question, answer, Mock(), self.models)
        self.models.extract.assert_called_with(question, answer)
        return [row["verdict"] for row in rows]

    def test_correct_core_with_hallucinated_extra(self):
        self.assertEqual(self.check("Red. There is no dog.", [
            ["car", "color", "red", "Red"], ["dog", "present", "no", "no dog"]
        ]), ["supported", "contradicted"])

    def test_non_answer_and_missing_grounding(self):
        self.assertEqual(self.check("I don't know.", []), ["uncertain"])
        self.models.boxes.return_value = []
        self.assertEqual(self.check("Blue", [["car", "color", "blue", "Blue"]]), ["uncertain"])

    def test_negative_action_not_negative_presence(self):
        self.assertEqual(self.check("No person is sitting.", [
            ["person", "present", "no", "No person is sitting"]
        ]), ["uncertain"])

    def test_weak_confirmation_and_invented_quote(self):
        self.models.scores.side_effect = lambda crop, texts: [.1]
        self.assertEqual(self.check("No", [["dog", "present", "no", "No"]], "Is there a dog?"), ["uncertain"])
        self.assertEqual(self.check("Red", [["car", "color", "blue", "Blue"]]), ["uncertain"])

    def test_no_to_action_does_not_deny_presence(self):
        self.assertEqual(self.check("No", [["dog", "present", "no", "No"]], "Is the dog sleeping?"), ["uncertain"])

    def test_scoring_includes_abstentions_in_recall(self):
        from d03.mmhal_review import report
        rows = [dict(reviewer_a=k, reviewer_b=k, adjudicated=k) for k in ["yes", "yes", "no", "no"]]
        result = report(rows, ["yes", "uncertain", "technical", "yes"])
        self.assertEqual((result["kappa"], result["precision"], result["recall_all"], result["coverage"]),
                         (1, .5, .5, .5))

    def test_relations_and_count(self):
        self.models.boxes.side_effect = lambda image, name: (
            [(.9, [40, 0, 50, 20])] if name == "cat" else [(.9, [0, 0, 20, 20])])
        self.assertEqual(self.check("Cat left of dog", [["cat", "left", "dog", "Cat left of dog"]]),
                         ["contradicted"])
        self.models.boxes.side_effect = None
        self.assertEqual(self.check("Two cars", [["cars", "count", "2", "Two cars"]]), ["uncertain"])

    def test_color_requires_a_separate_part(self):
        self.models.boxes.side_effect = lambda image, name: (
            [(.8, [2, 2, 12, 12])] if name == "lid" else [(.8, [0, 0, 20, 20])])
        facts = [["bottle cap", "color", "blue", "Blue"]]
        self.assertEqual(self.check("Blue", facts, "What color is the bottle cap?"), ["contradicted"])
        self.models.boxes.side_effect = None
        self.assertEqual(self.check("Blue", facts, "What color is the bottle cap?"), ["uncertain"])

    def test_seats_need_positive_evidence_and_no_person(self):
        from d03.mmhal import empty_seats
        image = Mock(width=400, height=200)
        regions = {"chair": [(.8, [10, 10, 100, 100]), (.9, [200, 20, 300, 130])]}
        self.models.boxes.side_effect = lambda image, name: regions.get(name, [])
        self.models.scores.side_effect = lambda crop, texts: [.91, .1]
        self.assertEqual(empty_seats(image, self.models, "chair")[0], "supported")
        self.models.scores.side_effect = [[.91, .1], [.91, .1], [.8, .8]]
        self.assertEqual(empty_seats(image, self.models, "chair")[0], "uncertain")
        regions["person"] = [(.22, [30, 20, 50, 80])]
        self.assertEqual(empty_seats(image, self.models, "chair")[0], "uncertain")

    def test_relative_position_uses_the_pair_and_rejects_ambiguous_context(self):
        regions = {"table": [(.7, [10, 80, 50, 150]), (.8, [70, 80, 110, 150])],
                   "cup": [(.8, [80, 60, 100, 80])], "pen": [(.9, [82, 20, 94, 70])]}
        self.models.boxes.side_effect = lambda image, name: regions[name]
        for side, verdict in (("left", "contradicted"), ("right", "supported")):
            self.assertEqual(self.check(f"The table on the {side} has a cup with a pen.", []), [verdict])
        regions["pen"].append((.8, [5, 10, 20, 30]))
        self.assertEqual(self.check("The table on the right has a cup with a pen.", []), ["uncertain"])
