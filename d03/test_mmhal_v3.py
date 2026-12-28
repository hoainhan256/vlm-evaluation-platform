import unittest
from unittest.mock import Mock

from d03.mmhal_v3 import clean_rows, direct, regions, verify, mirrored_pairs


class MMHalV3Tests(unittest.TestCase):
    def test_normalize_first_json_and_preserve_negation(self):
        rows = clean_rows('''Here: [["two cats","number","two","two cats"],
            ["car","position","left of the tree","car left of the tree"],
            ["picture","other","picture","the picture"]]
            Q: invented question?''')
        self.assertEqual(rows, [["cats", "count", "2", "two cats"],
                                ["car", "left", "tree", "car left of the tree"]])
        self.assertIsNone(direct("How many dogs are there?", "There are not two dogs."))
        self.assertIsNone(direct("What color is the car?", "Blue. There is no dog."))

    def test_short_and_compound_answers(self):
        self.assertEqual(direct("How many dogs are there?", "Two")[:3], ("dogs", "count", "2"))
        models = Mock()
        models.extract.return_value = '[["dog","present","no","no dog"],["car","colour","blue","Blue"]]'
        models.boxes.return_value = [(.9, [0, 0, 40, 40])]
        models.scores.side_effect = lambda crop, texts: [.9 if len(texts) <= 2 or "blue" in t else .01 for t in texts]
        results = verify("What color is the car?", "Blue. There is no dog.", Mock(), models)
        self.assertEqual([r["verdict"] for r in results], ["contradicted", "supported"])
        self.assertTrue(all(r["detector_id"] == "mmhal-grounded-v3" for r in results))

    def test_deduplicate_and_remove_group(self):
        models = Mock()
        models.boxes.return_value = [(.8, [0, 0, 40, 40]), (.8, [50, 0, 90, 40]), (.8, [0, 0, 100, 100])]
        models.scores.return_value = [.8, .8]
        boxes, stable, evidence = regions(Mock(), models, "dogs")
        self.assertEqual(len(boxes), 2)
        self.assertTrue(stable)
        self.assertIn("Bỏ vùng nhóm", evidence)

    def test_no_boxes_not_an_absence_claim(self):
        models = Mock()
        models.boxes.return_value = []
        result = verify("How many birds are there?", "Three", Mock(), models)
        self.assertEqual(result[0]["verdict"], "uncertain")

    def test_size_requires_separate_boxes(self):
        models = Mock()
        models.boxes.return_value = [(.8, [0, 0, 40, 40]), (.8, [50, 0, 130, 80])]
        result = verify("Which ball is bigger?", "Left", Mock(), models)
        self.assertEqual(result[0]["verdict"], "contradicted")
        models.boxes.return_value = [(.8, [0, 0, 60, 60]), (.8, [40, 0, 120, 80])]
        result = verify("Which ball is bigger?", "Left", Mock(), models)
        self.assertEqual(result[0]["verdict"], "uncertain")

    def test_mirror_requires_bijection(self):
        boxes = [[0, 0, 20, 20], [50, 0, 70, 20]]
        self.assertTrue(mirrored_pairs(boxes, [[30, 0, 50, 20], [80, 0, 100, 20]], 100))
        self.assertFalse(mirrored_pairs(boxes, [[30, 0, 50, 20], [30, 0, 50, 20]], 100))
