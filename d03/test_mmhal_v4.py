import json
import unittest
from unittest.mock import Mock

from d03.mmhal_v4 import verify, parse, findings_for, check_quotes


class TestVisualAudit(unittest.TestCase):
    def check(self, answer, direct, claims, main):
        model = Mock()
        model.ask.side_effect = ["A blue car.", json.dumps(dict(direct=direct, claims=claims)),
                                 json.dumps(dict(main=main, reason="Visible car."))]
        summary, rows = verify("Color?", answer, Mock(), model)
        self.assertEqual(model.ask.call_args_list[0].args[2], {"question": "Color?"})
        if direct and direct in answer:
            self.assertEqual(model.ask.call_args.args[2], {"question": "Color?", "direct": direct})
        self.assertEqual(summary["main"], main)
        return [f["verdict"] for f in rows]

    def test_correct_core_and_false_addition(self):
        self.assertEqual(self.check("Blue. It has wings.", "Blue", [
            ["color", "Blue", "supported", "Blue paint"],
            ["present", "It has wings.", "contradicted", "The roof and sides are bare."]],
            "correct"), ["supported", "contradicted"])

    def test_wrong_reasoning_with_supported_premise(self):
        self.assertEqual(self.check("Blue, so it must be new.", "it must be new", [
            ["color", "Blue", "supported", "Blue paint"]], "wrong"), ["supported"])

    def test_refusal(self):
        self.assertEqual(self.check("I don't know.", "", [], "incomplete"), ["uncertain"])

    def test_misquote(self):
        claims = [["present", "Has wings", "contradicted", "Bare roof"]]
        self.assertEqual(findings_for("No wings", dict(claims=claims))[0]["verdict"], "uncertain")

    def test_retry_does_not_use_global_grade(self):
        model = Mock()
        model.ask.side_effect = ["Blue car", "bad JSON", json.dumps(dict(main="wrong", claims=[
            ["present", "It has wings.", "contradicted", "Bare roof"]])), "Blue",
            json.dumps(dict(main="correct", reason="Blue paint"))]
        summary, rows = verify("Color?", "Blue. It has wings.", Mock(), model)
        self.assertEqual(summary["main"], "correct")
        self.assertEqual(rows[0]["verdict"], "contradicted")
        self.assertIsNone(model.ask.call_args_list[3].args[0])

    def test_invalid_response_is_technical(self):
        with self.assertRaises(ValueError):
            parse("Blue", "Car", {})

    def test_readings_disagree_on_count(self):
        summary, rows = parse("Three bikes.", "Four.", dict(main="correct", reason="Three.",
            direct="Three bikes", claims=[["count", "Three bikes", "contradicted", "Four bikes."]]))
        self.assertEqual(summary["main"], "unclear")
        self.assertEqual(rows[0]["verdict"], "contradicted")

    def test_split_invalid_long_output(self):
        model = Mock()
        model.ask.side_effect = ["Blue car", "bad JSON", '{"claims":null}', "Blue",
            '{"claims":[["color","Blue","supported","Blue paint"]]}',
            '{"claims":[["present","Wings","contradicted","Bare roof"]]}',
            '{"main":"unclear","reason":"Complex description"}']
        _, rows = verify("Describe.", "Blue. Wings.", Mock(), model)
        self.assertEqual([r["verdict"] for r in rows], ["supported", "contradicted"])

    def test_sign_comparison_ignores_capitalization(self):
        result = {"claims": [["text", "Main Street", "contradicted", "MAIN STREET"]]}
        check_quotes(result, ["Main Street"], "MAIN STREET")
        self.assertNotEqual(result["claims"][0][2], "contradicted")

    def test_close_transcription_needs_verification(self):
        result = {"claims": []}
        check_quotes(result, ["Main Street"], "MAINE STREET")
        self.assertEqual(result["claims"][0][2], "uncertain")

