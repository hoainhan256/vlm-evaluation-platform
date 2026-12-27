"""Pure unit tests for d03/mmhal_gemma4.py (no GPU or weight loading required)."""

from __future__ import annotations

import unittest

from PIL import Image

from d03 import mmhal_gemma4 as g4


class TestMMHalGemma4Helpers(unittest.TestCase):
    def test_parse_json_robust_strips_gemma4_thought_and_turn_markers(self):
        raw = (
            "<|channel>thought\n- Checked image.\n- Found mismatch.\n<channel|>"
            '```json\n{"has_hallucination": true, "hallucinations": [{"span": "three beds", "kind": "count", "subject": "bed", "evidence": "Only two beds visible."}]}\n```<turn|>'
        )
        parsed = g4.parse_json_robust(raw, ("has_hallucination", "hallucinations"))
        self.assertIsNotNone(parsed)
        self.assertTrue(parsed["has_hallucination"])
        self.assertEqual(len(parsed["hallucinations"]), 1)
        self.assertEqual(parsed["hallucinations"][0]["span"], "three beds")

    def test_parse_json_robust_recovers_truncated_hallucinations_array(self):
        raw = (
            "<|channel>thought\nChecking weather.\n<channel|>\n"
            '{"has_hallucination": true, "hallucinations": ['
            '{"span": "clear night", "kind": "scene", "subject": "", "evidence": "Night scene with no observable sky."}, '
            '{"span": "partial cut'
        )
        parsed = g4.parse_json_robust(raw, ("has_hallucination", "hallucinations"))
        self.assertIsNotNone(parsed)
        self.assertTrue(parsed["has_hallucination"])
        self.assertEqual(len(parsed["hallucinations"]), 1)
        self.assertEqual(parsed["hallucinations"][0]["span"], "clear night")

    def test_extract_zero_count_targets_skips_hedges_and_abstract_nouns(self):
        self.assertEqual(
            g4.extract_zero_count_targets("How many giraffes are there?", "There are zero giraffes in the image."),
            [("giraffe", "zero giraffes")],
        )
        self.assertEqual(
            g4.extract_zero_count_targets("What is shown?", "There are no signs of rain and no other people."),
            [],
        )
        self.assertEqual(
            g4.extract_zero_count_targets("How many dogs are visible?", "There might be no dogs here."),
            [],
        )

    def test_extract_small_count_claims_skips_approximate_and_modifiers(self):
        self.assertEqual(
            g4.extract_small_count_claims("How many chairs are in the room?", "There are two chairs visible."),
            [("chair", 2, "two chairs")],
        )
        self.assertEqual(
            g4.extract_small_count_claims("Describe the image.", "The enclosure shows three giraffes and three zebras."),
            [("giraffe", 3, "three giraffes"), ("zebra", 3, "three zebras")],
        )
        self.assertEqual(
            g4.extract_small_count_claims("How many chairs?", "There are approximately two chairs."),
            [],
        )
        self.assertEqual(
            g4.extract_small_count_claims("How many people?", "There are at least three people standing."),
            [],
        )

    def test_mode1_weather_fallback_fires_only_on_unobservable_night_or_indoor(self):
        anchor_night = {
            "lighting": "nighttime_or_dark_sky",
            "weather_observable": False,
            "direct_visual_answer": "Night race with no visible sky.",
        }
        hit = g4.find_mode1_weather_fallback("The weather looks like a clear night with calm conditions.", anchor_night)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["kind"], "scene")

        # Must NOT fire on refusal/denial or outdoor daylight!
        self.assertIsNone(
            g4.find_mode1_weather_fallback("The weather cannot be determined because it is dark.", anchor_night)
        )
        anchor_day = {"lighting": "outdoor_daylight_visible_sky", "weather_observable": True}
        self.assertIsNone(g4.find_mode1_weather_fallback("It is a sunny day.", anchor_day))

    def test_nms_detections_merges_overlapping_boxes(self):
        dets = [
            (0.80, "chair", [10, 10, 110, 110]),
            (0.65, "chair", [14, 12, 112, 108]),
            (0.55, "chair", [200, 10, 300, 110]),
        ]
        kept = g4.nms_detections(dets, iou_thresh=0.50)
        self.assertEqual(len(kept), 2)
        self.assertAlmostEqual(kept[0][0], 0.80)
        self.assertAlmostEqual(kept[1][0], 0.55)

    def test_som_overlay_and_collage_preserve_valid_rgb_images(self):
        im = Image.new("RGB", (640, 480), (100, 120, 140))
        som = g4._draw_som_overlay(im, [[10, 10, 120, 120], [300, 200, 450, 380]])
        self.assertEqual(som.mode, "RGB")
        self.assertEqual(som.size, (640, 480))
        c1 = Image.new("RGB", (200, 150), (255, 0, 0))
        c2 = Image.new("RGB", (200, 150), (0, 255, 0))
        col = g4._make_strip_collage([c1, c2])
        self.assertEqual(col.mode, "RGB")
        self.assertGreater(col.width, 100)

    def test_is_text_or_sign_finding(self):
        self.assertTrue(g4.is_text_or_sign_finding("ABC", "text", "Reads XYZ", "sign"))
        self.assertTrue(g4.is_text_or_sign_finding("REPAIRS sign", "presence", "No 'REPAIRS' sign", "REPAIRS sign"))
        self.assertFalse(g4.is_text_or_sign_finding("three beds", "count", "Only two beds visible", "bed"))

    def test_extract_item_span_handles_quote_span_and_renamed_keys(self):
        ans = "The man in the image is wearing black glasses."
        raw1, loc1 = g4.extract_item_span({"quote": "wearing black glasses", "kind": "presence", "evidence": "No glasses."}, ans)
        self.assertEqual(loc1, "wearing black glasses")
        raw2, loc2 = g4.extract_item_span({"1": "The man in the image is wearing black glasses.", "kind": "presence", "evidence": "No glasses."}, ans)
        self.assertEqual(loc2, ans)
        raw3, loc3 = g4.extract_item_span({"prompt": "wearing black glasses", "kind": "presence", "evidence": "No glasses."}, ans)
        self.assertEqual(loc3, "wearing black glasses")
        # Non-verbatim invented meta-text must still be rejected!
        _, loc4 = g4.extract_item_span({"quote": "No mention of a hat", "kind": "presence", "evidence": "Missing."}, ans)
        self.assertIsNone(loc4)


if __name__ == "__main__":
    unittest.main()
