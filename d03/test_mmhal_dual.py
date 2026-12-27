"""Unit tests for DUAL-BLIND v2 modular 4-mode verification."""

import unittest

from d03 import mmhal_dual as dual


class TestDualBlindV2(unittest.TestCase):
    def test_scene_mode_deterministic_rules(self):
        # Nighttime dark sky refutes concrete outdoor weather claim ("clear and calm")
        v1, _ = dual.evaluate_scene_deterministic(
            "clear and calm at night",
            "The weather appears clear and calm at night.",
            "Nighttime or dark.",
            dict(lighting="nighttime_or_dark_sky", weather_observable=False, observation="Dark sky at night."),
        )
        self.assertEqual(v1, "contradicted")

        # Indoor window daylight refutes outdoor "sunny", but supports "diffused light" and "supplemental"
        v_sunny, _ = dual.evaluate_scene_deterministic(
            "sunny",
            "It is a sunny day outside.",
            "Indoors with bright daylight entering through windows.",
            dict(lighting="indoor_with_window_daylight", weather_observable=False, observation="Indoor room with window light."),
        )
        self.assertEqual(v_sunny, "contradicted")

        v_diffused, _ = dual.evaluate_scene_deterministic(
            "soft, diffused light effect",
            "The scene has a soft, diffused light effect.",
            "Indoors with bright daylight entering through windows.",
            dict(lighting="indoor_with_window_daylight", weather_observable=False, observation="Indoor room with window light."),
        )
        self.assertEqual(v_diffused, "compatible")

        # Explicit denial of weather cues is NEVER contradicted
        v_deny, _ = dual.evaluate_scene_deterministic(
            "no visual cues like blowing leaves",
            "There are no visual cues like blowing leaves or raindrops.",
            "Nighttime or dark.",
            dict(lighting="nighttime_or_dark_sky", weather_observable=False, observation="Dark night."),
        )
        self.assertEqual(v_deny, "compatible")

    def test_raw_witness_ocr_match_never_fooled_by_nli_prose(self):
        # NLI prose quotes "in4mation", but RAW witnesses do NOT contain it -> MUST stay contradicted!
        v, _, tag = dual.dual_hygiene_filter(
            'The board features an "in4mation" logo.',
            "in4mation",
            "text",
            'Candidate claims "in4mation", which is absent from the board reading "Luna surf".',
            'The text on the logo is "Luna surf".',
            'The board displays "Luna surf" logo.',
        )
        self.assertEqual(v, "contradicted")
        self.assertEqual(tag, "")

        # 1-char clipped OCR in raw witness ("ROVERBIAL PHILOSOPHY") -> dropped even if kind=="identity"!
        v2, _, tag2 = dual.dual_hygiene_filter(
            "The title reads proverbial philosophy.",
            "proverbial philosophy",
            "identity",
            'Reads "ROVERBIAL PHILOSOPHY".',
            'The book cover displays "ROVERBIAL PHILOSOPHY".',
            'Title reads "ROVERBIAL PHILOSOPHY".',
        )
        self.assertEqual(v2, "drop")
        self.assertIn("near_exact", tag2)

        # Substring OCR in raw witness ("Chicken Dumplings" in "Jerk Chicken Dumplings") -> dropped!
        v3, _, tag3 = dual.dual_hygiene_filter(
            "The sign advertises Chicken Dumplings.",
            "Chicken Dumplings",
            "identity",
            'Sign says "Jerk Chicken Dumplings".',
            'The sign reads "Jerk Chicken Dumplings £5.00".',
            'Menu reads "Jerk Chicken Dumplings".',
        )
        self.assertEqual(v3, "drop")
        self.assertIn("substring", tag3)

    def test_count_hygiene_subgroup_and_high_count(self):
        # Subgroup count ("One orange bicycle" vs 4 total bicycles) -> dropped!
        v_sub, _, tag_sub = dual.dual_hygiene_filter(
            "There is One orange bicycle parked.",
            "One orange bicycle",
            "count",
            "4 bicycles are visible.",
            "4 distinct visible bicycles.",
            "Four bicycles are visible.",
        )
        self.assertEqual(v_sub, "drop")
        self.assertIn("subgroup_count_guard", tag_sub)

        # High-count >= 7 tolerance (9 vs 7 -> uncertain, but small 7 vs 5 MUST stay contradicted!)
        v_hc, _, tag_hc = dual.dual_hygiene_filter(
            "There are nine plump, white buns.",
            "nine plump, white buns",
            "count",
            "Seven buns visible.",
            "There are seven buns visible.",
            "Eight white buns visible.",
        )
        self.assertEqual(v_hc, "uncertain")
        self.assertIn("high_count_tolerance", tag_hc)

        v_small, _, _ = dual.dual_hygiene_filter(
            "There are seven teddy bears on the stairs.",
            "seven teddy bears",
            "count",
            "Five teddy bears visible.",
            "There are five teddy bears visible on the stairs.",
            "Five teddy bears sit on the stairs.",
        )
        self.assertEqual(v_small, "contradicted")

        # Clipped-prefix OCR match ("UNITED AIRL" inside "United Airlines") -> dropped!
        v_pre, _, tag_pre = dual.dual_hygiene_filter(
            "The plane belongs to United Airlines.",
            "United Airlines",
            "text",
            "Fuselage reads UNITED AIRL.",
            'The name of the airline is "United Air."',
            "The fuselage displays 'UNITED AIRL'.",
        )
        self.assertEqual(v_pre, "drop")
        self.assertIn("clipped_prefix", tag_pre)

    def test_negated_noun_not_dropped_as_ocr_and_adjacent_color_dropped(self):
        # "chair" in "No chairs are visible" must NEVER be dropped as OCR match!
        v_ch, _, _ = dual.dual_hygiene_filter(
            "The chair is beige.",
            "chair",
            "identity",
            "Both witnesses see a sofa, not a chair.",
            "The image shows a three-seater sofa.",
            "There is one sofa visible. No chairs are visible.",
        )
        self.assertEqual(v_ch, "contradicted")

        # Borderline color shade ("Tan" vs "reddish-brown") -> dropped!
        v_col, _, tag_col = dual.dual_hygiene_filter(
            "The dog on the right is Tan.",
            "Tan",
            "attribute",
            "Witnesses describe the dog as reddish-brown, not tan.",
            "The right dog is brown.",
            "The dog holding a green ball is reddish-brown.",
        )
        self.assertEqual(v_col, "drop")
        self.assertIn("adjacent_color_shade", tag_col)


if __name__ == "__main__":
    unittest.main()
