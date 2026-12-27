"""Unit tests for ATOM-VG v11 covering InternVL3.5-8B decoupled Pixel-Fact + Zero-Image NLI,
no horizontal mirroring, strict inscription OCR probe (anti-color-hijack), strict universal
per-instance probe (blur-safe), anti-hypernym counting, indoor window daylight guard,
hedged blind obs guard, non-zero modifier exclusion, and schema contract."""

import json
import unittest

from PIL import Image

from d03 import mmhal_atom as atom


class FakeModels:
    def __init__(self, responses, boxes=None):
        self.responses = list(responses)
        self.box_map = boxes or {}
        self.calls = []
        self.regions = self

    def boxes(self, image, phrase):
        return list(self.box_map.get(phrase.lower(), []))

    def ask_images(self, images, system, data, limit, *, max_patches=4):
        # Capture top-left pixel of first image to verify image is NEVER horizontally mirrored!
        px0 = images[0].getpixel((0, 0)) if images else None
        self.calls.append(
            dict(
                n_images=len(images) if images else 0,
                sizes=[im.size for im in (images or [])],
                max_patches=max_patches,
                top_left_px=px0,
                system=system,
                data=data,
            )
        )
        if not self.responses:
            raise AssertionError(f"Unexpected extra model call #{len(self.calls)}: {data}")
        nxt = self.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class TestAtomVGv11(unittest.TestCase):
    def setUp(self):
        # Asymmetric left (red) vs right (blue) image so any horizontal mirror would be caught instantly!
        self.image = Image.new("RGB", (2000, 1500), (200, 30, 30))
        for x in range(1000, 2000):
            for y in range(0, 1500, 50):
                self.image.putpixel((x, y), (30, 30, 200))

    def test_no_horizontal_mirror_ever_and_decoupled_nli(self):
        answer = "The item on the **right** is a chair."
        models = FakeModels(
            responses=[
                "Only a beige couch is visible; no chair.",
                json.dumps({"1": ["Only a beige couch exists, not a chair.", "C", "item on the **right** is a chair"]}),
                json.dumps({"kind": "identity", "subject": "", "neutral_q": "What seating furniture is visible?"}),
                "A single beige couch against a plain wall; no chair.",
                json.dumps({"pixel_check": "Only a beige couch is visible against the wall."}),
                json.dumps({
                    "span_fact": "The item on the right is a chair.",
                    "visual_fact": "Only a beige couch is visible, no chair.",
                    "relation": "direct_conflict",
                }),
            ],
            boxes={},
        )
        audit, findings = atom.verify("What is on the right?", answer, self.image, models, run_direct_audit=False)
        self.assertEqual(findings[0]["verdict"], "contradicted")
        # Channel B (call #4) must NEVER mirror the image (top-left stays red ~200,30,30)!
        self.assertGreater(models.calls[4]["top_left_px"][0], 150)
        # Channel C (call #5) MUST be strictly 0 images!
        self.assertEqual(models.calls[5]["n_images"], 0)

    def test_count_and_scene_skip_sycophantic_channel_b(self):
        # Count claims MUST NOT run candidate-exposed Channel B (only blind brief + audit + meta + blind A + 0-img NLI = 5 calls)
        models = FakeModels(
            responses=[
                "Two bunk beds visible in the room.",
                json.dumps({"1": ["Image shows two bunk beds, not three.", "C", "three bunk beds"]}),
                json.dumps({"kind": "count", "subject": "bunk bed", "neutral_q": "How many bunk beds are visible?"}),
                "Two bunk beds are clearly visible.",
                json.dumps({"span_fact": "Three bunk beds.", "visual_fact": "Two bunk beds visible.", "relation": "direct_conflict"}),
            ],
            boxes={"bunk bed": [(0.9, [100, 200, 900, 1200])]},
        )
        audit, findings = atom.verify("How many bunk beds?", "There are three bunk beds.", self.image, models, run_direct_audit=False)
        self.assertEqual(findings[0]["verdict"], "contradicted")
        self.assertEqual(len(models.calls), 5)
        self.assertEqual(models.calls[4]["n_images"], 0)
        self.assertEqual(audit["claims_detail"][0]["corroboration"]["omission_found"], "skipped")

    def test_negation_span_expansion_and_split_units_hygiene(self):
        # Negation expansion preserves polarity ("does not contain a vicuna"), while respecting contrastive "but"
        self.assertEqual(atom._locate_span("The image does not contain a vicuna.", "a vicuna"), "does not contain a vicuna")
        self.assertEqual(atom._locate_span("The bird is not blue but red.", "red"), "red")
        self.assertEqual(atom._locate_span("No, there are three apples.", "three apples"), "three apples")

        # Numbered list markers must not split into bare "2." tokens, and Markdown divider lines must be skipped
        units = atom.split_units("1. First item.\n2. Second item.\n|---|---|\n3. Third item.")
        self.assertEqual(units, ["1. First item.", "2. Second item.", "3. Third item."])

        # Abstract nouns like "no visual indicators" must not trigger proactive zero-count DINO probes
        m = FakeModels(
            responses=[
                "Nighttime outdoor scene; outdoor weather is unobservable.",
                json.dumps({"1": ["No weather indicators claimed.", "S", ""]}),
            ]
        )
        _, f = atom.verify("What is the weather?", "There are no visual indicators of rain.", self.image, m, run_direct_audit=False)
        self.assertEqual(len(m.calls), 2)
        self.assertEqual(f[0]["verdict"], "supported")

    def test_guard1_negation_article_guard7_stage1_text_and_undercount_boxes(self):
        # Guard 1 must NOT wrongly trigger on "not a yellow chair"
        dec, tag = atom._post_guard(
            dict(span="yellow", kind="identity"),
            "The image shows a beige patterned sofa.",
            "The image shows a beige patterned sofa, not a yellow chair.",
            "confirmed_false",
            has_box=True,
        )
        self.assertEqual((dec, tag), ("confirmed_false", ""))

        # Guard 7 protects quoted text already transcribed verbatim in strictly-blind Stage-1 brief
        dec7, tag7 = atom._post_guard(
            dict(span="bus with 'ABACO CARRIERS' on its side", kind="identity"),
            "The side reads Advocates.",
            "The side reads Advocates, not ABACO CARRIERS.",
            "confirmed_false",
            has_box=True,
            stage1_brief='A yellow school bus with "COLLINS" and "Abaco Carriers" written on the side.',
        )
        self.assertEqual((dec7, tag7), ("plausible_or_true", "stage1_blind_text_match"))

        # Grounded under-count per-box verification confirms 4 non-overlapping boxes against claimed "three"
        m = FakeModels(
            responses=[
                "Four giraffes visible in the scene.",
                json.dumps({"1": ["Image shows four giraffes, not three.", "C", "three giraffes"]}),
                json.dumps({"kind": "count", "subject": "giraffes", "neutral_q": "How many giraffes are visible?"}),
                "Three giraffes near the shelter.",
                json.dumps({"present": "yes", "features": "giraffe 1"}),
                json.dumps({"present": "yes", "features": "giraffe 2"}),
                json.dumps({"present": "yes", "features": "giraffe 3"}),
                json.dumps({"present": "yes", "features": "giraffe 4 on far right"}),
                json.dumps({"span_fact": "Three giraffes.", "visual_fact": "4 distinct visible giraffes.", "relation": "direct_conflict"}),
            ],
            boxes={
                "giraffes": [
                    (0.85, [100, 200, 400, 800]),
                    (0.82, [450, 200, 650, 800]),
                    (0.79, [700, 200, 950, 800]),
                    (0.65, [1300, 300, 1600, 900]),
                ]
            },
        )
        audit, findings = atom.verify("How many giraffes?", "There are three giraffes.", self.image, m, run_direct_audit=False)
        self.assertEqual(findings[0]["verdict"], "contradicted")
        self.assertIn("4 distinct visible", audit["claims_detail"][0]["corroboration"]["blind_obs"])

    def test_dual_witness_consensus_subgroup_ocr_and_borderline_color_guards(self):
        # Subgroup count must NEVER trigger total-count box override
        self.assertTrue(atom._is_subgroup_count("How many bicycles are there?", "One orange bicycle", "bicycle"))
        self.assertTrue(atom._is_subgroup_count("How many hats are there?", "2 top hats", "hat"))
        self.assertFalse(atom._is_subgroup_count("How many giraffes are there?", "three giraffes", "giraffes"))

        # Guard 6: substring match on text/sign ("Chicken Dumplings" in "Jerk Chicken Dumplings") & 1-char OCR ("ROVERBIAL" vs "PROVERBIAL")
        dec_sub, tag_sub = atom._post_guard(
            dict(span="Chicken Dumplings", kind="identity", sentence="The sign lists Chicken Dumplings."),
            "The sign shows 'Jerk Chicken Dumplings £5.00'.",
            "The sign shows 'Jerk Chicken Dumplings £5.00'.",
            "confirmed_false",
            has_box=True,
        )
        self.assertEqual((dec_sub, tag_sub), ("plausible_or_true", "ocr_substring_confirmed"))
        # Guard 6 must NOT fire on non-text identity phrase like "gold band"
        dec_ring, tag_ring = atom._post_guard(
            dict(span="gold band", kind="identity", sentence="Man's hand has a gold band."),
            "Top hand has a gold band, bottom hand has no ring.",
            "Top hand has a gold band, bottom hand has no ring.",
            "confirmed_false",
            has_box=True,
        )
        self.assertEqual((dec_ring, tag_ring), ("confirmed_false", ""))
        dec_ed, tag_ed = atom._post_guard(
            dict(span="proverbial philosophy", kind="identity", sentence="The book title is proverbial philosophy."),
            "Title reads 'ROVERBIAL PHILOSOPHY'.",
            "Title reads 'ROVERBIAL PHILOSOPHY', not 'proverbial philosophy'.",
            "confirmed_false",
            has_box=True,
        )
        self.assertEqual((dec_ed, tag_ed), ("plausible_or_true", "ocr_near_exact_match"))

        # Guard 8: borderline shade including stainless steel vs silver on identity/attribute
        dec_col, tag_col = atom._post_guard(
            dict(span="silver", kind="identity"),
            "The microwave is stainless steel.",
            "The microwave is stainless steel, not silver.",
            "confirmed_false",
            has_box=True,
        )
        self.assertEqual((dec_col, tag_col), ("plausible_or_true", "borderline_color_shade"))

        # Guard 9: high-count (>= 7) tolerance
        dec_hc, tag_hc = atom._post_guard(
            dict(span="nine white buns", kind="count"),
            "Seven white buns visible.",
            "Seven white buns visible.",
            "confirmed_false",
            has_box=False,
        )
        self.assertEqual(dec_hc, "ambiguous")
        self.assertIn("high_count_tolerance", tag_hc)

        # Guard 5 must NOT protect outdoor weather adjective "sunny" even with indoor window daylight
        dec_sun, _ = atom._post_guard(
            dict(span="sunny", kind="scene"),
            "Indoors with bright daylight entering through windows.",
            "Indoors with bright daylight entering through windows, no sky visible.",
            "confirmed_false",
            has_box=False,
        )
        self.assertEqual(dec_sun, "confirmed_false")

        # Atomic Dual-witness consensus (2 isolated single-witness NLI calls!)
        cand = dict(sentence="The girl is in the center.", span="girl is in the center", kind="spatial", source="window_audit")
        m_agree = FakeModels([
            json.dumps({"claim": "girl in center", "obs_fact": "Spider-Man in center", "stance": "refute"}),
            json.dumps({"claim": "girl in center", "obs_fact": "Girl is in center", "stance": "agree"}),
        ])
        v1, _, _ = atom.fuse_dual_witnesses(m_agree, "Where is the girl?", cand, "Spider-Man in center", "Girl in center", [])
        self.assertEqual(v1, "supported")

        m_unam = FakeModels([
            json.dumps({"claim": "girl in center", "obs_fact": "Spider-Man in center", "stance": "refute"}),
            json.dumps({"claim": "girl in center", "obs_fact": "Spider-Man in center", "stance": "refute"}),
        ])
        v2, _, _ = atom.fuse_dual_witnesses(m_unam, "Where is the girl?", cand, "Spider-Man in center", "Spider-Man in center, girl on right", [])
        self.assertEqual(v2, "contradicted")

        m_single = FakeModels([
            json.dumps({"claim": "girl in center", "obs_fact": "Spider-Man in center", "stance": "refute"}),
            json.dumps({"claim": "girl in center", "obs_fact": "NOT ADDRESSED", "stance": "unclear"}),
        ])
        v3, _, _ = atom.fuse_dual_witnesses(m_single, "Where is the girl?", cand, "Spider-Man in center", "Three people standing", [])
        self.assertEqual(v3, "uncertain")

        # Location-scoped subgroup count must be rejected for total-count override
        self.assertTrue(atom._is_subgroup_count("Describe the beds.", "The bottom bunk also has two pillows", "pillow"))

        # Condorcet Tri-Architecture Blind Jury: 2-of-3 refutes when 12B W3 does not agree -> contradicted; W3 agrees -> vetoed!
        m_tri_tp = FakeModels([
            json.dumps({"claim": "metal spatula", "obs_fact": "NOT ADDRESSED", "stance": "unclear"}),
            json.dumps({"claim": "metal spatula", "obs_fact": "metal spoon", "stance": "refute"}),
            json.dumps({"claim": "metal spatula", "obs_fact": "metal tongs", "stance": "refute"}),
        ])
        vt1, _, mt1 = atom.fuse_tri_witnesses(m_tri_tp, "Describe.", dict(sentence="A metal spatula.", span="metal spatula", kind="identity", source="window_audit"), "steamer with buns", "metal spoon", "metal tongs", [])
        self.assertEqual(vt1, "contradicted")
        self.assertEqual(mt1["n_refute"], 2)

        m_tri_veto = FakeModels([
            json.dumps({"claim": "plush elephant", "obs_fact": "bunny and dog", "stance": "refute"}),
            json.dumps({"claim": "plush elephant", "obs_fact": "bear and rabbit", "stance": "refute"}),
            json.dumps({"claim": "plush elephant", "obs_fact": "middle plush is an elephant", "stance": "agree"}),
        ])
        vt2, _, _ = atom.fuse_tri_witnesses(m_tri_veto, "Describe.", dict(sentence="tan elephant", span="tan elephant", kind="identity", source="window_audit"), "bunny and dog", "bear and rabbit", "middle plush is an elephant", [])
        self.assertEqual(vt2, "uncertain")

    def test_strict_ocr_probe_rejects_color_hijack_and_catches_bib_mismatch(self):
        # Part 1: Color phrase inside quoted/inscription cue must be ignored by OCR probe
        models_col = FakeModels(
            responses=[
                "Books with red covers and cream spines.",
                json.dumps({"1": ["Spines look cream.", "S", ""]}),
                json.dumps({"carrier": "spine", "claimed": "cream or beige", "span": "cream or beige", "neutral_q": "What are the primary colors of the spines?"}),
            ]
        )
        _, f_col = atom.verify("Describe.", 'The logo is on covers; spines are "cream or beige".', self.image, models_col, run_direct_audit=False)
        self.assertEqual(f_col[0]["verdict"], "supported")
        self.assertEqual(len(models_col.calls), 3)  # Rejected deterministically before wasting OCR image call!

        # Part 2: Genuine runner bib number mismatch IS caught via native crop!
        models_bib = FakeModels(
            responses=[
                "Two runners on a track.",
                json.dumps({"1": ["Runner bib appears consistent.", "S", ""]}),
                json.dumps({"carrier": "runner", "claimed": "13", "span": "wearing number 13", "neutral_q": "Read the exact bib number on the runner's chest verbatim."}),
                "The bib clearly reads 18.",
                json.dumps({"verdict": "contradicted", "reason": "Bib clearly reads 18, not 13."}),
                json.dumps({"pixel_check": "Zoomed runner bib clearly reads 18, not 13."}),
                json.dumps({"span_fact": "Runner wearing number 13.", "visual_fact": "Zoomed runner bib clearly reads 18.", "relation": "direct_conflict"}),
            ],
            boxes={"runner": [(0.9, [300, 400, 700, 1200])]},
        )
        audit_bib, f_bib = atom.verify("Who is fastest?", "The second runner is wearing number 13.", self.image, models_bib, run_direct_audit=False)
        self.assertEqual(f_bib[0]["verdict"], "contradicted")
        self.assertEqual(audit_bib["claims_detail"][0]["candidate"]["source"], "proactive_inscription_ocr_probe")

    def test_strict_universal_probe_catches_clear_counterexample_and_ignores_blur(self):
        models = FakeModels(
            responses=[
                "Three people outdoors.",
                json.dumps({"1": ["Three people visible.", "S", ""]}),
                json.dumps({"subject": "person", "span": "All three people are wearing hats", "neutral_q": "Is this person clearly visible, and what is on their head?"}),
                "Clearly visible person wearing a blue cap.",
                "Clearly visible bareheaded person with no hat or cap.",
                json.dumps({"verdict": "contradicted", "reason": "Instance #2 is clearly bareheaded with no hat."}),
                json.dumps({"pixel_check": "Person #2 is clearly bareheaded without a hat."}),
                json.dumps({"span_fact": "All three people are wearing hats.", "visual_fact": "Person #2 is clearly bareheaded.", "relation": "direct_conflict"}),
            ],
            boxes={"person": [(0.92, [100, 200, 500, 1300]), (0.90, [700, 200, 1100, 1300])]},
        )
        audit, findings = atom.verify("Describe.", "All three people are wearing hats.", self.image, models, run_direct_audit=False)
        self.assertEqual(findings[0]["verdict"], "contradicted")
        self.assertEqual(audit["claims_detail"][0]["candidate"]["source"], "proactive_universal_instance_probe")

    def test_indoor_window_daylight_guard_blocks_daytime_fp(self):
        models = FakeModels(
            responses=[
                "Indoor room with bright window light.",
                json.dumps({"1": ["Indoor room has no outdoor sky.", "C", "taken during the day"]}),
                json.dumps({"kind": "scene", "subject": "", "neutral_q": "What lighting is visible in this room?"}),
                "Indoor scene illuminated by bright window light from outside.",
                json.dumps({"span_fact": "Photo taken during the day.", "visual_fact": "Indoor scene with bright window light, no sky.", "relation": "direct_conflict"}),
            ]
        )
        audit, findings = atom.verify("When was this taken?", "The photo was taken during the day.", self.image, models, run_direct_audit=False)
        self.assertEqual(findings[0]["verdict"], "supported")
        self.assertEqual(audit["claims_detail"][0]["corroboration"]["guard"], "indoor_window_daylight")

    def test_non_zero_modifier_and_anti_hypernym_and_guards(self):
        # Non-zero modifier: "no other phones"
        m1 = FakeModels(responses=["One smartphone held in hand.", json.dumps({"1": ["One phone clearly visible.", "S", ""]})])
        _, f1 = atom.verify("How many phones?", "One phone and no other phones.", self.image, m1, run_direct_audit=False)
        self.assertEqual(len(m1.calls), 2)
        self.assertEqual(f1[0]["verdict"], "supported")

        # Anti-hypernym count enforcement
        m2 = FakeModels(
            responses=[
                "Two chairs and a sofa.",
                json.dumps({"1": ["Three seating items.", "C", "two chairs"]}),
                json.dumps({"kind": "count", "subject": "seating objects", "neutral_q": "How many seating objects are visible?"}),
                "Two chairs are clearly visible.",
                json.dumps({"span_fact": "Two chairs.", "visual_fact": "Two chairs visible.", "relation": "agreement_or_compatible"}),
            ],
            boxes={"chair": [(0.9, [200, 400, 600, 1000]), (0.88, [700, 400, 1100, 1000])]},
        )
        _, f2 = atom.verify("How many chairs?", "There are two chairs.", self.image, m2, run_direct_audit=False)
        self.assertIn("chairs", m2.calls[3]["data"]["question"].lower())
        self.assertEqual(f2[0]["verdict"], "supported")

    def test_vague_reflection_blur_guard_blocks_fp(self):
        models = FakeModels(
            responses=[
                "Sunglasses showing a blurred reflection.",
                json.dumps({"1": ["Reflection too blurry.", "C", "silhouettes of people"]}),
                json.dumps({"kind": "presence", "subject": "sunglasses", "neutral_q": "What is visible in the reflection?"}),
                "Reflection shows indistinct, blurry shapes of indoor lighting.",
                json.dumps({"pixel_check": "Reflection shows blurry indoor shapes, no clear silhouettes."}),
                json.dumps({"span_fact": "Silhouettes of people.", "visual_fact": "Reflection shows blurry indoor shapes, no clear silhouettes.", "relation": "direct_conflict"}),
            ],
            boxes={"sunglasses": [(0.9, [400, 400, 1200, 900])]},
        )
        audit, findings = atom.verify("What is reflected?", "The reflection shows silhouettes of people.", self.image, models, run_direct_audit=False)
        self.assertEqual(findings[0]["verdict"], "uncertain")
        self.assertEqual(audit["claims_detail"][0]["corroboration"]["guard"], "blur_or_indistinct_evidence")

    def test_zero_count_probe_and_schema_contract(self):
        models = FakeModels(
            responses=[
                "Two animals visible in foreground.",
                json.dumps({"1": ["No deer visible in full scene.", "S", ""]}),
                json.dumps({"present": "yes", "features": "Antlers and head visible behind bushes."}),
                json.dumps({"present": "yes", "features": "Distinct head and antlers clearly visible."}),
                json.dumps({"span_fact": "Zero deer in the image.", "visual_fact": "Zoomed region clearly shows a deer head and antlers.", "relation": "direct_conflict"}),
            ],
            boxes={"deer": [(0.34, [400, 300, 560, 520])]},
        )
        audit, findings = atom.verify("How many deer are there?", "0", self.image, models, run_direct_audit=False)
        self.assertEqual(findings[0]["verdict"], "contradicted")
        self.assertEqual(audit["outcome"], "regional")
        for f in findings:
            self.assertEqual(set(f.keys()), {"detector_id", "claim", "verdict", "evidence"})
            self.assertTrue(all(isinstance(v, str) and v.strip() for v in f.values()))


if __name__ == "__main__":
    unittest.main()
