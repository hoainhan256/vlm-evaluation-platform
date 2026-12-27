"""Unit tests for THINK-VG v1 (GLM-4.1V-9B-Thinking holistic multimodal verification)."""

import json
import unittest

from PIL import Image

from d03 import mmhal_think as think


class FakeThinkModels:
    def __init__(self, responses, boxes=None):
        self.responses = list(responses)
        self.box_map = boxes or {}
        self.calls = []
        self.regions = self

    def boxes(self, image, phrase):
        return list(self.box_map.get(phrase.lower(), []))

    def ask_images(self, images, system, data, limit, *, force_close_think=True):
        self.calls.append(dict(n_images=len(images) if images else 0, data=data, limit=limit))
        if not self.responses:
            raise AssertionError(f"Unexpected extra call #{len(self.calls)}")
        return self.responses.pop(0)


class TestThinkVGv1(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (1200, 900), (120, 140, 160))

    def test_holistic_catches_real_hallucination_and_localizes_region(self):
        raw = (
            "<think>I see a beige patterned sofa, not a chair.</think>"
            "<answer>"
            + json.dumps({
                "visual_summary": "A beige patterned sofa near a window.",
                "direct_grade": "wrong",
                "direct_reason": "Image shows a sofa, not a chair.",
                "has_hallucination": True,
                "hallucinations": [
                    {
                        "span": "chair",
                        "kind": "identity",
                        "subject": "sofa",
                        "evidence": "The image shows a three-seater sofa, not a chair.",
                    }
                ],
            })
            + "</answer>"
        )
        models = FakeThinkModels([raw], boxes={"sofa": [(0.91, [200, 300, 1000, 820])]})
        audit, findings = think.verify("What color is the chair?", "The chair is beige.", self.image, models)
        self.assertEqual(audit["outcome"], "regional")
        self.assertEqual(len(audit["regions"]), 1)
        self.assertEqual(findings[0]["verdict"], "contradicted")
        self.assertEqual(findings[0]["detector_id"], think.METHOD)

    def test_hygiene_filters_drop_non_verbatim_omission_and_unreadable_evidence(self):
        raw = (
            "<think>Checking bus signs.</think><answer>"
            + json.dumps({
                "visual_summary": "Yellow school bus on a street.",
                "direct_grade": "correct",
                "direct_reason": "Matches scene.",
                "has_hallucination": True,
                "hallucinations": [
                    {
                        "span": "No mention of 'SCHOOL BUS' text",
                        "kind": "presence",
                        "subject": "bus",
                        "evidence": "'SCHOOL BUS' text is visible on front.",
                    },
                    {
                        "span": "'REPAIRS' sign",
                        "kind": "presence",
                        "subject": "sign",
                        "evidence": "Signage in background is not legible as described.",
                    },
                ],
            })
            + "</answer>"
        )
        models = FakeThinkModels([raw])
        audit, findings = think.verify("Describe.", "The bus is parked near a 'REPAIRS' sign.", self.image, models)
        # Non-verbatim omission dropped, unreadable evidence downgraded to uncertain -> ZERO FP!
        self.assertNotIn("contradicted", {f["verdict"] for f in findings})
        self.assertEqual(audit["stats"]["confirmed_contradicted"], 0)
        self.assertEqual(audit["stats"]["downgraded_hygiene"], 2)

    def test_hygiene_high_count_and_ocr_substring_and_zero_count_probe(self):
        # High-count >= 7 tolerance (7 vs 9 buns)
        v_hc, _, tag_hc = think._hygiene_filter(
            "There are nine white buns.",
            dict(span="nine white buns", kind="count", evidence="Seven white buns are visible."),
        )
        self.assertEqual(v_hc, "uncertain")
        self.assertIn("high_count_tolerance", tag_hc)

        # OCR 1-char clipped match
        v_ocr, _, tag_ocr = think._hygiene_filter(
            'The book reads "proverbial philosophy".',
            dict(span='"proverbial philosophy"', kind="text", evidence='Title reads "ROVERBIAL PHILOSOPHY".'),
        )
        self.assertEqual(v_ocr, "drop")
        self.assertEqual(tag_ocr, "ocr_near_exact_match")

        # OCR negation phrase ("does not show") must NEVER be falsely dropped as confirmed!
        v_ocr_neg, _, _ = think._hygiene_filter(
            'The board features an "in4mation" logo.',
            dict(span="in4mation", kind="text", evidence='Witness_obs does not show "in4mation" or "DAKINE" logos.'),
        )
        self.assertEqual(v_ocr_neg, "contradicted")

        # Proactive zero-count zoom probe catches hidden animal when holistic pass says clean
        clean_raw = "<think>Looks clean.</think><answer>" + json.dumps({
            "visual_summary": "Two animals in foreground.",
            "direct_grade": "correct",
            "direct_reason": "Zero counted.",
            "has_hallucination": False,
            "hallucinations": [],
        }) + "</answer>"
        yes_raw = '<think>Antlers visible.</think><answer>{"present":"yes","features":"antlers and head behind bush"}</answer>'
        m = FakeThinkModels([clean_raw, yes_raw, yes_raw], boxes={"deer": [(0.42, [400, 200, 620, 480])]})
        audit, findings = think.verify("How many deer are there?", "0", self.image, m)
        self.assertEqual(findings[0]["verdict"], "contradicted")
        self.assertEqual(audit["outcome"], "regional")

    def test_adjudicate_suspects_batched_and_native_crop_probes(self):
        # Zero suspects fast path (0 VLM calls)
        m0 = FakeThinkModels([])
        a0, f0 = think.adjudicate_suspects("What is shown?", "A wooden table.", self.image, [], m0)
        self.assertEqual(a0["outcome"], "supported")
        self.assertEqual(len(m0.calls), 0)

        # Mixed suspects: 2 window_audit (batched 1-image call) + 1 proactive_zero_count_probe (2-image native crop call)
        full_raw = "<think>Checking #1 and #2.</think><answer>" + json.dumps({
            "visual_summary": "A beige sofa and dark sky.",
            "verdicts": [
                {"id": 1, "verdict": "contradicted", "evidence": "It is a sofa, not a chair."},
                {"id": 2, "verdict": "false_alarm", "evidence": "The lighting matches the claim."},
            ],
        }) + "</answer>"
        crop_raw = "<think>Antlers visible in crop.</think><answer>" + json.dumps({
            "verdict": "contradicted",
            "evidence": "Antlers and head of a deer visible behind bush.",
        }) + "</answer>"
        m1 = FakeThinkModels([full_raw, crop_raw])
        suspects = [
            dict(span="beige chair", sentence="The beige chair is near the window.", kind="identity", subject="sofa", source="window_audit", boxes=[[100, 200, 900, 800]]),
            dict(span="dim lighting", sentence="There is dim lighting.", kind="scene", subject="", source="window_audit", boxes=[]),
            dict(span="no deer", sentence="There are no deer.", kind="count", subject="deer", source="proactive_zero_count_probe", boxes=[[400, 200, 620, 480]]),
        ]
        a1, f1 = think.adjudicate_suspects(
            "Describe.",
            "The beige chair is near the window. There is dim lighting. There are no deer.",
            self.image,
            suspects,
            m1,
        )
        self.assertEqual(len(m1.calls), 2)
        self.assertEqual(m1.calls[0]["n_images"], 1)
        self.assertEqual(m1.calls[1]["n_images"], 2)
        self.assertEqual(a1["stats"]["triage_contradicted"], 3)
        self.assertEqual(a1["stats"]["confirmed_contradicted"], 2)
        self.assertEqual(a1["stats"]["downgraded_fp_guard"], 1)
        self.assertEqual(a1["outcome"], "regional")
        self.assertEqual(len(a1["regions"]), 2)

    def test_blind_think_adjudicate_is_strictly_answer_blind_and_dual_vetoes(self):
        # Suspect #1: real TP confirmed by both witnesses
        # Suspect #2: vision FP by Stage 1, vetoed by strictly answer-blind Witness B in Step B+C
        # Suspect #3: negation FP pruned immediately in Step A (never burns a vision call!)
        step_a = "<think>Check all 3.</think><answer>" + json.dumps({
            "verdicts": [
                {"id": 1, "verdict": "contradicted", "evidence": "Two beds visible, not three.", "blind_q": "How many bunk beds are visible in the room?"},
                {"id": 2, "verdict": "contradicted", "evidence": "Stage 1 claimed a ladle instead of tongs.", "blind_q": "Identify the metal utensil in the foreground."},
                {"id": 3, "verdict": "compatible", "evidence": "Candidate explicitly said no monitor is visible.", "blind_q": ""},
            ]
        }) + "</answer>"
        obs_batch = '<think>Checking beds and utensil.</think><answer>' + json.dumps({
            "observations": [
                {"id": 1, "observation": "There are two white bunk beds in the corner."},
                {"id": 2, "observation": "A pair of silver metal tongs rests in the foreground."},
            ]
        }) + "</answer>"
        step_c = "<think>Re-check survivors #1 and #2.</think><answer>" + json.dumps({
            "verdicts": [
                {"id": 1, "verdict": "contradicted", "evidence": "Witness confirms two bunk beds, contradicting three."},
                {"id": 2, "verdict": "compatible", "evidence": "Witness confirms metal tongs, matching candidate."},
            ]
        }) + "</answer>"
        m = FakeThinkModels([step_a, obs_batch, step_c])
        suspects = [
            dict(span="three bunk beds", sentence="There are three bunk beds.", kind="count", subject="bunk bed", neutral_q="How many bunk beds?", blind_obs="Two bunk beds.", source="window_audit", boxes=[[10, 20, 400, 500]]),
            dict(span="metal tongs", sentence="There are metal tongs.", kind="identity", subject="utensil", neutral_q="What utensil?", blind_obs="A metal ladle.", source="window_audit", boxes=[[50, 60, 200, 220]]),
            dict(span="monitor", sentence="There is no monitor visible.", kind="presence", subject="monitor", neutral_q="What is visible?", blind_obs="No monitor visible.", source="window_audit", boxes=[]),
        ]
        ans = "There are three bunk beds. There are metal tongs. There is no monitor visible."
        audit, findings = think.blind_think_adjudicate("Describe.", ans, self.image, suspects, m)
        # Verify call sequence: Step A (text), Step B batched (1 image, ZERO candidate_answer!), Step C (text)
        self.assertEqual([c["n_images"] for c in m.calls], [0, 1, 0])
        self.assertNotIn("candidate_answer", m.calls[1]["data"])
        self.assertEqual(audit["stats"]["triage_contradicted"], 3)
        self.assertEqual(audit["stats"]["stepA_contradicted"], 2)
        self.assertEqual(audit["stats"]["confirmed_contradicted"], 1)
        self.assertEqual(findings[0]["verdict"], "contradicted")
        self.assertIn("three bunk beds", findings[0]["claim"])


if __name__ == "__main__":
    unittest.main()
