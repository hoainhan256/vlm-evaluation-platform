"""Pure unit tests for d03/mmhal_atom_gemma4.py (no GPU or weight loading required)."""

from __future__ import annotations

import unittest
from PIL import Image

from d03 import mmhal_atom_gemma4 as ag4


class _FakeModels:
    dino = None

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def ask_images(self, images, system, data, limit, **kwargs):
        self.calls.append((len(images or []), data))
        return self.responses.pop(0)


class TestAtomGemma4(unittest.TestCase):
    def test_extract_and_prefilter_suspects(self):
        rec = {
            "audit": {
                "claims_detail": [
                    {
                        "candidate": {
                            "span": "three bunk beds",
                            "sentence": "There are three bunk beds in the room.",
                            "kind": "count",
                            "subject": "bunk bed",
                            "source": "window_audit",
                        },
                        "corroboration": {"blind_obs": "There are two bunk beds."},
                        "boxes": [[10, 10, 100, 100]],
                    },
                    {
                        "candidate": {
                            "span": "might be four chairs",
                            "sentence": "There might be four chairs.",
                            "kind": "count",
                            "subject": "chair",
                        },
                        "corroboration": {"blind_obs": "Two chairs."},
                        "boxes": [],
                    },
                    {
                        "candidate": {
                            "span": "invented non-verbatim text",
                            "sentence": "Not in answer.",
                            "kind": "other",
                            "subject": "",
                        },
                        "corroboration": {"blind_obs": ""},
                        "boxes": [],
                    },
                ]
            }
        }
        ans = "There are three bunk beds in the room. There might be four chairs."
        raw = ag4.extract_stage1_suspects(rec)
        self.assertEqual(len(raw), 3)
        kept, dropped = ag4.prefilter_suspects(ans, raw)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["located_span"], "three bunk beds")
        self.assertEqual(len(dropped), 2)

    def test_classify_probe_type(self):
        self.assertEqual(ag4.classify_probe_type({"source": "proactive_zero_count_probe", "boxes": [[0, 0, 50, 50]]}), "zero_count")
        self.assertEqual(ag4.classify_probe_type({"source": "proactive_inscription_ocr_probe", "boxes": [[0, 0, 50, 50]]}), "ocr")
        self.assertIsNone(ag4.classify_probe_type({"source": "proactive_zero_count_probe", "boxes": []}))
        self.assertIsNone(ag4.classify_probe_type({"source": "window_audit", "boxes": [[0, 0, 50, 50]]}))

    def test_adjudicate_sample_batch_and_mode1(self):
        im = Image.new("RGB", (320, 240), (20, 20, 20))
        anchor_cache = {
            ag4.hashlib.sha256(b"sha1||How many beds?").hexdigest()[:24]: {
                "false_premise": False,
                "direct_visual_answer": "Two white bunk beds.",
                "key_facts": "Two bunk beds indoors at night.",
                "lighting": "indoor_artificial_only",
                "weather_observable": False,
            }
        }
        suspects = [
            {
                "span": "three bunk beds",
                "sentence": "There are three bunk beds.",
                "kind": "count",
                "subject": "bunk bed",
                "source": "window_audit",
                "scanner_obs": "Two bunk beds are visible.",
                "boxes": [[10, 10, 100, 100]],
            },
            {
                "span": "sunny weather outside",
                "sentence": "It looks like sunny weather outside.",
                "kind": "scene",
                "subject": "",
                "source": "window_audit",
                "scanner_obs": "Windowless indoors with artificial light.",
                "boxes": [],
            },
        ]
        fm = _FakeModels([
            '<|channel>thought\nImage clearly shows 2 beds.\n<channel|>{"verdicts":[{"id":1,"verdict":"contradicted","evidence":"Only two bunk beds are visible, not three."}]}'
        ])
        audit, findings = ag4.adjudicate_sample(
            "How many beds?",
            "There are three bunk beds. It looks like sunny weather outside.",
            im,
            suspects,
            fm,
            anchor_cache=anchor_cache,
            image_sha="sha1",
        )
        self.assertEqual(audit["outcome"], "hallucination")
        self.assertEqual(len(findings), 2)
        self.assertEqual({f["kind"] for f in findings}, {"count", "scene"})
        self.assertEqual(audit["stats"]["turn1_cached"], 1)
        self.assertEqual(audit["stats"]["mode1_checks"], 1)
        self.assertEqual(audit["stats"]["batch_checks"], 1)


if __name__ == "__main__":
    unittest.main()
