"""Unit tests for d03/mmhal_jury.py (Short-Circuit Cross-Family 2-of-3 Majority Detector)."""

from __future__ import annotations

import unittest
from PIL import Image

from d03 import mmhal_atom as atom
from d03 import mmhal_jury as jury


def _mk_img() -> Image.Image:
    return Image.new("RGB", (640, 480), color=(200, 200, 200))


def _contrad(det: str, claim: str, ev: str, boxes: list[list[int]] | None = None):
    f = dict(detector_id=det, claim=claim, verdict="contradicted", evidence=ev)
    if boxes:
        f["boxes"] = boxes
    regions = [dict(claim=claim, boxes=boxes, conflict=True, evidence=ev)] if boxes else []
    audit = dict(
        method=det,
        direct="direct ans",
        main="wrong",
        reason=ev,
        observation="blind obs",
        outcome="regional" if regions else "warning",
        regions=regions,
        size=[640, 480],
    )
    return audit, [f]


def _clean(det: str, obs: str = "blind obs"):
    audit = dict(
        method=det,
        direct="direct ans",
        main="correct",
        reason="matches",
        observation=obs,
        outcome="supported",
        regions=[],
        size=[640, 480],
    )
    findings = [dict(detector_id=det, claim="[other] direct ans", verdict="supported", evidence="supported")]
    return audit, findings


class TestMMHalJury(unittest.TestCase):
    def test_short_circuit_agree_clean_skips_gemma4(self):
        calls: list[str] = []
        mgr = jury.Models(
            v10_factory=lambda: calls.append("load:v10") or "m10",
            internvl_factory=lambda: calls.append("load:iv") or "miv",
            gemma4_factory=lambda: calls.append("load:g4") or "mg4",
            v10_verify=lambda q, a, img, m: _clean("mmhal-visual-v10"),
            internvl_verify=lambda q, a, img, m: _clean("mmhal-atom-v17"),
            gemma4_verify=lambda q, a, img, m: self.fail("Gemma-4 must NOT be invoked when Stage 1 agrees clean"),
        )
        audit, findings = jury.verify("Q?", "A.", _mk_img(), mgr)
        self.assertEqual(audit["method"], jury.METHOD)
        self.assertEqual(audit["jury"]["route"], "agree_clean")
        self.assertFalse(audit["jury"]["gemma4_invoked"])
        self.assertFalse(any(f["verdict"] == "contradicted" for f in findings))
        self.assertEqual(calls, ["load:v10", "load:iv"])

    def test_short_circuit_agree_flag_skips_gemma4_and_merges_boxes(self):
        mgr = jury.Models(
            v10_factory=lambda: "m10",
            internvl_factory=lambda: "miv",
            gemma4_factory=lambda: self.fail("Gemma-4 must NOT be loaded on agree_flag"),
            v10_verify=lambda q, a, img, m: _contrad("mmhal-visual-v10", "[count] three cats", "Only two cats", [[10, 10, 100, 100]]),
            internvl_verify=lambda q, a, img, m: _contrad("mmhal-atom-v17", "[count] three cats", "2 cats visible", [[120, 10, 220, 100]]),
            gemma4_verify=lambda q, a, img, m: self.fail("Gemma-4 must NOT be invoked on agree_flag"),
        )
        audit, findings = jury.verify("How many cats?", "Three cats.", _mk_img(), mgr)
        self.assertEqual(audit["jury"]["route"], "agree_flag")
        self.assertFalse(audit["jury"]["gemma4_invoked"])
        self.assertEqual(audit["outcome"], "regional")
        self.assertEqual(len(audit["regions"]), 2)
        contrad = [f for f in findings if f["verdict"] == "contradicted"]
        self.assertEqual(len(contrad), 1)  # deduplicated same span with merged evidence
        self.assertEqual(contrad[0]["detector_id"], jury.METHOD)
        self.assertIn("Qwen3-VL+DINO", contrad[0]["evidence"])
        self.assertIn("InternVL3.5+DINO", contrad[0]["evidence"])

    def test_tie_break_flag_invokes_gemma4_and_confirms(self):
        mgr = jury.Models(
            v10_factory=lambda: "m10",
            internvl_factory=lambda: "miv",
            gemma4_factory=lambda: "mg4",
            v10_verify=lambda q, a, img, m: _clean("mmhal-visual-v10"),
            internvl_verify=lambda q, a, img, m: _contrad("mmhal-atom-v17", "[identity] holding a fork", "Holding a wooden spoon"),
            gemma4_verify=lambda q, a, img, m: _contrad("mmhal-gemma4-vg-v1", "[identity] fork", "It is a spoon, not a fork", [[50, 50, 200, 200]]),
        )
        audit, findings = jury.verify("What utensil?", "A fork.", _mk_img(), mgr)
        self.assertEqual(audit["jury"]["route"], "tie_break_flag")
        self.assertTrue(audit["jury"]["gemma4_invoked"])
        self.assertEqual(audit["jury"]["agreeing_voters"], ["internvl35", "gemma4_12b"])
        self.assertEqual(audit["outcome"], "regional")
        self.assertEqual(len(audit["regions"]), 1)
        self.assertTrue(any(f["verdict"] == "contradicted" for f in findings))

    def test_tie_break_clean_overrules_single_dissent_transparently(self):
        mgr = jury.Models(
            v10_factory=lambda: "m10",
            internvl_factory=lambda: "miv",
            gemma4_factory=lambda: "mg4",
            v10_verify=lambda q, a, img, m: _clean("mmhal-visual-v10"),
            internvl_verify=lambda q, a, img, m: _contrad("mmhal-atom-v17", "[attribute] bright red", "Looks orange"),
            gemma4_verify=lambda q, a, img, m: _clean("mmhal-gemma4-vg-v1", obs="Reddish-orange painted surface"),
        )
        audit, findings = jury.verify("What color?", "Bright red.", _mk_img(), mgr)
        self.assertEqual(audit["jury"]["route"], "tie_break_clean")
        self.assertTrue(audit["jury"]["gemma4_invoked"])
        self.assertFalse(audit["jury"]["final_flag"])
        self.assertEqual(audit["binary_verdict"], "not_hallucinated")
        self.assertFalse(any(f["verdict"] == "contradicted" for f in findings))
        self.assertEqual(findings[0]["verdict"], "supported")
        self.assertIn("1/3 giám khảo từng cảnh báo", findings[0]["evidence"])
        self.assertIn("dissent_note", audit["jury"])
        self.assertEqual(audit["outcome"], "supported")
        self.assertEqual(audit["observation"], "Reddish-orange painted surface")

    def test_tie_break_api_error_is_never_swallowed_as_clean(self):
        from d03 import mmhal_api as api_det

        def boom(*_args, **_kwargs):
            raise api_det.APIRequestError("API lỗi HTTP 404 (gemini-2.5-flash)", status=404)

        mgr = jury.Models(
            tiebreaker="api",
            api_config={"provider": "gemini", "model": "gemini-2.5-flash"},
            v10_factory=lambda: "m10",
            internvl_factory=lambda: "miv",
            gemma4_factory=lambda: "mapi",
            v10_verify=lambda q, a, img, m: _clean("mmhal-visual-v10"),
            internvl_verify=lambda q, a, img, m: _contrad("mmhal-atom-v17", "[count] 5 dogs", "Only 2 dogs"),
            gemma4_verify=boom,
        )
        audit, findings = jury.verify("How many?", "5 dogs.", _mk_img(), mgr)
        self.assertEqual(audit["jury"]["route"], "tie_break_error")
        self.assertIsNone(audit["jury"]["final_flag"])
        self.assertEqual(audit["binary_verdict"], "error")
        self.assertEqual(audit["outcome"], "error")
        self.assertEqual(findings, [])
        self.assertTrue(any("HTTP 404" in err for err in audit["errors"]))

    def test_gemini_frozen_model_auto_falls_back_to_equivalent_flash_tier(self):
        import json
        from d03 import mmhal_api as api_det

        seen_models: list[str] = []

        def fake_get(url, headers, timeout):
            return 200, json.dumps({
                "data": [
                    {"id": "models/gemini-2.5-pro"},
                    {"id": "models/gemini-2.5-flash"},
                    {"id": "models/gemini-2.5-flash-lite"},
                    {"id": "models/gemini-3.5-flash-lite"},
                    {"id": "models/text-embedding-004"},
                ]
            })

        def fake_post(url, headers, payload, timeout):
            model = payload["model"]
            seen_models.append(model)
            if model == "gemini-2.5-flash":
                return 404, '{"error":{"code":404,"message":"This model models/gemini-2.5-flash is no longer available to new users."}}'
            return 200, json.dumps({
                "choices": [{"message": {"content": '{"main":"correct","reason":"ok","hallucinations":[]}'}}]
            })

        client = api_det.Models(
            provider="gemini",
            model="gemini-2.5-flash",
            api_key="test-key",
            load_dino=False,
            http_post=fake_post,
            http_get=fake_get,
        )
        out1 = client.chat("sys", {"q": "hi"})
        self.assertIn("hallucinations", out1)
        # Never picked expensive gemini-2.5-pro; switched to equivalent-cost flash tier (newest flash-lite)
        self.assertEqual(seen_models, ["gemini-2.5-flash", "gemini-3.5-flash-lite"])
        self.assertEqual(client.model_name, "gemini-3.5-flash-lite")
        self.assertEqual(client.fallback_from, "gemini-2.5-flash")
        # Second call goes straight to the locked fallback model with zero wasted 404
        client.chat("sys", {"q": "second"})
        self.assertEqual(seen_models, ["gemini-2.5-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"])

    def test_gemini_503_high_demand_auto_falls_back_to_equivalent_flash_lite(self):
        import json
        from d03 import mmhal_api as api_det

        seen_models: list[str] = []

        def fake_get(url, headers, timeout):
            return 200, json.dumps({
                "data": [
                    {"id": "models/gemini-flash-latest"},
                    {"id": "models/gemini-2.5-flash-lite"},
                ]
            })

        def fake_post(url, headers, payload, timeout):
            model = payload["model"]
            seen_models.append(model)
            if model == "gemini-flash-latest":
                return 503, '{"error":{"code":503,"message":"This model is currently experiencing high demand."}}'
            return 200, json.dumps({
                "choices": [{"message": {"content": '{"main":"correct","reason":"ok","hallucinations":[]}'}}]
            })

        client = api_det.Models(
            provider="gemini",
            model="gemini-flash-latest",
            api_key="test-key",
            load_dino=False,
            http_post=fake_post,
            http_get=fake_get,
        )
        out = client.chat("sys", {"q": "hi"})
        self.assertIn("hallucinations", out)
        # Retried gemini-flash-latest once, then switched to equivalent-cost gemini-2.5-flash-lite
        self.assertEqual(seen_models, ["gemini-flash-latest", "gemini-flash-latest", "gemini-2.5-flash-lite"])
        self.assertEqual(client.model_name, "gemini-2.5-flash-lite")
        self.assertEqual(client.fallback_from, "gemini-flash-latest")

    def test_verify_tiebreak_reuse_skips_stage1_models_and_runs_only_slot3(self):
        prior_row = {
            "sample_id": "mmhal-002",
            "findings": [{
                "detector_id": jury.METHOD_API,
                "claim": "[other] Vase on right stool",
                "verdict": "uncertain",
                "evidence": "[Qwen3-VL+DINO] Hội đồng 2/3 không xác nhận mâu thuẫn (chỉ 1/3 giám khảo cảnh báo): Vase is on left stool.",
            }],
            "audit": {
                "direct": "Vase on right stool.",
                "main": "wrong",
                "reason": "Vase is on left stool.",
                "observation": "Left table has vase.",
                "outcome": "limited",
                "regions": [],
                "size": [640, 480],
                "errors": ["gemma4: APIRequestError: HTTP 404"],
                "jury": {
                    "route": "tie_break_clean",
                    "final_flag": False,
                    "tiebreaker_invoked": True,
                    "votes": {"v10": True, "internvl": False, "gemma4": False, "tiebreaker": False},
                },
            },
        }
        self.assertTrue(jury.can_reuse_stage1_row(prior_row))
        mgr = jury.Models(
            tiebreaker="api",
            api_config={"provider": "gemini", "model": "gemini-flash-latest"},
            v10_factory=lambda: self.fail("Stage 1 v10 must NOT load during reuse"),
            internvl_factory=lambda: self.fail("Stage 1 internvl must NOT load during reuse"),
            gemma4_factory=lambda: "mapi",
            gemma4_verify=lambda q, a, img, m: _contrad("mmhal-api-judge-v1", "[spatial] right stool", "Vase is on left", [[5, 5, 100, 100]]),
        )
        out = jury.verify_tiebreak_reuse_batch([("mmhal-002", "Which stool?", "Right stool.", _mk_img(), prior_row)], mgr)
        aud, fnd = out["mmhal-002"]
        self.assertEqual(aud["jury"]["route"], "tie_break_flag")
        self.assertTrue(aud["jury"]["final_flag"])
        self.assertEqual(aud["binary_verdict"], "hallucinated")
        self.assertTrue(any(f["verdict"] == "contradicted" for f in fnd))
        self.assertEqual(len(aud["regions"]), 1)
        self.assertTrue(any("Tái sử dụng kết quả vòng 1" in note for note in aud["scope_notes"]))

    def test_verify_batch_loads_each_voter_once_and_matches_single_sample(self):
        load_log: list[str] = []
        g4_seen: list[str] = []

        def v10_v(q, a, img, m):
            return _contrad("mmhal-visual-v10", "[count] 3", "2 visible") if "flag10" in q else _clean("mmhal-visual-v10")

        def iv_v(q, a, img, m):
            return _contrad("mmhal-atom-v17", "[count] 3", "2 visible") if "flagiv" in q else _clean("mmhal-atom-v17")

        def g4_v(q, a, img, m):
            g4_seen.append(q)
            return _contrad("mmhal-gemma4-vg-v1", "[count] 3", "2 visible", [[1, 2, 30, 40]]) if "flagg4" in q else _clean("mmhal-gemma4-vg-v1")

        mgr = jury.Models(
            v10_factory=lambda: load_log.append("v10") or "m10",
            internvl_factory=lambda: load_log.append("internvl") or "miv",
            gemma4_factory=lambda: load_log.append("gemma4") or "mg4",
            v10_verify=v10_v,
            internvl_verify=iv_v,
            gemma4_verify=g4_v,
        )
        items = [
            ("s1", "clean", "A", _mk_img()),
            ("s2", "flag10 flagiv", "A", _mk_img()),
            ("s3", "flagiv flagg4", "A", _mk_img()),
            ("s4", "flagiv", "A", _mk_img()),
        ]
        out = jury.verify_batch(items, mgr)
        self.assertEqual(load_log, ["v10", "internvl", "gemma4"])
        self.assertEqual(g4_seen, ["flagiv flagg4", "flagiv"])
        self.assertEqual(out["s1"][0]["jury"]["route"], "agree_clean")
        self.assertEqual(out["s2"][0]["jury"]["route"], "agree_flag")
        self.assertEqual(out["s3"][0]["jury"]["route"], "tie_break_flag")
        self.assertEqual(out["s4"][0]["jury"]["route"], "tie_break_clean")

    def test_blur_guard_does_not_suppress_concrete_count_with_word_unclear(self):
        cand = dict(kind="count", span="four people", sentence="There are four people.", subject="people")
        dec, tag = atom._post_guard(
            cand,
            "There are 2 visible people in front; details beyond the fence are UNCLEAR.",
            "Only 2 people visible; background UNCLEAR",
            "confirmed_false",
            has_box=True,
        )
        self.assertEqual(dec, "confirmed_false")
        self.assertEqual(tag, "")

    def test_release_cuda_model_clears_cached_property_submodels(self):
        class DummySub:
            def __init__(self):
                self.model = object()
                self.dino = object()
                self.processor = object()

        class DummyV10Models:
            def __init__(self):
                self.model = object()
                self.reader = DummySub()
                self.regions = DummySub()

        obj = DummyV10Models()
        reader_ref, regions_ref = obj.reader, obj.regions
        jury.release_cuda_model(obj)
        self.assertIsNone(obj.model)
        self.assertNotIn("reader", obj.__dict__)
        self.assertNotIn("regions", obj.__dict__)
        self.assertIsNone(reader_ref.model)
        self.assertIsNone(regions_ref.dino)

    def test_worker_detect_mmhal_batch_integration(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from worker import detect_mmhal as dm

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            img1 = root / "hf-0001.png"
            img2 = root / "hf-0002.png"
            _mk_img().save(img1)
            _mk_img().save(img2)
            sha1 = hashlib.sha256(img1.read_bytes()).hexdigest()
            sha2 = hashlib.sha256(img2.read_bytes()).hexdigest()
            bundle = {
                "schema_version": "0.1",
                "run_id": "run-test",
                "source": "worker",
                "created_at": "2026-12-27T00:00:00Z",
                "model": {"id": "test", "revision": "rev"},
                "dataset": {"id": "mmhal", "revision": "rev", "split": "test"},
                "samples": [
                    {
                        "sample_id": "hf-0001",
                        "question": "How many?",
                        "response": "Three.",
                        "reference": None,
                        "status": "completed",
                        "image_ref": "hub-images/hf-0001.png",
                        "metadata": {"hub_protocol": "inference", "image_sha256": sha1},
                        "findings": [],
                    },
                    {
                        "sample_id": "hf-0002",
                        "question": "What color?",
                        "response": "Blue.",
                        "reference": None,
                        "status": "completed",
                        "image_ref": "hub-images/hf-0002.png",
                        "metadata": {"hub_protocol": "inference", "image_sha256": sha2},
                        "findings": [],
                    },
                ],
            }
            fake_mgr = jury.Models(
                v10_factory=lambda: "m10",
                internvl_factory=lambda: "miv",
                gemma4_factory=lambda: "mg4",
                v10_verify=lambda q, a, img, m: _contrad("mmhal-visual-v10", "[count] Three.", "Only 2", [[1, 2, 30, 40]]) if "many" in q else _clean("mmhal-visual-v10"),
                internvl_verify=lambda q, a, img, m: _contrad("mmhal-atom-v17", "[count] Three.", "Only 2") if "many" in q else _clean("mmhal-atom-v17"),
                gemma4_verify=lambda q, a, img, m: self.fail("Should short-circuit"),
            )
            with patch.object(dm, "Models", return_value=fake_mgr):
                res = dm.detect_mmhal(bundle, {}, ["hf-0001", "hf-0002"], None, None, hub_images=root)
            self.assertEqual(res["detector_id"], jury.METHOD)
            self.assertEqual(len(res["rows"]), 2)
            by_id = {r["sample_id"]: r for r in res["rows"]}
            self.assertIsNone(by_id["hf-0001"]["error"])
            self.assertEqual(by_id["hf-0001"]["audit"]["jury"]["route"], "agree_flag")
            self.assertTrue(any(f["verdict"] == "contradicted" for f in by_id["hf-0001"]["findings"]))
            self.assertEqual(by_id["hf-0002"]["audit"]["jury"]["route"], "agree_clean")
            self.assertFalse(any(f["verdict"] == "contradicted" for f in by_id["hf-0002"]["findings"]))

    def test_tri_jury_api_tiebreaker_mode_short_circuits_and_labels_gemini(self):
        api_calls = []
        mgr = jury.Models(
            tiebreaker="api",
            api_config={"provider": "gemini", "model": "gemini-2.5-flash"},
            v10_factory=lambda: "m10",
            internvl_factory=lambda: "miv",
            gemma4_factory=lambda: "mapi",
            v10_verify=lambda q, a, img, m: _clean("mmhal-visual-v10"),
            internvl_verify=lambda q, a, img, m: _contrad("mmhal-atom-v17", "[count] five dogs", "Only 2 dogs") if "disagree" in q else _clean("mmhal-atom-v17"),
            gemma4_verify=lambda q, a, img, m: api_calls.append(q) or _contrad("mmhal-api-judge-v1", "[count] five dogs", "Only 2 visible", [[10, 10, 80, 80]]),
        )
        # Agree clean -> API tie-breaker NOT called!
        a1, _ = jury.verify("agree clean", "Two dogs.", _mk_img(), mgr)
        self.assertEqual(a1["method"], jury.METHOD_API)
        self.assertEqual(len(api_calls), 0)
        # Disagreement -> Gemini API tie-breaker called and labeled cleanly!
        a2, f2 = jury.verify("disagree case", "Five dogs.", _mk_img(), mgr)
        self.assertEqual(len(api_calls), 1)
        self.assertEqual(a2["method"], jury.METHOD_API)
        self.assertEqual(a2["jury"]["tiebreaker_label"], "API (gemini-2.5-flash)")
        self.assertEqual(f2[0]["detector_id"], jury.METHOD_API)
        self.assertIn("API (gemini-2.5-flash)", f2[0]["evidence"])


if __name__ == "__main__":
    unittest.main()
