"""Unit tests for d03/mmhal_api.py (OpenAI-compatible & Beeknoee DeepSeek API Judge)."""

from __future__ import annotations

import json
import unittest
from PIL import Image

from d03 import mmhal_api as api


def _mk_img() -> Image.Image:
    return Image.new("RGB", (640, 480), color=(180, 200, 220))


class TestMMHalAPI(unittest.TestCase):
    def test_vision_api_two_turn_flags_contradiction(self):
        calls: list[dict] = []

        def fake_post(url, headers, payload, timeout):
            calls.append({"url": url, "auth": headers["Authorization"], "payload": payload})
            if len(calls) == 1:
                body = {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "false_premise": False,
                                        "direct_visual_answer": "Two brown horses standing in a field.",
                                        "key_facts": "Exactly 2 horses; overcast sky.",
                                        "lighting": "outdoor_daylight_visible_sky",
                                        "weather_observable": True,
                                    }
                                )
                            }
                        }
                    ]
                }
            else:
                body = {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "main": "wrong",
                                        "reason": "Count is 2, not 4.",
                                        "hallucinations": [
                                            {
                                                "span": "There are four horses",
                                                "kind": "count",
                                                "subject": "horses",
                                                "observation": "Only two horses are visibly present in the field.",
                                            }
                                        ],
                                    }
                                )
                            }
                        }
                    ]
                }
            return 200, json.dumps(body)

        m = api.Models(
            provider="beeknoee",
            model="bee-tok/deepseek-v4.1-flash-1214",
            api_key="sk-bee-test-only",
            load_dino=False,
            http_post=fake_post,
        )
        audit, findings = api.verify("How many horses?", "There are four horses in the field.", _mk_img(), m)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["url"], "https://platform.beeknoee.com/v1/chat/completions")
        self.assertEqual(calls[0]["auth"], "Bearer sk-bee-test-only")
        self.assertEqual(audit["method"], api.METHOD)
        self.assertEqual(audit["api"]["vision_mode"], "api_vision")
        self.assertEqual(findings[0]["verdict"], "contradicted")
        self.assertEqual(findings[0]["claim"], "[count] There are four horses")

    def test_auto_fallback_to_local_vision_bridge_when_text_only_api_rejects_image(self):
        calls: list[dict] = []

        def fake_post(url, headers, payload, timeout):
            calls.append(payload)
            if isinstance(payload["messages"][1]["content"], list):
                return 400, json.dumps({"error": {"message": "unknown variant `image_url`, expected string"}})
            return 200, json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "main": "wrong",
                                        "reason": "Image is indoor, not sunny outdoor.",
                                        "hallucinations": [
                                            {
                                                "span": "It is a bright sunny day outdoors",
                                                "kind": "scene",
                                                "subject": "outdoor scene",
                                                "observation": "The scene is strictly indoors with artificial lights.",
                                            }
                                        ],
                                    }
                                )
                            }
                        }
                    ]
                }
            )

        local_called = []

        def fake_local_anchor(img, q):
            local_called.append(q)
            return {
                "false_premise": True,
                "direct_visual_answer": "Indoor office room with artificial ceiling lights.",
                "key_facts": "Indoor setting, no sky visible.",
                "lighting": "indoor_artificial_only",
                "weather_observable": False,
            }

        m = api.Models(
            provider="beeknoee",
            model="deepseek/deepseek-chat",
            api_key="sk-bee-test-only",
            vision_mode="auto",
            load_dino=False,
            http_post=fake_post,
            local_anchor_fn=fake_local_anchor,
        )
        audit, findings = api.verify(
            "What is the weather like?",
            "It is a bright sunny day outdoors.",
            _mk_img(),
            m,
        )
        self.assertEqual(len(local_called), 1)
        self.assertEqual(audit["api"]["vision_mode"], "local_vision_bridge")
        self.assertEqual(findings[0]["verdict"], "contradicted")
        self.assertIn("VLM cục bộ đọc ảnh", findings[0]["evidence"])
        # Second call skips multimodal probe because _vision_supported is cached as False
        audit2, _ = api.verify("Q2?", "Clean indoor room.", _mk_img(), m)
        self.assertEqual(audit2["api"]["vision_mode"], "local_vision_bridge")
        self.assertEqual(len(local_called), 2)

    def test_pure_math_hallucination_filtered_and_auth_error_clear(self):
        def fake_401(url, headers, payload, timeout):
            return 401, '{"error":"Invalid API key"}'

        m = api.Models(api_key="bad-key", load_dino=False, http_post=fake_401)
        with self.assertRaises(api.APIRequestError) as ctx:
            api.verify("Q?", "A.", _mk_img(), m)
        self.assertIn("401", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
