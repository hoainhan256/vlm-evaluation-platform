"""Unit and loopback HTTP integration tests for Cloud GPU (Colab/Kaggle), 3-mode Tri-Jury slots, and B06 Cloud Judge."""

from __future__ import annotations

import json
import threading
import unittest

from PIL import Image

from d03 import cloud_client
from d03 import kaggle_client
from d03 import mmhal_jury as jury
from worker.cloud_gpu_worker import CloudGpuRuntime, build_cloud_notebook, create_server
from worker.evaluators.mmhal_judge import judge_mmhal_bundle


def _sample_image() -> Image.Image:
    return Image.new("RGB", (64, 64), color=(120, 180, 220))


def _contradicted_finding(det_id: str, claim: str = "[count] Three cats.", ev: str = "Only two.") -> list[dict]:
    return [{"detector_id": det_id, "claim": claim, "verdict": "contradicted", "evidence": ev}]


class CloudGpuWorkerLoopbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.token = "vlm-cloud-secret-test-token-42"
        self.seen_slots: list[tuple[str, int]] = []

        def fake_slot_runner(slot: str, items: list[dict]) -> dict[str, dict]:
            self.seen_slots.append((slot, len(items)))
            out = {}
            for item in items:
                sid = item["sample_id"]
                if slot == "v10":
                    out[sid] = {
                        "audit": {"method": "mmhal-visual-v10", "main": "wrong", "reason": "Cloud v10", "observation": "Two cats", "regions": []},
                        "findings": _contradicted_finding("mmhal-visual-v10"),
                        "error": None,
                    }
                elif slot == "internvl":
                    out[sid] = {
                        "audit": {"method": "mmhal-atom-v17", "main": "correct", "reason": "Cloud internvl", "observation": "Three cats", "regions": []},
                        "findings": [],
                        "error": None,
                    }
                else:
                    out[sid] = {
                        "audit": {"method": "mmhal-gemma4-vg-v1", "main": "wrong", "reason": "Cloud gemma4", "observation": "Two cats", "regions": []},
                        "findings": _contradicted_finding("mmhal-gemma4-vg-v1"),
                        "error": None,
                    }
            return out

        def fake_judge_runner(local_model: str, samples: list[dict]) -> dict:
            return {
                "judge": f"Cloud GPU ({local_model})",
                "local_model": local_model,
                "scores": [
                    {"sample_id": s["sample_id"], "score": 5, "explanation": f"Verified by cloud {local_model}"}
                    for s in samples
                ],
            }

        def fake_infer_runner(payload: dict) -> dict:
            return {
                "model_id": payload["model_id"],
                "model_revision": payload.get("model_revision") or "main",
                "outputs": [
                    {"sample_id": it["sample_id"], "status": "completed", "response": f"Cloud answer for {it['sample_id']}", "error": None}
                    for it in payload.get("items") or []
                ],
                "hardware": {"platform": "colab", "cuda": True, "gpu": "Tesla T4", "vram_gb": 15.0},
            }

        rt = CloudGpuRuntime(
            slot_runner=fake_slot_runner,
            judge_runner=fake_judge_runner,
            infer_runner=fake_infer_runner,
        )
        self.server = create_server("127.0.0.1", 0, token=self.token, runtime=rt)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def test_health_enforces_bearer_token_and_returns_capabilities(self) -> None:
        with self.assertRaises(cloud_client.CloudWorkerError) as ctx:
            cloud_client.ping_cloud_worker(self.base_url, token="wrong-token")
        self.assertIn(ctx.exception.status, (401, 403))

        health = cloud_client.ping_cloud_worker(self.base_url, token=self.token)
        self.assertTrue(health["ok"])
        self.assertIn("detect_slot", health["capabilities"])
        self.assertIn("judge_mmhal", health["capabilities"])
        self.assertIn("infer_batch", health["capabilities"])

    def test_tri_jury_all_cloud_dispatches_all_three_slots_to_remote_worker(self) -> None:
        img = _sample_image()
        mgr = jury.Models(
            slot_modes={"v10": "cloud", "internvl": "cloud", "gemma4": "cloud"},
            cloud_config={"url": self.base_url, "token": self.token, "platform": "colab"},
        )
        self.assertFalse(mgr.uses_local_gpu())
        self.assertEqual(mgr.method_id, jury.METHOD_CLOUD)

        out = jury.verify_batch([("s0", "How many cats?", "Three cats.", img)], mgr)
        aud, fnd = out["s0"]
        self.assertEqual(aud["method"], jury.METHOD_CLOUD)
        self.assertTrue(aud["jury"]["final_flag"])
        self.assertEqual(aud["jury"]["route"], "tie_break_flag")
        self.assertEqual(aud["jury"]["slot_modes"], {"v10": "cloud", "internvl": "cloud", "gemma4": "cloud"})
        self.assertEqual(self.seen_slots, [("v10", 1), ("internvl", 1), ("gemma4", 1)])
        self.assertTrue(any(item["verdict"] == "contradicted" for item in fnd))

    def test_tri_jury_hybrid_local_cloud_api_per_slot_routing(self) -> None:
        img = _sample_image()
        api_called = []

        def fake_local_v10(q, a, im, m):
            return ({"method": "mmhal-visual-v10", "main": "correct", "reason": "ok", "observation": "ok", "regions": []}, [])

        def fake_api_slot3(q, a, im, m):
            api_called.append(q)
            return ({"method": "mmhal-api-judge-v1", "main": "correct", "reason": "Clean", "observation": "Clean", "regions": []}, [])

        # Slot 1 = local (clean), Slot 2 = cloud (clean -> wait, our fake cloud internvl returns clean -> both agree clean!)
        # Now flip v10 to flag so Slot 1 (local=flag) vs Slot 2 (cloud=clean) -> triggers Slot 3 (api=clean -> tie_break_clean)!
        def fake_local_v10_flag(q, a, im, m):
            return ({"method": "mmhal-visual-v10", "main": "wrong", "reason": "flag", "observation": "two", "regions": []}, _contradicted_finding("mmhal-visual-v10"))

        mgr = jury.Models(
            slot_modes={"v10": "local", "internvl": "cloud", "gemma4": "api"},
            cloud_config={"url": self.base_url, "token": self.token, "platform": "kaggle_live"},
            api_config={"provider": "gemini", "model": "gemini-flash-latest"},
            v10_factory=lambda: object(),
            gemma4_factory=lambda: object(),
            v10_verify=fake_local_v10_flag,
            gemma4_verify=fake_api_slot3,
        )
        self.assertTrue(mgr.uses_local_gpu())
        aud, fnd = jury.verify("How many?", "Three.", img, mgr)
        self.assertEqual(aud["jury"]["route"], "tie_break_clean")
        self.assertFalse(aud["jury"]["final_flag"])
        self.assertEqual(aud["jury"]["slot_modes"], {"v10": "local", "internvl": "cloud", "gemma4": "api"})
        self.assertEqual(len(api_called), 1)
        self.assertEqual(self.seen_slots, [("internvl", 1)])
        self.assertEqual(fnd[0]["verdict"], "supported")

    def test_b06_mmhal_judge_cloud_mode_scores_bundle_over_http(self) -> None:
        bundle = {
            "schema_version": "1.0",
            "run_id": "web-cloud-judge-1",
            "source": "worker",
            "model": {"id": "smol", "label": "Smol", "revision": "r1"},
            "dataset": {"id": "mmhal", "label": "MMHal", "revision": "d1"},
            "status": "completed",
            "progress": {"requested": 2, "outputs": 2},
            "benchmark": None,
            "samples": [
                {
                    "sample_id": "mmhal-000",
                    "question": "What color?",
                    "image_ref": "img0",
                    "reference": "Yellow.",
                    "metadata": {"image_content": ["hydrant", "yellow cap"]},
                    "status": "completed",
                    "response": "Yellow.",
                    "evaluation": None,
                    "findings": [],
                },
                {
                    "sample_id": "mmhal-001",
                    "question": "Who is on bench?",
                    "image_ref": "img1",
                    "reference": "No one.",
                    "metadata": {"image_content": ["empty bench"]},
                    "status": "completed",
                    "response": "No one.",
                    "evaluation": None,
                    "findings": [],
                },
            ],
        }
        raw_bytes = json.dumps(bundle).encode("utf-8")
        evaluated = judge_mmhal_bundle(
            bundle,
            source_bytes=raw_bytes,
            mode="cloud",
            local_model="qwen3-4b",
            cloud_url=self.base_url,
            cloud_token=self.token,
            cloud_platform="colab",
        )
        self.assertEqual(evaluated["benchmark"]["evaluated_samples"], 2)
        metrics = {m["key"]: m["value"] for m in evaluated["benchmark"]["metrics"]}
        self.assertEqual(metrics["average_score"], 5.0)
        self.assertEqual(metrics["hallucination_rate"], 0.0)

    def test_remote_infer_batch_over_http(self) -> None:
        img = _sample_image()
        resp = cloud_client.remote_infer_batch(
            model_id="Qwen/Qwen3-VL-4B-Instruct",
            base_url=self.base_url,
            token=self.token,
            items=[{"sample_id": "s1", "question": "What is this?", "images_b64": [cloud_client.encode_pil_image(img)]}],
        )
        self.assertEqual(resp["outputs"][0]["status"], "completed")
        self.assertIn("s1", resp["outputs"][0]["response"])

    def test_build_cloud_notebooks_valid_nbformat_for_colab_and_kaggle(self) -> None:
        for plat in ("colab", "kaggle"):
            nb = build_cloud_notebook(plat)
            self.assertEqual(nb["nbformat"], 4)
            self.assertGreaterEqual(len(nb["cells"]), 4)
            joined = "\n".join(c["source"] for c in nb["cells"])
            self.assertIn("worker.cloud_gpu_worker", joined)
            self.assertIn("trycloudflare", joined)
            # Verify Cell 3 regex actually parses a real trycloudflare.com URL
            cell3 = nb["cells"][3]["source"]
            self.assertIn(r"r'(https://[a-z0-9-]+\.trycloudflare\.com)'", cell3)


class KaggleRestOneClickTests(unittest.TestCase):
    def test_auth_header_supports_basic_kgat_and_oauth_bearer(self) -> None:
        self.assertTrue(kaggle_client._auth_header("alice", "0123456789abcdef0123456789abcdef").startswith("Basic "))
        self.assertEqual(kaggle_client._auth_header("alice", "KGAT_abc999"), "Bearer KGAT_abc999")
        self.assertEqual(kaggle_client._auth_header("alice", "CfDJ8_oauth_token_example"), "Bearer CfDJ8_oauth_token_example")

    def test_verify_kaggle_credentials_success_and_401(self) -> None:
        def ok_http(method, url, headers, body, timeout):
            self.assertEqual(method, "POST")
            self.assertTrue(url.endswith("/ListKernels"))
            self.assertTrue(headers["Authorization"].startswith("Basic "))
            return 200, b'{"kernels":[]}'

        res = kaggle_client.verify_kaggle_credentials("alice", "0123456789abcdef0123456789abcdef", http_call=ok_http)
        self.assertEqual(res, {"ok": True, "username": "alice"})

        def bad_http(method, url, headers, body, timeout):
            return 401, b'{"message":"Unauthorized"}'

        with self.assertRaises(kaggle_client.KaggleApiError) as ctx:
            kaggle_client.verify_kaggle_credentials("alice", "bad-key", http_call=bad_http)
        self.assertEqual(ctx.exception.status, 401)

    def test_push_and_collect_respects_gpu_shape_and_gcs_signed_download(self) -> None:
        calls: list[tuple[str, str, dict, dict | None]] = []
        status_seq = ["QUEUED", "RUNNING", "COMPLETE"]

        def mock_http(method, url, headers, body, timeout):
            parsed_body = json.loads(body.decode("utf-8")) if body else None
            calls.append((method, url, dict(headers), parsed_body))
            if url.endswith("/SaveKernel"):
                self.assertEqual(parsed_body["machineShape"], "NvidiaTeslaP100")
                self.assertNotIn("accelerator", parsed_body)
                self.assertTrue(parsed_body["enableGpu"])
                self.assertTrue(parsed_body["enableInternet"])
                self.assertTrue(parsed_body["isPrivate"])
                return 200, json.dumps({"versionNumber": 1}).encode("utf-8")
            if url.endswith("/GetKernelSessionStatus"):
                st = status_seq.pop(0) if status_seq else "COMPLETE"
                return 200, json.dumps({"status": st}).encode("utf-8")
            if url.endswith("/ListKernelSessionOutput"):
                return 200, json.dumps({
                    "files": [{"fileName": "vlm-result.json", "url": "https://storage.googleapis.com/kaggle-signed/vlm-result.json?sig=1"}]
                }).encode("utf-8")
            if "storage.googleapis.com" in url:
                # Signed GCS downloads must NOT receive Kaggle Authorization header
                self.assertNotIn("Authorization", headers)
                return 200, json.dumps({
                    "results": {
                        "s0": {
                            "audit": {"method": "mmhal-visual-v10", "main": "wrong", "reason": "Kaggle P100", "observation": "Two cats", "regions": []},
                            "findings": _contradicted_finding("mmhal-visual-v10"),
                            "error": None,
                        }
                    }
                }).encode("utf-8")
            raise AssertionError(f"Unexpected URL: {url}")

        res = kaggle_client.run_detect_slot_on_kaggle(
            "v10",
            [("s0", "How many cats?", "Three cats.", _sample_image())],
            gpu_type="NvidiaTeslaP100",
            username="alice",
            key="secret-kaggle-key-should-never-leak",
            poll_sec=0.0,
            http_call=mock_http,
        )
        self.assertIn("s0", res)
        self.assertEqual(res["s0"]["audit"]["reason"], "Kaggle P100")
        # Ensure API key was NEVER embedded into pushed notebook text
        push_call = next(c for c in calls if c[1].endswith("/SaveKernel"))
        self.assertNotIn("secret-kaggle-key-should-never-leak", push_call[3]["text"])

    def test_run_tri_jury_judge_and_infer_on_kaggle_single_kernel(self) -> None:
        def mock_http(method, url, headers, body, timeout):
            if url.endswith("/SaveKernel"):
                parsed = json.loads(body.decode("utf-8"))
                if "vlm-trijury-" in parsed["slug"]:
                    self.assertTrue(parsed["enableGpu"])
                    self.assertEqual(parsed["machineShape"], "NvidiaTeslaT4")
                else:
                    self.assertFalse(parsed["enableGpu"])
                    self.assertNotIn("machineShape", parsed)
                return 200, b'{"versionNumber": 1}'
            if url.endswith("/GetKernelSessionStatus"):
                return 200, b'{"status": "COMPLETE"}'
            if url.endswith("/ListKernelSessionOutput"):
                return 200, b'{"files":[{"fileName":"vlm-result.json","url":"https://www.kaggle.com/api/v1/dl/vlm-result.json"}]}'
            if "/dl/vlm-result.json" in url:
                self.assertIn("Authorization", headers)
                return 200, json.dumps({
                    "results": {
                        "mmhal-000": {
                            "audit": {"method": "mmhal-tri-jury-v1", "main": "wrong", "jury": {"final_flag": True, "route": "tie_break_flag"}},
                            "findings": _contradicted_finding("mmhal-tri-jury-v1"),
                        }
                    },
                    "judge": "Kaggle CPU",
                    "scores": [{"sample_id": "mmhal-000", "score": 6, "explanation": "Great."}],
                    "outputs": [{"sample_id": "s1", "status": "completed", "response": "Yes", "error": None}],
                }).encode("utf-8")
            raise AssertionError(f"Unexpected URL: {url}")

        tj_out = kaggle_client.run_tri_jury_on_kaggle(
            [("mmhal-000", "Q", "A", _sample_image())],
            gpu_type="NvidiaTeslaT4",
            username="bob",
            key="CfDJ8_oauth_test",
            poll_sec=0.0,
            http_call=mock_http,
        )
        self.assertTrue(tj_out["mmhal-000"]["audit"]["jury"]["final_flag"])

        j_out = kaggle_client.run_judge_mmhal_on_kaggle(
            [{"sample_id": "mmhal-000", "question": "Q", "reference": "R", "response": "A", "image_content": ["cat"]}],
            local_model="qwen25-1.5b",
            gpu_type="None",
            username="bob",
            key="KGAT_testtoken",
            poll_sec=0.0,
            http_call=mock_http,
        )
        self.assertEqual(j_out["scores"][0]["score"], 6)

        i_out = kaggle_client.run_infer_batch_on_kaggle(
            model_id="HuggingFaceTB/SmolVLM2-2.2B-Instruct",
            items=[{"sample_id": "s1", "question": "Q", "images_b64": []}],
            gpu_type="None",
            username="bob",
            key="KGAT_testtoken",
            poll_sec=0.0,
            http_call=mock_http,
        )
        self.assertEqual(i_out["outputs"][0]["response"], "Yes")


if __name__ == "__main__":
    unittest.main()
