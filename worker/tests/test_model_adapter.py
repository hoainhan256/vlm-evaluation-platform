import json
import tempfile
import unittest
from pathlib import Path

from worker.b04_pilot import read_requests, run_pilot
from worker.model_adapters import GenerationRequest, GenerationResult, ModelIdentity, ModelInputError
from worker.model_adapters.smolvlm2 import MODEL_REVISION, SmolVLM2Adapter, SmolVLM2Config


class ExampleApiAdapter:
    identity = ModelIdentity("example/api", None, None, "api")

    def __init__(self) -> None:
        self.closed = False

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if request.sample_id == "bad":
            raise ModelInputError("Source image rejected")
        return GenerationResult(request.sample_id, "  response from API  ", 25.0)

    def close(self) -> None:
        self.closed = True


class ModelAdapterTests(unittest.TestCase):
    def test_model_identity_is_pinned_without_loading_gpu(self) -> None:
        adapter = SmolVLM2Adapter(SmolVLM2Config())
        self.assertEqual(adapter.identity.model_revision, MODEL_REVISION)
        with self.assertRaises(ModelInputError):
            SmolVLM2Config(revision="main")
        with self.assertRaises(ModelInputError):
            adapter.generate(GenerationRequest("001", "What do you see?"))
        adapter.close()

    def test_same_interface_handles_api_adapter_without_gpu_or_reference(self) -> None:
        adapter = ExampleApiAdapter()
        requests = [
            GenerationRequest("first", "What color?"),
            GenerationRequest("bad", "What color?"),
            GenerationRequest("last", "What color?"),
        ]
        rows = run_pilot(adapter, requests)
        self.assertEqual([row["sample_id"] for row in rows], ["first", "bad", "last"])
        self.assertEqual([row["status"] for row in rows], ["completed", "failed", "completed"])
        self.assertEqual(rows[0]["raw_response"], "  response from API  ")
        self.assertIsNone(rows[0]["generated_tokens"])
        self.assertTrue(adapter.closed)

    def test_manifest_rejects_reference_leak_and_duplicate_sample_ids(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "one.jpg").touch()
            manifest = root / "samples.json"
            row = {"sample_id": "one", "question": "What color?", "image_path": "one.jpg"}
            manifest.write_text(json.dumps([row, {**row, "sample_id": "two"}, {**row, "sample_id": "three"}]))
            requests = read_requests(manifest, 128)
            self.assertEqual(requests[0].image_path, root / "one.jpg")
            self.assertEqual(requests[0].max_new_tokens, 128)
            manifest.write_text(json.dumps([row, row, row]))
            with self.assertRaisesRegex(ModelInputError, "Duplicate"):
                read_requests(manifest, 128)
            manifest.write_text(json.dumps([{**row, "reference": "red"}, row, row]))
            with self.assertRaisesRegex(ModelInputError, "only"):
                read_requests(manifest, 128)


if __name__ == "__main__":
    unittest.main()
