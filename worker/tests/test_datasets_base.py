import json
import sys
import tempfile
import types
import unittest
from dataclasses import asdict, dataclass
from pathlib import Path

from worker.datasets.base import (
    DatasetInfo,
    DatasetSample,
    DatasetValidationError,
    ModelInput,
    apply_scope_filter,
    compute_source_revision,
    resolve_image_path,
    validate_relative_ref,
)
from worker.datasets.io import (
    iter_records_utf8,
    read_json_utf8,
    read_records_utf8,
    validate_run_bundle,
)


class DatasetBaseTests(unittest.TestCase):
    def test_anti_leakage_blocks_forbidden_metadata_and_strips_reference_in_model_input(self) -> None:
        for forbidden_key in ("reference", "gt_answer", "gt_answer_details", "ground_truth", "label", "answer"):
            with self.subTest(key=forbidden_key):
                with self.assertRaises(DatasetValidationError):
                    DatasetSample(
                        sample_id="s1",
                        question="Is there a dog?",
                        image_ref=None,
                        image_path=None,
                        reference="yes",
                        metadata={forbidden_key: "yes"},
                    )

        sample = DatasetSample(
            sample_id="mmhal-001",
            question="What color is the cap?",
            image_ref="datasets/mmhal/images/001.jpg",
            image_path=Path("artifacts/datasets/mmhal/images/001.jpg"),
            reference="Blue",
            metadata={"question_type": "attribute"},
            reference_details="Cap is royal blue.",
        )
        mi = sample.to_model_input()
        self.assertIsInstance(mi, ModelInput)
        self.assertNotIn("reference", asdict(mi))
        self.assertNotIn("reference_details", asdict(mi))
        self.assertEqual(
            mi.to_generation_kwargs(max_new_tokens=64),
            {
                "sample_id": "mmhal-001",
                "question": "What color is the cap?",
                "image_path": Path("artifacts/datasets/mmhal/images/001.jpg"),
                "max_new_tokens": 64,
            },
        )

        bundle_with_ref = sample.to_bundle_sample(include_reference=True)
        self.assertEqual(bundle_with_ref["reference"], "Blue")
        self.assertEqual(bundle_with_ref["status"], "queued")
        self.assertIsNone(bundle_with_ref["response"])
        self.assertIsNone(bundle_with_ref["evaluation"])
        self.assertEqual(bundle_with_ref["findings"], [])
        self.assertNotIn("error", bundle_with_ref)

        bundle_no_ref = sample.to_bundle_sample(include_reference=False)
        self.assertIsNone(bundle_no_ref["reference"])

        eval_input = sample.to_evaluation_input()
        self.assertEqual(eval_input.reference, "Blue")
        self.assertEqual(eval_input.reference_details, "Cap is royal blue.")
        self.assertEqual(eval_input.metadata, {"question_type": "attribute"})

    def test_empty_sample_id_or_question_or_bad_max_tokens_rejected(self) -> None:
        with self.assertRaises(DatasetValidationError):
            ModelInput(sample_id="   ", question="Valid?")
        with self.assertRaises(DatasetValidationError):
            ModelInput(sample_id="s1", question="")
        mi = ModelInput(sample_id="s1", question="Valid?")
        with self.assertRaises(DatasetValidationError):
            mi.to_generation_kwargs(max_new_tokens=0)
        with self.assertRaises(DatasetValidationError):
            mi.to_generation_kwargs(max_new_tokens=True)  # type: ignore[arg-type]

    def test_dataset_info_to_component_matches_schema(self) -> None:
        info = DatasetInfo(id="mmhal", label="MMHal-Bench", revision="sha256:abcdef012345")
        self.assertEqual(
            info.to_component(),
            {"id": "mmhal", "label": "MMHal-Bench", "revision": "sha256:abcdef012345"},
        )

    def test_lexical_and_resolved_path_checks_block_traversal_and_drive_paths(self) -> None:
        self.assertEqual(validate_relative_ref(r".\VD\illusion\0_0.png"), "VD/illusion/0_0.png")
        for bad in (
            "../../.env",
            "images/../../secret.txt",
            "/etc/passwd",
            r"\Windows\System32",
            r"C:\Windows\win.ini",
            "C:relative.jpg",
            "https://example.com/a.jpg",
            "   ",
            ".",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(DatasetValidationError):
                    validate_relative_ref(bad)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "sub" / "ok.jpg"
            img.parent.mkdir(parents=True)
            img.write_bytes(b"\xff\xd8\xff\xd9")

            resolved = resolve_image_path("sub/ok.jpg", root_dir=root, require_exists=True)
            self.assertEqual(resolved, img)

            with self.assertRaises(DatasetValidationError):
                resolve_image_path("sub/missing.jpg", root_dir=root, require_exists=True)

            # Lexical fast path when require_exists=False does not require file on disk
            fast = resolve_image_path("sub/not_downloaded_yet.jpg", root_dir=root, require_exists=False)
            self.assertEqual(fast, root / "sub" / "not_downloaded_yet.jpg")

    def test_iter_records_handles_bom_jsonl_in_dot_json_and_wrapped_objects(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. JSONL inside a .json file with UTF-8 BOM (official POPE quirk)
            pope_like = root / "coco_pope_random.json"
            payload = b"\xef\xbb\xbf" + b'{"question_id": 1, "label": "yes"}\n\n{"question_id": 2, "label": "no"}\n'
            pope_like.write_bytes(payload)
            rows = list(iter_records_utf8(pope_like))
            self.assertEqual([r["question_id"] for r in rows], [1, 2])

            # 2. Pretty-printed wrapped JSON object {"samples": [...]}
            wrapped = root / "wrapped.json"
            wrapped.write_text(
                json.dumps({"meta": "v1", "samples": [{"id": "a"}, {"id": "b"}]}, indent=2),
                encoding="utf-8",
            )
            self.assertEqual([r["id"] for r in read_records_utf8(wrapped)], ["a", "b"])

            # 3. Deterministic SHA-256 content revision
            rev1 = compute_source_revision([pope_like, wrapped])
            rev2 = compute_source_revision([wrapped, pope_like])
            self.assertEqual(rev1, rev2)
            self.assertTrue(rev1.startswith("sha256:") and len(rev1) == 19)

    def test_apply_scope_filter_preserves_requested_order_and_slices(self) -> None:
        items = [{"id": f"s-{i}"} for i in range(1, 6)]
        picked = apply_scope_filter(items, key_fn=lambda x: x["id"], sample_ids=["s-4", "s-2"])
        self.assertEqual([x["id"] for x in picked], ["s-4", "s-2"])

        sliced = apply_scope_filter(items, key_fn=lambda x: x["id"], offset=1, limit=2)
        self.assertEqual([x["id"] for x in sliced], ["s-2", "s-3"])

        with self.assertRaisesRegex(DatasetValidationError, "s-99"):
            apply_scope_filter(items, key_fn=lambda x: x["id"], sample_ids=["s-1", "s-99"])

        with self.assertRaisesRegex(DatasetValidationError, "Duplicate"):
            apply_scope_filter(items, key_fn=lambda x: x["id"], sample_ids=["s-1", "s-1"])

    def test_validator_enforces_contracts_js_and_schema_invariants(self) -> None:
        demo = read_json_utf8(Path("contracts/examples/premise-demo.json"))
        validate_run_bundle(demo)

        # 1. Null error rejected (schema requires string if present)
        null_err = json.loads(json.dumps(demo))
        null_err["samples"][0]["error"] = None
        with self.assertRaisesRegex(DatasetValidationError, "error"):
            validate_run_bundle(null_err)

        # 2. Failed status with non-null response rejected (contracts.js rule)
        mismatch = json.loads(json.dumps(demo))
        mismatch["samples"][0]["status"] = "failed"
        with self.assertRaisesRegex(DatasetValidationError, "response"):
            validate_run_bundle(mismatch)

        # 3. Completed status with null response rejected
        comp_null = json.loads(json.dumps(demo))
        comp_null["samples"][0]["response"] = None
        with self.assertRaisesRegex(DatasetValidationError, "response"):
            validate_run_bundle(comp_null)

        # 4. Extra property rejected (additionalProperties: false)
        extra = json.loads(json.dumps(demo))
        extra["model"]["backend"] = "transformers"
        with self.assertRaisesRegex(DatasetValidationError, "Unexpected"):
            validate_run_bundle(extra)

        # 5. Progress mismatch rejected
        bad_prog = json.loads(json.dumps(demo))
        bad_prog["progress"]["outputs"] = 2
        with self.assertRaisesRegex(DatasetValidationError, "progress"):
            validate_run_bundle(bad_prog)

    def test_rejects_string_sample_ids_null_bytes_and_non_finite_metrics(self) -> None:
        items = [{"id": "s-1"}, {"id": "s-2"}]
        with self.assertRaisesRegex(DatasetValidationError, "sequence of strings"):
            apply_scope_filter(items, key_fn=lambda x: x["id"], sample_ids="s-1")

        with self.assertRaisesRegex(DatasetValidationError, "null bytes"):
            validate_relative_ref("a\x00b.jpg")

        demo = read_json_utf8(Path("contracts/examples/premise-demo.json"))
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_val=bad_val):
                bad_metric = json.loads(json.dumps(demo))
                bad_metric["benchmark"]["metrics"][0]["value"] = bad_val
                with self.assertRaisesRegex(DatasetValidationError, "number"):
                    validate_run_bundle(bad_metric)

                bad_max = json.loads(json.dumps(demo))
                bad_max["benchmark"]["metrics"][0]["maximum"] = bad_val
                with self.assertRaisesRegex(DatasetValidationError, "maximum"):
                    validate_run_bundle(bad_max)

    def test_iter_records_handles_utf8_bom_on_json_array_and_wrapped_object(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arr_path = root / "bom_array.json"
            arr_path.write_bytes(b"\xef\xbb\xbf" + json.dumps([{"id": 1}, {"id": 2}]).encode("utf-8"))
            self.assertEqual([r["id"] for r in iter_records_utf8(arr_path)], [1, 2])

            wrapped_path = root / "bom_wrapped.json"
            wrapped_payload = json.dumps({"meta": "v1", "samples": [{"id": "x"}, {"id": "y"}]}, indent=2)
            wrapped_path.write_bytes(b"\xef\xbb\xbf" + wrapped_payload.encode("utf-8"))
            self.assertEqual([r["id"] for r in iter_records_utf8(wrapped_path)], ["x", "y"])

    def test_to_generation_request_delegates_without_reference_leakage(self) -> None:
        @dataclass(frozen=True, slots=True)
        class FakeGenerationRequest:
            sample_id: str
            question: str
            image_path: Path | None = None
            max_new_tokens: int = 256

        fake_mod = types.ModuleType("worker.model_adapters")
        fake_mod.GenerationRequest = FakeGenerationRequest  # type: ignore[attr-defined]
        previous = sys.modules.get("worker.model_adapters")
        sys.modules["worker.model_adapters"] = fake_mod
        try:
            sample = DatasetSample(
                sample_id="mmhal-001",
                question="What is in the jar?",
                image_ref="datasets/mmhal/images/001.jpg",
                image_path=Path("artifacts/datasets/mmhal/images/001.jpg"),
                reference="Nothing.",
                metadata={"question_type": "adversarial"},
            )
            req = sample.to_model_input().to_generation_request(max_new_tokens=64)
            self.assertIsInstance(req, FakeGenerationRequest)
            self.assertEqual(req.sample_id, "mmhal-001")
            self.assertEqual(req.question, "What is in the jar?")
            self.assertEqual(req.image_path, Path("artifacts/datasets/mmhal/images/001.jpg"))
            self.assertEqual(req.max_new_tokens, 64)
            self.assertNotIn("reference", asdict(req))
        finally:
            if previous is None:
                sys.modules.pop("worker.model_adapters", None)
            else:
                sys.modules["worker.model_adapters"] = previous


if __name__ == "__main__":
    unittest.main()
