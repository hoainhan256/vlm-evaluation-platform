from __future__ import annotations

import base64
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest

from worker.hallusion.bundle_export import export_hallusion_run_bundle
from worker.hallusion.fixtures import (
    build_fixture_contract_a,
    build_fixture_contract_c,
    build_fixture_contract_e,
    write_fixture_pack,
)

# Minimal valid 1x1 PNG bytes.
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _build_fixture_bundle(tmp: Path) -> tuple[dict, Path, Path]:
    pack_dir = tmp / "artifacts"
    write_fixture_pack(pack_dir)
    base = build_fixture_contract_a()
    det_single = build_fixture_contract_e(detector_mode="single_sample")
    det_paired = build_fixture_contract_e(detector_mode="paired_audit")
    # Write standard filenames expected by detect_hallusion fast-path.
    (pack_dir / "detector_single_sample.jsonl").write_text(
        "\n".join(json.dumps(r) for r in det_single) + "\n", encoding="utf-8"
    )
    (pack_dir / "detector_paired_audit.jsonl").write_text(
        "\n".join(json.dumps(r) for r in det_paired) + "\n", encoding="utf-8"
    )
    ocr_rows = [
        {
            "run_id": r["run_id"],
            "sample_id": r["sample_id"],
            "subcategory": r["subcategory"],
            "visual_input": r["visual_input"],
            "status": "evaluated" if (r["visual_input"] > 0 and r["subcategory"] in {"ocr", "table"}) else "skipped",
            "verdict": "contradicted" if (r["visual_input"] == 2 and r["subcategory"] in {"ocr", "table"}) else "uncertain",
            "ocr_conflict_signal": 1 if (r["visual_input"] == 2 and r["subcategory"] in {"ocr", "table"}) else 0,
            "evidence_lines": [{"text": "42", "confidence": 0.95, "bbox": [[0, 0], [10, 0], [10, 10], [0, 10]]}]
            if (r["visual_input"] > 0 and r["subcategory"] in {"ocr", "table"}) else [],
            "finding": {
                "detector_id": "hb-ocr-evidence",
                "claim": "OCR evidence checked.",
                "verdict": "contradicted",
                "evidence": "42 (conf=0.95)",
            }
            if (r["visual_input"] == 2 and r["subcategory"] in {"ocr", "table"}) else None,
        }
        for r in base
    ]
    (pack_dir / "ocr_results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ocr_rows) + "\n", encoding="utf-8"
    )
    (pack_dir / "vcd_report.json").write_text(
        json.dumps({"overall": {"baseline": {"qAcc": 0.25}, "vcd": {"qAcc": 0.30}, "delta": {"qAcc": 0.05}}}),
        encoding="utf-8",
    )
    (pack_dir / "selective_mitigation_single_sample.json").write_text(
        json.dumps({
            "selection": {"selected_tau": 0.55, "vcd_compute_saved_dev": 0.45},
            "policies": {"hybrid_ocr_override_ocr_and_table": {"test": {"qAcc": 0.31, "vcd_compute_saved": 0.48}}},
        }),
        encoding="utf-8",
    )

    causes, _ = build_fixture_contract_c()
    bundle = export_hallusion_run_bundle(base, causes, detector_records=None)

    images_root = tmp / "images"
    for sample in bundle["samples"]:
        ref = sample.get("image_ref")
        if ref:
            rel = ref.removeprefix("datasets/hallusionbench/images/")
            target = images_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(_TINY_PNG)
    return bundle, pack_dir, images_root


class TestHallusionWebBridge(unittest.TestCase):
    def test_precomputed_artifacts_fast_path(self) -> None:
        from worker.detect_hallusion import run_hallusion_detection

        with tempfile.TemporaryDirectory() as tmp:
            bundle, pack_dir, images_root = _build_fixture_bundle(Path(tmp))
            result = run_hallusion_detection(
                bundle,
                backend="single_sample",
                artifacts_dir=pack_dir,
                images_root=images_root,
            )
            self.assertEqual(result["detector_id"], "hallusion-detect-single-v1")
            self.assertEqual(result["hallusion_backend"], "single_sample")
            self.assertEqual(result["errors"], [])
            self.assertIn("vcd_report", result["run_summary"])
            self.assertIn("selective_mitigation", result["run_summary"])
            self.assertEqual(len(result["rows"]), len(bundle["samples"]))

            by_id = {row["sample_id"]: row for row in result["rows"]}
            # Every finding must strictly have 4 contract keys.
            for row in result["rows"]:
                self.assertIsNone(row["error"])
                for finding in row["findings"]:
                    self.assertEqual(set(finding.keys()), {"detector_id", "claim", "verdict", "evidence"})
                audit = row["audit"]
                self.assertIn("p_hallucination", audit)
                self.assertIn("risk_band", audit)
                self.assertIn("cause_prediction", audit)
                self.assertIn("signals", audit)
                self.assertIn("ocr_evidence", audit)
                self.assertIn("d1_pair", audit)
                self.assertIn("mitigation_routing", audit)
                self.assertIn("data_quality_flag", audit)
                self.assertFalse(audit["degraded_mode"])

            # Check paired_audit backend switches detector_id cleanly.
            paired_res = run_hallusion_detection(
                bundle,
                backend="paired_audit",
                artifacts_dir=pack_dir,
                images_root=images_root,
            )
            self.assertEqual(paired_res["detector_id"], "hallusion-detect-paired-v1")
            self.assertEqual(paired_res["hallusion_backend"], "paired_audit")
            self.assertTrue(any(row["audit"]["p_hallucination"] is not None for row in by_id.values()))

    def test_degraded_mode_without_precomputed_artifacts(self) -> None:
        from worker.detect_hallusion import run_hallusion_detection

        with tempfile.TemporaryDirectory() as tmp:
            bundle, _, images_root = _build_fixture_bundle(Path(tmp))
            result = run_hallusion_detection(
                bundle,
                backend="single_sample",
                artifacts_dir=None,
                images_root=images_root,
            )
            self.assertEqual(result["detector_id"], "hallusion-detect-single-v1")
            self.assertEqual(result["errors"], [])
            self.assertEqual(len(result["rows"]), len(bundle["samples"]))
            for row in result["rows"]:
                self.assertIsNone(row["error"])
                audit = row["audit"]
                self.assertTrue(audit["degraded_mode"])
                self.assertEqual(audit["degraded_reason"], "missing_perturb_or_probs")
                self.assertIsNone(audit["p_hallucination"])
                self.assertEqual(audit["risk_band"], "excluded")
                for finding in row["findings"]:
                    self.assertEqual(set(finding.keys()), {"detector_id", "claim", "verdict", "evidence"})

    def test_v0_sample_passes_through_without_visual_error(self) -> None:
        from worker.detect_hallusion import run_hallusion_detection

        with tempfile.TemporaryDirectory() as tmp:
            bundle, _, images_root = _build_fixture_bundle(Path(tmp))
            v0_ids = [
                s["sample_id"]
                for s in bundle["samples"]
                if s["metadata"].get("visual_input") == 0 or s["image_ref"] is None
            ]
            self.assertGreater(len(v0_ids), 0)
            result = run_hallusion_detection(
                bundle,
                backend="single_sample",
                sample_ids=v0_ids,
                artifacts_dir=None,
                images_root=images_root,
            )
            self.assertEqual(result["errors"], [])
            self.assertEqual(len(result["rows"]), len(v0_ids))
            for row in result["rows"]:
                self.assertIsNone(row["error"])
                self.assertTrue(row["audit"]["v0_text_only"])

    def test_image_serving_blocks_path_traversal(self) -> None:
        from worker.detect_hallusion import ImageUnavailable, read_verified_hallusion_image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle, _, images_root = _build_fixture_bundle(root)
            secret = root / "secret.png"
            secret.write_bytes(_TINY_PNG)

            # Valid visual sample works.
            visual_sample = next(s for s in bundle["samples"] if s["image_ref"])
            ok = read_verified_hallusion_image(bundle, visual_sample["sample_id"], images_root)
            self.assertEqual(ok["content_type"], "image/png")
            self.assertEqual(base64.b64decode(ok["data"]), _TINY_PNG)

            # Path traversal via .. MUST be rejected.
            bad_bundle = deepcopy(bundle)
            bad_sample = next(s for s in bad_bundle["samples"] if s["image_ref"])
            bad_sample["image_ref"] = "../secret.png"
            with self.assertRaises(ImageUnavailable):
                read_verified_hallusion_image(bad_bundle, bad_sample["sample_id"], images_root)

            # Absolute path MUST be rejected.
            bad_sample["image_ref"] = str(secret)
            with self.assertRaises(ImageUnavailable):
                read_verified_hallusion_image(bad_bundle, bad_sample["sample_id"], images_root)

            # Missing file MUST be rejected.
            bad_sample["image_ref"] = "datasets/hallusionbench/images/VD/ocr/does_not_exist.png"
            with self.assertRaises(ImageUnavailable):
                read_verified_hallusion_image(bad_bundle, bad_sample["sample_id"], images_root)

    def test_anti_leakage_ignores_reference_field(self) -> None:
        from worker.detect_hallusion import run_hallusion_detection

        with tempfile.TemporaryDirectory() as tmp:
            bundle, pack_dir, images_root = _build_fixture_bundle(Path(tmp))
            clean = run_hallusion_detection(
                bundle, backend="single_sample", artifacts_dir=pack_dir, images_root=images_root
            )
            mutated = deepcopy(bundle)
            for sample in mutated["samples"]:
                sample["reference"] = "0" if sample.get("reference") == "1" else "1"
            after = run_hallusion_detection(
                mutated, backend="single_sample", artifacts_dir=pack_dir, images_root=images_root
            )
            self.assertEqual(clean, after)

            clean_deg = run_hallusion_detection(
                bundle, backend="single_sample", artifacts_dir=None, images_root=images_root
            )
            after_deg = run_hallusion_detection(
                mutated, backend="single_sample", artifacts_dir=None, images_root=images_root
            )
            self.assertEqual(clean_deg, after_deg)

    def test_cli_run_dir_auto_discovery_and_image_mode(self) -> None:
        from contextlib import redirect_stdout
        import io
        from worker.detect_hallusion import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle, pack_dir, images_root = _build_fixture_bundle(root)
            run_dir = root / "hb-web-demo"
            run_dir.mkdir()
            (run_dir / "hallusion-artifacts.json").write_text(
                json.dumps({"artifacts_dir": str(pack_dir), "images_root": str(images_root)}),
                encoding="utf-8",
            )
            # Bundle in a separate temp folder simulates pilot-detect.js copying bundle.json to tmpdir.
            bundle_path = root / "copied_bundle.json"
            bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
            sel_path = root / "sel.json"
            visual_sample = next(s for s in bundle["samples"] if s["image_ref"])
            sel_path.write_text(json.dumps([visual_sample["sample_id"]]), encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                main(["--bundle", str(bundle_path), "--run-dir", str(run_dir), "--selection", str(sel_path)])
            out = json.loads(buf.getvalue())
            self.assertEqual(len(out["rows"]), 1)
            self.assertFalse(out["rows"][0]["audit"]["degraded_mode"])

            img_buf = io.StringIO()
            with redirect_stdout(img_buf):
                main(["--bundle", str(bundle_path), "--run-dir", str(run_dir), f"--image={visual_sample['sample_id']}"])
            img_out = json.loads(img_buf.getvalue())
            self.assertEqual(img_out["content_type"], "image/png")

    def test_register_hallusion_web_run_writes_valid_bundle_and_safe_images(self) -> None:
        from worker.datasets import validate_run_bundle
        from worker.detect_hallusion import read_verified_hallusion_image
        from worker.hallusion.register_web_runs import register_hallusion_web_run

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, pack_dir, images_root = _build_fixture_bundle(root)
            out_root = root / "runs"
            run_dir = register_hallusion_web_run(
                pack_dir,
                images_root,
                out_root,
                slug="smolvlm2",
            )
            self.assertEqual(run_dir.name, "hb-web-smolvlm2")
            bundle_path = run_dir / "run-bundle.json"
            manifest_path = run_dir / "hallusion-artifacts.json"
            self.assertTrue(bundle_path.is_file())
            self.assertTrue(manifest_path.is_file())

            bundle = validate_run_bundle(json.loads(bundle_path.read_text(encoding="utf-8")))
            self.assertEqual(bundle["run_id"], "hb-web-smolvlm2")
            self.assertEqual(bundle["dataset"]["id"], "hallusionbench")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(Path(manifest["artifacts_dir"]).resolve(), pack_dir.resolve())

            visual_sample = next(s for s in bundle["samples"] if s["image_ref"])
            img = read_verified_hallusion_image(bundle, visual_sample["sample_id"], run_dir / "images")
            self.assertEqual(img["content_type"], "image/png")

    def test_review_fixes_d1_schema_dedup_degraded_ocr_hub_images_and_model_identity(self) -> None:
        from worker.detect_hallusion import _discover_sidecar_paths, run_hallusion_detection
        from worker.hallusion.ocr_check import OcrLine

        class FakeOcrBackend:
            def extract(self, image_path: Path):
                return [OcrLine(text="42", confidence=0.98, bbox=[[0, 0], [10, 0], [10, 10], [0, 10]])]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bundle, pack_dir, images_root = _build_fixture_bundle(root)

            # Important #1 & #2: real d1_results.jsonl uses invariant_flag + reasons (no status),
            # and detector_paired_audit.jsonl already embeds hb-ocr-evidence + hb-d1-edit-invariance.
            ocr_sample = next(
                s for s in bundle["samples"]
                if s["metadata"].get("visual_input") == 2 and s["metadata"].get("subcategory") in {"ocr", "table"}
            )
            d1_finding = {
                "detector_id": "hb-d1-edit-invariance",
                "claim": "Answer unchanged across edited pair.",
                "verdict": "contradicted",
                "evidence": "same answer",
            }
            ocr_finding = {
                "detector_id": "hb-ocr-evidence",
                "claim": "OCR evidence checked.",
                "verdict": "contradicted",
                "evidence": "42 (conf=0.95)",
            }
            (pack_dir / "d1_results.jsonl").write_text(
                json.dumps({
                    "run_id": "hb-fixture-smolvlm2-001",
                    "pair_key": ocr_sample["metadata"]["pair_key"],
                    "verdict": "contradicted",
                    "invariant_flag": 1,
                    "reasons": [],
                    "comparisons": [{"sample_ids": [ocr_sample["sample_id"]], "verdict": "contradicted"}],
                    "finding": d1_finding,
                }) + "\n",
                encoding="utf-8",
            )
            det_rows = [
                json.loads(line)
                for line in (pack_dir / "detector_paired_audit.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for row in det_rows:
                if row["sample_id"] == ocr_sample["sample_id"]:
                    row["findings"] = list(row["findings"]) + [d1_finding, ocr_finding]
            (pack_dir / "detector_paired_audit.jsonl").write_text(
                "\n".join(json.dumps(r) for r in det_rows) + "\n", encoding="utf-8"
            )

            res = run_hallusion_detection(
                bundle, backend="paired_audit", sample_ids=[ocr_sample["sample_id"]],
                artifacts_dir=pack_dir, images_root=images_root,
            )
            row0 = res["rows"][0]
            # Issue #1: invariant_flag must be populated (1), not None.
            self.assertEqual(row0["audit"]["d1_pair"]["invariant_flag"], 1)
            self.assertEqual(row0["audit"]["d1_pair"]["status"], "evaluated")
            self.assertEqual(row0["audit"]["d1_pair"]["reasons"], [])
            # Issue #2: no duplicate hb-ocr-evidence or hb-d1-edit-invariance findings.
            det_ids = [f["detector_id"] for f in row0["findings"]]
            self.assertEqual(det_ids.count("hb-ocr-evidence"), 1)
            self.assertEqual(det_ids.count("hb-d1-edit-invariance"), 1)

            # Issue #3: degraded mode runs OCR with backend and discovers hub-images/.
            hub_run = root / "hub-run"
            (hub_run / "hub-images").mkdir(parents=True)
            _, disc_img = _discover_sidecar_paths(hub_run)
            self.assertEqual(disc_img, hub_run / "hub-images")

            deg = run_hallusion_detection(
                bundle, backend="single_sample", artifacts_dir=None,
                images_root=images_root, ocr_backend=FakeOcrBackend(),
            )
            deg_by_id = {r["sample_id"]: r for r in deg["rows"]}
            self.assertIsNotNone(deg_by_id[ocr_sample["sample_id"]]["audit"]["ocr_evidence"])
            # Also verify degraded D1 exposes invariant_flag (not always None).
            self.assertTrue(any(
                r["audit"]["d1_pair"] is not None and r["audit"]["d1_pair"].get("invariant_flag") in {0, 1}
                for r in deg["rows"]
            ))

            # Issue #5: mismatched model_id in vcd_report.json must raise ValueError.
            (pack_dir / "vcd_report.json").write_text(
                json.dumps({"model": {"id": "wrong/other-model", "revision": "deadbeef"}, "overall": {}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "model_id"):
                run_hallusion_detection(
                    bundle, backend="single_sample", artifacts_dir=pack_dir, images_root=images_root
                )

    def test_unseen_paired_hub_dataset_infers_d1_pair_and_resolves_hub_images(self) -> None:
        from worker.detect_hallusion import read_verified_hallusion_image, run_hallusion_detection

        tiny_png = (
            b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
            b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc`\x00\x00"
            b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
        )
        with tempfile.TemporaryDirectory() as tmp:
            hub_dir = Path(tmp) / "hub-images"
            hub_dir.mkdir(parents=True)
            (hub_dir / "hf-0000.png").write_bytes(tiny_png)
            (hub_dir / "hf-0001.png").write_bytes(tiny_png)
            bundle = {
                "schema_version": "1.0",
                "run_id": "web-unseen-paired",
                "source": "worker",
                "status": "completed",
                "progress": {"requested": 2, "outputs": 2},
                "benchmark": None,
                "model": {"id": "HuggingFaceTB/SmolVLM2-2.2B-Instruct", "label": "SmolVLM2", "revision": "rev1"},
                "dataset": {"id": "customorg/MMVP-Contrast", "label": "MMVP Contrast", "revision": "sha256:test"},
                "samples": [
                    {
                        "sample_id": "hf-0000",
                        "question": "Is the butterfly facing left?",
                        "image_ref": "hub-images/hf-0000.png",
                        "reference": "yes",
                        "response": "Yes.",
                        "status": "completed",
                        "evaluation": None,
                        "findings": [],
                        "metadata": {"pair_key": "pair-01", "hub_protocol": "yes-no"},
                    },
                    {
                        "sample_id": "hf-0001",
                        "question": "Is the butterfly facing left?",
                        "image_ref": "hub-images/hf-0001.png",
                        "reference": "no",
                        "response": "Yes.",
                        "status": "completed",
                        "evaluation": None,
                        "findings": [],
                        "metadata": {"pair_key": "pair-01", "hub_protocol": "yes-no"},
                    },
                ],
            }
            img = read_verified_hallusion_image(bundle, "hf-0000", hub_dir)
            self.assertEqual(img["content_type"], "image/png")

            res = run_hallusion_detection(bundle, backend="paired_audit", artifacts_dir=None, images_root=hub_dir, enable_ocr=False)
            self.assertEqual(len(res["rows"]), 2)
            d1 = res["rows"][0]["audit"]["d1_pair"]
            self.assertIsNotNone(d1)
            self.assertEqual(d1["verdict"], "contradicted")
            self.assertEqual(d1["invariant_flag"], 1)


if __name__ == "__main__":
    unittest.main()
