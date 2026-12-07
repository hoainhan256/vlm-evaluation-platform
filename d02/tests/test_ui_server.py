"""Tests for the local auto-loading annotator HTTP server."""

from __future__ import annotations

import json
import threading
import unittest
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

from PIL import Image

from d02.worker.annotation import export_annotation_template
from d02.worker.adapters.base import RawRecord
from d02.worker.image_identity import resolve_image_identity
from d02.worker.inventory import build_inventory, save_inventory
from d02.worker.normalize import normalize_record
from d02.worker.registry import SourceEntry, SourceRegistry
from d02.worker.ui_server import _resolve_safe_image, create_server


class TestAnnotatorUiServer(unittest.TestCase):
    def test_image_resolver_ignores_non_images(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp).resolve()
            manifest = workspace / "manifest.json"
            manifest.write_text("{}", encoding="utf-8")
            for ref in (manifest.name, str(manifest)):
                with self.subTest(ref=ref):
                    self.assertIsNone(_resolve_safe_image(ref, workspace, [workspace]))

    def test_image_resolver_keeps_basename_lookup_within_registered_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp).resolve()
            workspace = parent / "workspace"
            workspace.mkdir()
            outside = parent / "outside.png"
            outside.touch()
            try:
                (workspace / "linked.png").symlink_to(outside)
            except OSError as exc:
                self.skipTest(f"Creating symbolic links is unavailable: {exc}")
            self.assertIsNone(_resolve_safe_image("linked.png", workspace, [workspace]))

    def test_auto_loads_bundle_serves_safe_image_and_saves_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            img_dir = work / "MMHalBench" / "images"
            img_dir.mkdir(parents=True)
            img_path = img_dir / "sample_pic.png"
            Image.new("RGB", (32, 32), color=(20, 120, 200)).save(img_path)

            src = SourceEntry(
                source_id="src-ui",
                adapter="run_bundle",
                source_path=str(work / "bundle.json"),
                file_type="json",
                dataset_id="mmhal",
                model_id="qwen3",
                run_id="run-ui-1",
                image_root=str(img_dir),
            )
            SourceRegistry([src]).save(work / "source_registry.json")

            rec = normalize_record(
                RawRecord(
                    source_id="src-ui",
                    original_source_path=src.source_path,
                    run_id="run-ui-1",
                    sample_id="s1",
                    image_ref="sample_pic.png",
                    question="What color?",
                    response="Blue.",
                    reference="Blue",
                    inference_status="completed",
                    metadata={"question_type": "attribute"},
                ),
                src,
            )
            resolve_image_identity(rec, source=src)
            build_inventory([rec])
            save_inventory([rec], work / "sample_inventory.jsonl")
            export_annotation_template([rec], csv_path=work / "annotation_template.csv")

            server = create_server(workspace_dir=work, host="127.0.0.1", port=0)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_address[1]}"
                html = urlopen(f"{base}/").read().decode("utf-8")
                self.assertIn("D02", html)

                bundle = json.loads(urlopen(f"{base}/api/bundle").read().decode("utf-8"))
                self.assertEqual(len(bundle["rows"]), 1)
                self.assertEqual(bundle["rows"][0]["reference"], "Blue")

                img_bytes = urlopen(f"{base}/api/image?ref=sample_pic.png").read()
                self.assertGreater(len(img_bytes), 20)

                csv_payload = (
                    "annotation_id,sample_id,run_id,label,reason,evidence,annotator_id\n"
                    "ann::run-ui-1::s1,s1,run-ui-1,correct,Khớp màu xanh,Ảnh màu xanh dương,tester\n"
                )
                req = Request(
                    f"{base}/api/save",
                    data=json.dumps({"filename": "annotations_import.csv", "csv_text": csv_payload}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                saved = json.loads(urlopen(req).read().decode("utf-8"))
                self.assertTrue(Path(saved["saved_path"]).is_file())
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
