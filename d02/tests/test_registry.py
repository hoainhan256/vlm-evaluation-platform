"""Unit tests for worker.d02.registry."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from d02.worker.registry import SourceEntry, SourceRegistry


class TestSourceRegistry(unittest.TestCase):
    def test_register_save_load_and_missing_versions_marked_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_file = tmp_path / "dummy.json"
            data_file.write_text("[]", encoding="utf-8")

            entry = SourceEntry.from_dict(
                {
                    "source_id": "src-1",
                    "adapter": "mmhal_inference",
                    "source_path": str(data_file),
                    "dataset_id": "mmhal",
                    "run_id": "run-001",
                }
            )
            self.assertEqual(entry.dataset_version, "unknown")
            self.assertEqual(entry.model_revision, "unknown")
            self.assertEqual(entry.file_type, "json")

            reg = SourceRegistry([entry])
            out_path = tmp_path / "registry.json"
            reg.save(out_path)

            loaded = SourceRegistry.load(out_path)
            self.assertEqual(len(loaded.list_entries()), 1)
            self.assertEqual(loaded.get("src-1").run_id, "run-001")

    def test_duplicate_source_id_rejected_by_default(self) -> None:
        entry = SourceEntry(source_id="dup", adapter="run_bundle", source_path="a.json", file_type="json")
        reg = SourceRegistry([entry])
        with self.assertRaises(ValueError):
            reg.register(entry)
        reg.register(entry, overwrite=True)
        self.assertEqual(len(reg.list_entries()), 1)


if __name__ == "__main__":
    unittest.main()
