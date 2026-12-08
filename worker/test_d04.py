"""Independent unit tests for the D04 worker integration."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from worker.d04 import (
    D04Error,
    DetectorExecutionError,
    process_bundle,
    process_bundle_file,
)


def make_finding(verdict: str, detector_id: str = "d03-false-premise-detector") -> dict[str, str]:
    """Return a valid finding for isolated worker tests."""
    return {
        "detector_id": detector_id,
        "claim": "The sample claim",
        "verdict": verdict,
        "evidence": "Test evidence from the fake detector.",
    }


def make_bundle() -> dict:
    """Build a small bundle without relying on the shared demo fixture."""
    return {
        "schema_version": "1.0",
        "run_id": "d04-test-run",
        "source": "synthetic_demo",
        "model": {"id": "m", "label": "Model"},
        "dataset": {"id": "ds", "label": "Dataset"},
        "status": "completed",
        "progress": {"requested": 3, "outputs": 2},
        "benchmark": None,
        "samples": [
            {
                "sample_id": "done-1", "question": "Question?", "image_ref": None,
                "reference": "Reference", "metadata": {"owner": "other"},
                "status": "completed", "response": "Answer", "evaluation": None,
                "findings": [make_finding("supported", "other-detector")],
            },
            {
                "sample_id": "done-2", "question": "Question 2?", "image_ref": "img-ref",
                "reference": None, "metadata": {}, "status": "completed", "response": "Answer 2",
                "evaluation": {"protocol": "p", "result": {"x": 1}}, "findings": [],
            },
            {
                "sample_id": "pending", "question": "Question 3?", "image_ref": None,
                "reference": None, "metadata": {}, "status": "running", "response": None,
                "evaluation": None, "findings": [],
            },
        ],
    }


class D04Tests(unittest.TestCase):
    """Verify selection, contract handling, safety, and file output."""

    def test_calls_detector_for_completed_non_empty_response(self) -> None:
        detector = Mock(return_value=[make_finding("supported")])
        bundle = make_bundle()
        result = process_bundle(bundle, detector=detector)
        self.assertEqual(detector.call_count, 2)
        detector.assert_any_call(bundle["samples"][0], detector_id="d03-false-premise-detector")
        self.assertEqual(result.processed_sample_ids, ["done-1", "done-2"])

    def test_processes_only_selected_sample_ids(self) -> None:
        detector = Mock(return_value=[make_finding("supported")])
        result = process_bundle(make_bundle(), ["done-2"], detector=detector)
        detector.assert_called_once()
        self.assertEqual(result.processed_sample_ids, ["done-2"])
        self.assertEqual(result.not_selected_sample_ids, ["done-1", "pending"])

    def test_does_not_call_detector_for_incomplete_sample(self) -> None:
        detector = Mock(return_value=[])
        result = process_bundle(make_bundle(), ["pending"], detector=detector)
        detector.assert_not_called()
        self.assertEqual(result.missing_inference_sample_ids, ["pending"])

    def test_does_not_call_detector_for_empty_or_non_string_response(self) -> None:
        bundle = make_bundle()
        bundle["samples"][0]["response"] = "  "
        bundle["samples"][1]["response"] = {"text": "answer"}
        detector = Mock(return_value=[])
        result = process_bundle(bundle, detector=detector)
        detector.assert_not_called()
        self.assertEqual(result.missing_inference_sample_ids, ["done-1", "done-2", "pending"])

    def test_missing_response_is_classified_as_missing_inference(self) -> None:
        bundle = make_bundle()
        del bundle["samples"][0]["response"]
        detector = Mock(return_value=[])
        result = process_bundle(bundle, ["done-1"], detector=detector)
        detector.assert_not_called()
        self.assertEqual(result.missing_inference_sample_ids, ["done-1"])

    def test_returns_selected_sample_ids_missing_inference(self) -> None:
        result = process_bundle(make_bundle(), ["pending"])
        self.assertEqual(result.missing_inference_sample_ids, ["pending"])
        self.assertEqual(result.skipped_sample_ids, ["pending"])

    def test_saves_supported_finding(self) -> None:
        result = process_bundle(make_bundle(), ["done-1"], detector=Mock(return_value=[make_finding("supported")]))
        self.assertEqual(result.bundle["samples"][0]["findings"][-1]["verdict"], "supported")

    def test_saves_contradicted_finding(self) -> None:
        result = process_bundle(make_bundle(), ["done-1"], detector=Mock(return_value=[make_finding("contradicted")]))
        self.assertEqual(result.bundle["samples"][0]["findings"][-1]["verdict"], "contradicted")

    def test_saves_uncertain_finding(self) -> None:
        result = process_bundle(make_bundle(), ["done-1"], detector=Mock(return_value=[make_finding("uncertain")]))
        self.assertEqual(result.bundle["samples"][0]["findings"][-1]["verdict"], "uncertain")

    def test_preserves_findings_from_other_detectors(self) -> None:
        result = process_bundle(make_bundle(), ["done-1"], detector=Mock(return_value=[make_finding("uncertain")]))
        findings = result.bundle["samples"][0]["findings"]
        self.assertEqual([f["detector_id"] for f in findings], ["other-detector", "d03-false-premise-detector"])

    def test_rerun_replaces_own_findings_without_duplication(self) -> None:
        first = process_bundle(make_bundle(), ["done-1"], detector=Mock(return_value=[make_finding("supported")]))
        second = process_bundle(first.bundle, ["done-1"], detector=Mock(return_value=[make_finding("contradicted")]))
        findings = second.bundle["samples"][0]["findings"]
        self.assertEqual(len(findings), 2)
        self.assertEqual(findings[-1]["verdict"], "contradicted")

    def test_does_not_mutate_input_bundle(self) -> None:
        bundle = make_bundle()
        before = copy.deepcopy(bundle)
        process_bundle(bundle, detector=Mock(return_value=[make_finding("supported")]))
        self.assertEqual(bundle, before)

    def test_missing_or_duplicate_sample_id_is_rejected(self) -> None:
        missing = make_bundle()
        del missing["samples"][0]["sample_id"]
        with self.assertRaisesRegex(D04Error, "sample_id"):
            process_bundle(missing)
        duplicate = make_bundle()
        duplicate["samples"][1]["sample_id"] = "done-1"
        with self.assertRaisesRegex(D04Error, "Duplicate sample_id"):
            process_bundle(duplicate)

    def test_selected_unknown_sample_id_is_rejected(self) -> None:
        with self.assertRaisesRegex(D04Error, "does not exist"):
            process_bundle(make_bundle(), ["unknown"])

    def test_detector_failure_raises_without_returning_partial_result(self) -> None:
        detector = Mock(side_effect=[ [make_finding("supported")], RuntimeError("detector offline") ])
        bundle = make_bundle()
        with self.assertRaisesRegex(DetectorExecutionError, "done-2"):
            process_bundle(bundle, detector=detector)
        self.assertEqual(bundle["samples"][0]["findings"], [make_finding("supported", "other-detector")])

    def test_preserves_fields_outside_d04(self) -> None:
        bundle = make_bundle()
        expected = copy.deepcopy(bundle)
        result = process_bundle(bundle, ["done-1"], detector=Mock(return_value=[make_finding("supported")]))
        for field in ("response", "reference", "evaluation", "metadata"):
            self.assertEqual(result.bundle["samples"][0][field], expected["samples"][0][field])
        for field in ("benchmark", "run_id", "model", "dataset", "progress"):
            self.assertEqual(result.bundle[field], expected[field])

    def test_writes_separate_output_and_preserves_source(self) -> None:
        bundle = make_bundle()
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            destination = Path(directory) / "out" / "result.json"
            source.write_text(json.dumps(bundle), encoding="utf-8")
            source_before = source.read_bytes()
            result = process_bundle_file(source, destination, detector=Mock(return_value=[make_finding("supported")]))
            self.assertEqual(source.read_bytes(), source_before)
            self.assertTrue(destination.is_file())
            self.assertEqual(json.loads(destination.read_text(encoding="utf-8")), result.bundle)

    def test_rejects_output_path_equal_to_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            source.write_text(json.dumps(make_bundle()), encoding="utf-8")
            with self.assertRaisesRegex(D04Error, "different"):
                process_bundle_file(source, source)

    def test_detector_failure_does_not_write_output(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.json"
            destination = Path(directory) / "out.json"
            source.write_text(json.dumps(make_bundle()), encoding="utf-8")
            detector = Mock(side_effect=RuntimeError("failed"))
            with self.assertRaises(DetectorExecutionError):
                process_bundle_file(source, destination, detector=detector)
            self.assertFalse(destination.exists())


if __name__ == "__main__":
    unittest.main()
