"""Unit tests for validation, normalization, and inventory eligibility."""

from __future__ import annotations

import unittest

from d02.worker.adapters.base import RawRecord
from d02.worker.inventory import evaluate_eligibility
from d02.worker.normalize import normalize_record
from d02.worker.registry import SourceEntry
from d02.worker.validate import validate_raw_record


class TestValidationAndNormalization(unittest.TestCase):
    def setUp(self) -> None:
        self.source = SourceEntry(
            source_id="src-test",
            adapter="tabular",
            source_path="fake.json",
            file_type="json",
            dataset_id="ds-1",
            model_id="m-1",
            run_id="run-1",
        )

    def test_missing_required_fields_and_invalid_status(self) -> None:
        raw = RawRecord(
            source_id="src-test",
            original_source_path="fake.json",
            run_id="run-1",
            sample_id="",
            question=None,
            response="",
            inference_status="WEIRD_STATUS",
        )
        outcome = validate_raw_record(raw)
        self.assertIn("missing_sample_id", outcome.errors)
        self.assertIn("missing_question", outcome.errors)
        self.assertIn("invalid_inference_status", outcome.errors)
        self.assertIn("missing_metadata", outcome.warnings)
        self.assertIn("missing_reference", outcome.warnings)

    def test_completed_without_response_is_error_and_queued_is_kept_ineligible(self) -> None:
        completed_empty = RawRecord(
            source_id="src-test",
            original_source_path="fake.json",
            run_id="run-1",
            sample_id="s1",
            question="What is this?",
            response=None,
            inference_status="completed",
            metadata={"modality": "text_only"},
        )
        norm_err = normalize_record(completed_empty, self.source)
        evaluate_eligibility(norm_err)
        self.assertIn("missing_response_for_completed_run", norm_err["validation_errors"])
        self.assertFalse(norm_err["eligible_for_annotation"])

        queued = RawRecord(
            source_id="src-test",
            original_source_path="fake.json",
            run_id="run-1",
            sample_id="s2",
            question="What is this?",
            response=None,
            inference_status="queued",
            metadata={"modality": "text_only"},
        )
        norm_q = normalize_record(queued, self.source)
        evaluate_eligibility(norm_q)
        self.assertEqual(norm_q["inference_status"], "queued")
        self.assertEqual(norm_q["image_verification_status"], "not_applicable")
        self.assertFalse(norm_q["eligible_for_annotation"])
        self.assertIn("inference_status_is_queued", norm_q["ineligible_reasons"])


if __name__ == "__main__":
    unittest.main()
