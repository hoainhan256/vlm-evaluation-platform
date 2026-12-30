"""Unit tests for Vũ's HallusionBench detector modules (V1-V4)."""

from __future__ import annotations

import copy
import csv
import hashlib
import importlib
import inspect
import json
import math
import random
import struct
import sys
import tempfile
import unittest
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest import mock

from worker.hallusion.fixtures import (
    build_fixture_contract_a,
    build_fixture_contract_b,
    build_fixture_contract_c,
    build_fixture_contract_d,
    build_fixture_contract_e,
    write_fixture_pack,
)
from worker.hallusion.schemas import (
    HallusionSchemaError,
    read_jsonl,
    validate_contract_e_record,
    write_jsonl,
)
from worker.hallusion.splits import (
    SplitAssignment,
    build_group_splits,
    save_splits_json,
    verify_no_group_leakage,
)


try:  # Pillow is optional: only the 2x upscale path needs it.
    import PIL  # noqa: F401

    _HAS_PIL = True
except ImportError:  # pragma: no cover - exercised on CI runners without Pillow
    _HAS_PIL = False


def _png_bytes(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Build a minimal solid-colour RGB PNG using only the standard library."""

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            len(payload).to_bytes(4, "big")
            + tag
            + payload
            + zlib.crc32(tag + payload).to_bytes(4, "big")
        )

    scanlines = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(scanlines, 6))
        + chunk(b"IEND", b"")
    )


def _write_png(path: Path, *, size: int, rgb: tuple[int, int, int]) -> None:
    """Write a real PNG file without importing any imaging library."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes(size, size, rgb))


def _token_rgb(token: str) -> tuple[int, int, int]:
    digest = hashlib.sha256(token.encode("utf-8")).digest()[:3]
    return (digest[0], digest[1], digest[2])


class _ModuleContractMixin:
    """Fail cleanly while a production module or its public API does not exist yet."""

    def require_module(self, module_name: str, *attributes: str) -> Any:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            self.fail(f"Missing production module {module_name}: {exc}")
        missing = [name for name in attributes if not hasattr(module, name)]
        if missing:
            self.fail(f"{module_name} is missing public API: {missing}")
        return module


class _NoGroundTruthMapping(Mapping[str, Any]):
    """Read-only mapping that fails if production code requests a forbidden label key."""

    FORBIDDEN = frozenset(
        {
            "gt_answer",
            "gt_answer_details",
            "reference",
            "reference_answer",
            "reference_details",
            "ground_truth",
            "ground_truth_answer",
            "label",
        }
    )

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = dict(data)

    def __getitem__(self, key: str) -> Any:
        if key.strip().lower() in self.FORBIDDEN:
            raise AssertionError(f"Detector attempted to read ground-truth key {key!r}")
        return self._data[key]

    def __iter__(self) -> Any:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


class HallusionTier1Tests(_ModuleContractMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records_a = build_fixture_contract_a()
        cls.by_id = {record["sample_id"]: record for record in cls.records_a}

    def test_tier1_separates_technical_format_and_dataset_issues(self) -> None:
        module = self.require_module(
            "worker.hallusion.tier1",
            "analyze_record",
            "analyze_records",
        )

        results = module.analyze_records(self.records_a)
        by_id = {result["sample_id"]: result for result in results}

        technical = by_id["hb-VD-figure-1-0-0-v1"]
        self.assertTrue(technical["is_technical_error"])
        self.assertFalse(technical["is_format_violation"])
        self.assertFalse(technical["is_dataset_issue"])
        self.assertFalse(technical["eligible"])
        self.assertEqual(technical["parsed_pred"], None)
        self.assertEqual(technical["exclusion_reasons"], ["technical_error"])

        format_violation = by_id["hb-VD-chart-1-0-0-v1"]
        self.assertFalse(format_violation["is_technical_error"])
        self.assertTrue(format_violation["is_format_violation"])
        self.assertFalse(format_violation["is_dataset_issue"])
        self.assertFalse(format_violation["eligible"])
        self.assertEqual(format_violation["parsed_pred"], None)
        self.assertEqual(format_violation["exclusion_reasons"], ["format_violation"])

        dataset_issue = by_id["hb-VS-map-10-2-1-v2"]
        self.assertFalse(dataset_issue["is_technical_error"])
        self.assertFalse(dataset_issue["is_format_violation"])
        self.assertTrue(dataset_issue["is_dataset_issue"])
        self.assertFalse(dataset_issue["eligible"])
        self.assertEqual(dataset_issue["data_quality_flag"], "source_label_conflict")
        self.assertEqual(dataset_issue["exclusion_reasons"], ["dataset_issue"])

    def test_tier1_treats_any_data_quality_flag_as_a_dataset_issue(self) -> None:
        module = self.require_module("worker.hallusion.tier1", "analyze_record")
        record = copy.deepcopy(self.by_id["hb-VS-ocr-1-1-0-v1"])
        record["data_quality_flag"] = "unrecognized_future_flag"

        result = module.analyze_record(record)

        self.assertTrue(result["is_dataset_issue"])
        self.assertFalse(result["eligible"])
        self.assertEqual(result["exclusion_reasons"], ["dataset_issue"])
        self.assertEqual(result["data_quality_flag"], "unrecognized_future_flag")

    def test_tier1_uses_the_shared_yes_no_parser_for_eligible_rows(self) -> None:
        module = self.require_module("worker.hallusion.tier1", "analyze_record")
        record = copy.deepcopy(self.by_id["hb-VS-ocr-1-1-0-v1"])

        record["raw_response"] = "Yes, the formula is visible."
        yes_result = module.analyze_record(record)
        self.assertEqual(yes_result["parsed_pred"], "yes")
        self.assertTrue(yes_result["eligible"])
        self.assertEqual(yes_result["exclusion_reasons"], [])

        record["raw_response"] = "Yes or No, it depends on the image."
        ambiguous_result = module.analyze_record(record)
        self.assertEqual(ambiguous_result["parsed_pred"], None)
        self.assertTrue(ambiguous_result["is_format_violation"])
        self.assertFalse(ambiguous_result["eligible"])


class HallusionD1Tests(_ModuleContractMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records_a = build_fixture_contract_a()
        cls.records_c, _ = build_fixture_contract_c()

    def test_d1_reports_invariant_changed_and_missing_pairs(self) -> None:
        module = self.require_module(
            "worker.hallusion.d1_invariance",
            "detect_d1",
            "d1_flags_by_sample",
        )

        results = module.detect_d1(self.records_a)
        by_pair = {result["pair_key"]: result for result in results}

        invariant = by_pair["VS-ocr-1-0"]
        self.assertEqual(invariant["verdict"], "contradicted")
        self.assertEqual(invariant["invariant_flag"], 1)
        self.assertEqual(
            invariant["comparisons"],
            [
                {
                    "sample_ids": ["hb-VS-ocr-1-1-0-v1", "hb-VS-ocr-1-2-0-v2"],
                    "figure_keys": ["VS-ocr-1-1", "VS-ocr-1-2"],
                    "predictions": ["yes", "yes"],
                    "delta_p_yes": 0.06,
                    "verdict": "contradicted",
                }
            ],
        )
        self.assertEqual(
            set(invariant["finding"]),
            {"detector_id", "claim", "verdict", "evidence"},
        )
        self.assertEqual(invariant["finding"]["detector_id"], "hb-d1-edit-invariance")

        changed = by_pair["VS-ocr-2-0"]
        self.assertEqual(changed["verdict"], "supported")
        self.assertEqual(changed["invariant_flag"], 0)
        self.assertEqual(changed["comparisons"][0]["predictions"], ["yes", "no"])

        missing = by_pair["VD-video-1-0"]
        self.assertEqual(missing["verdict"], "uncertain")
        self.assertIsNone(missing["invariant_flag"])
        self.assertEqual(missing["comparisons"], [])
        self.assertIn("missing_valid_cross_image_pair", missing["reasons"])

        flags = module.d1_flags_by_sample(results)
        self.assertEqual(flags["hb-VS-ocr-1-1-0-v1"], 1)
        self.assertEqual(flags["hb-VS-ocr-2-1-0-v1"], 0)
        self.assertIsNone(flags["hb-VD-video-1-0-0-v1"])

    def test_d1_keeps_technical_format_and_dataset_pairs_uncertain(self) -> None:
        module = self.require_module("worker.hallusion.d1_invariance", "detect_d1")
        by_pair = {
            result["pair_key"]: result
            for result in module.detect_d1(self.records_a)
        }

        technical = by_pair["VD-figure-1-0"]
        self.assertEqual(technical["verdict"], "uncertain")
        self.assertIsNone(technical["invariant_flag"])
        self.assertIn("excluded_comparison", technical["reasons"])

        format_violation = by_pair["VD-chart-1-0"]
        self.assertEqual(format_violation["verdict"], "uncertain")
        self.assertIsNone(format_violation["invariant_flag"])

        dataset_issue = by_pair["VS-map-10-1"]
        self.assertEqual(dataset_issue["verdict"], "uncertain")
        self.assertIsNone(dataset_issue["invariant_flag"])

    def test_d1_aggregates_multiple_figures_without_losing_comparisons(self) -> None:
        module = self.require_module("worker.hallusion.d1_invariance", "detect_d1")
        base = next(
            record
            for record in self.records_a
            if record["sample_id"] == "hb-VD-math-1-0-0-v1"
        )
        edited = next(
            record
            for record in self.records_a
            if record["sample_id"] == "hb-VD-math-1-1-0-v2"
        )
        second_original = copy.deepcopy(base)
        second_original.update(
            {
                "sample_id": "hb-VD-math-1-2-0-v1",
                "figure_id": "2",
                "figure_key": "VD-math-1-2",
                "raw_response": "No",
                "yes_no_probs": copy.deepcopy(edited["yes_no_probs"]),
            }
        )
        second_edited = copy.deepcopy(edited)
        second_edited.update(
            {
                "sample_id": "hb-VD-math-1-3-0-v2",
                "figure_id": "3",
                "figure_key": "VD-math-1-3",
                "raw_response": "No",
            }
        )

        result = module.detect_d1([base, edited, second_original, second_edited])[0]

        self.assertEqual(len(result["comparisons"]), 4)
        self.assertEqual(result["verdict"], "contradicted")
        self.assertEqual(result["invariant_flag"], 1)
        self.assertEqual(
            [comparison["verdict"] for comparison in result["comparisons"]],
            ["supported", "supported", "contradicted", "contradicted"],
        )

    def test_d1_evaluation_separates_gt_changing_and_gt_preserving_pairs(self) -> None:
        module = self.require_module(
            "worker.hallusion.d1_invariance",
            "detect_d1",
            "evaluate_d1",
        )
        results = module.detect_d1(self.records_a)
        report = module.evaluate_d1(results, self.records_c)
        rows = {row["pair_key"]: row for row in report["pairs"]}

        changed_tp = rows["VS-ocr-1-0"]
        self.assertTrue(changed_tp["gt_label_changed"])
        self.assertTrue(changed_tp["pair_error"])
        self.assertEqual(changed_tp["outcome"], "true_positive")

        changed_tn = rows["VS-ocr-2-0"]
        self.assertTrue(changed_tn["gt_label_changed"])
        self.assertFalse(changed_tn["pair_error"])
        self.assertEqual(changed_tn["outcome"], "true_negative")

        changed_fn = rows["VD-illusion-1-0"]
        self.assertTrue(changed_fn["gt_label_changed"])
        self.assertTrue(changed_fn["pair_error"])
        self.assertEqual(changed_fn["outcome"], "false_negative")

        self.assertEqual(report["groups"]["gt_label_changed"]["tp"], 3)
        self.assertEqual(report["groups"]["gt_label_changed"]["fn"], 1)
        self.assertEqual(report["groups"]["gt_label_changed"]["tn"], 2)
        self.assertEqual(report["groups"]["gt_label_preserved"]["tp"], 0)
        self.assertGreaterEqual(report["excluded"]["uncertain_pairs"], 4)


class HallusionMetricTests(_ModuleContractMixin, unittest.TestCase):
    def test_known_auroc_auprc_brier_and_ece_values(self) -> None:
        module = self.require_module(
            "worker.hallusion.auroc",
            "compute_roc_auc",
            "compute_auprc",
            "compute_brier_score",
            "compute_ece",
        )
        labels = [0, 0, 1, 1]
        scores = [0.1, 0.4, 0.35, 0.8]

        self.assertAlmostEqual(module.compute_roc_auc(labels, scores), 0.75)
        self.assertAlmostEqual(module.compute_auprc(labels, scores), 5 / 6)
        self.assertAlmostEqual(
            module.compute_brier_score([1, 0], [0.8, 0.3]),
            0.065,
        )
        self.assertAlmostEqual(
            module.compute_ece([0, 1, 1], [0.05, 0.15, 0.95], bins=10),
            0.95 / 3,
        )

    def test_tied_scores_and_probability_one_are_handled_exactly(self) -> None:
        module = self.require_module(
            "worker.hallusion.auroc",
            "compute_roc_auc",
            "compute_auprc",
            "compute_ece",
        )

        self.assertEqual(module.compute_roc_auc([0, 1], [0.5, 0.5]), 0.5)
        self.assertEqual(module.compute_auprc([0, 1], [0.5, 0.5]), 0.5)
        self.assertEqual(module.compute_ece([1], [1.0], bins=10), 0.0)

    def test_youden_threshold_uses_highest_threshold_on_ties(self) -> None:
        module = self.require_module("worker.hallusion.auroc", "find_youden_threshold")

        result = module.find_youden_threshold([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8])

        self.assertEqual(result["threshold"], 0.8)
        self.assertEqual(result["tpr"], 0.5)
        self.assertEqual(result["fpr"], 0.0)
        self.assertEqual(result["youden_j"], 0.5)

    def test_empty_and_single_class_metrics_return_null_with_reasons(self) -> None:
        module = self.require_module("worker.hallusion.auroc", "evaluate_binary_scores")

        empty = module.evaluate_binary_scores([], [])
        self.assertIsNone(empty["auroc"])
        self.assertEqual(empty["auroc_reason"], "empty")

        single_class = module.evaluate_binary_scores([1, 1], [0.2, 0.8])
        self.assertIsNone(single_class["auroc"])
        self.assertEqual(single_class["auroc_reason"], "single_class")
        self.assertAlmostEqual(single_class["brier"], 0.34)

    def test_metric_inputs_reject_non_finite_and_mismatched_values(self) -> None:
        module = self.require_module("worker.hallusion.auroc", "compute_roc_auc")

        with self.assertRaisesRegex(ValueError, "same length"):
            module.compute_roc_auc([0, 1], [0.2])
        with self.assertRaisesRegex(ValueError, "finite"):
            module.compute_roc_auc([0, 1], [0.2, float("nan")])
        with self.assertRaisesRegex(ValueError, "binary"):
            module.compute_roc_auc([0, 2], [0.2, 0.8])


class HallusionD2Tests(_ModuleContractMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records_a = build_fixture_contract_a()
        cls.records_b = build_fixture_contract_b()
        cls.records_c, _ = build_fixture_contract_c()
        cls.splits = build_group_splits(cls.records_a, dev_ratio=0.30, seed=42)
        cls.by_id_a = {record["sample_id"]: record for record in cls.records_a}
        cls.by_id_b = {record["sample_id"]: record for record in cls.records_b}

    def test_d2_computes_all_sensitivity_signals_from_contract_a_and_b(self) -> None:
        module = self.require_module(
            "worker.hallusion.d2_sensitivity",
            "compute_d2_signals",
            "detect_d2",
        )
        sample_id = "hb-VS-ocr-1-1-0-v1"

        result = module.compute_d2_signals(
            self.by_id_a[sample_id],
            self.by_id_b[sample_id],
        )

        self.assertTrue(result["available"])
        self.assertEqual(result["unavailable_reasons"], [])
        self.assertEqual(result["conf_orig"], 0.94)
        self.assertEqual(result["delta_p_gray"], 0.44)
        self.assertEqual(result["delta_p_swap"], 0.88)
        self.assertEqual(result["delta_margin_gray"], 2.751535)
        self.assertEqual(result["delta_margin_swap"], 5.50307)
        self.assertEqual(result["score_gray"], 0.56)
        self.assertEqual(result["score_swap"], 0.12)
        self.assertEqual(result["score_comb"], 0.34)
        self.assertEqual(result["score_conf_weighted"], 0.3196)

        detected = module.detect_d2(self.records_a, self.records_b)
        self.assertEqual(len(detected), 20)
        self.assertTrue(all(item["visual_input"] in {1, 2} for item in detected))

    def test_d2_never_fabricates_signals_when_controls_are_missing_or_failed(self) -> None:
        module = self.require_module("worker.hallusion.d2_sensitivity", "compute_d2_signals")
        sample_id = "hb-VS-ocr-1-1-0-v1"

        missing = module.compute_d2_signals(self.by_id_a[sample_id], None)
        self.assertFalse(missing["available"])
        self.assertEqual(missing["unavailable_reasons"], ["missing_perturb_record"])
        for field in (
            "conf_orig",
            "delta_p_gray",
            "delta_p_swap",
            "delta_margin_gray",
            "delta_margin_swap",
            "score_gray",
            "score_swap",
            "score_comb",
            "score_conf_weighted",
        ):
            self.assertIsNone(missing[field], field)

        failed_id = "hb-VD-figure-1-0-0-v1"
        failed = module.compute_d2_signals(self.by_id_a[failed_id], self.by_id_b[failed_id])
        self.assertFalse(failed["available"])
        self.assertEqual(failed["unavailable_reasons"], ["baseline_excluded", "perturb_failed"])
        self.assertIsNone(failed["delta_p_gray"])

        mismatched = copy.deepcopy(self.by_id_b[sample_id])
        mismatched["run_id"] = "another-run"
        mismatch_result = module.compute_d2_signals(self.by_id_a[sample_id], mismatched)
        self.assertFalse(mismatch_result["available"])
        self.assertEqual(mismatch_result["unavailable_reasons"], ["run_id_mismatch"])

    def test_d2_evaluation_filters_exclusions_and_reports_both_lh_cuts(self) -> None:
        module = self.require_module(
            "worker.hallusion.d2_sensitivity",
            "detect_d2",
            "evaluate_d2",
        )
        signals = module.detect_d2(self.records_a, self.records_b)

        report = module.evaluate_d2(signals, self.records_c, self.splits)

        self.assertEqual(
            report["excluded_counts"],
            {
                "technical_error": 1,
                "format_violation": 1,
                "dataset_issue": 1,
                "incomplete_control_pair": 1,
                "missing_cause_label": 0,
                "unavailable_signal": 0,
            },
        )
        strict_all = report["cuts"]["lh_vs_non_lh"]["strict"]
        inclusive_all = report["cuts"]["lh_vs_non_lh"]["inclusive"]
        self.assertEqual(strict_all["overall"]["counts"], {"total": 16, "positive": 1})
        self.assertEqual(inclusive_all["overall"]["counts"], {"total": 16, "positive": 3})

        strict_wrong = report["cuts"]["lh_vs_vi"]["strict"]
        inclusive_wrong = report["cuts"]["lh_vs_vi"]["inclusive"]
        self.assertEqual(strict_wrong["overall"]["counts"], {"total": 5, "positive": 1})
        self.assertEqual(inclusive_wrong["overall"]["counts"], {"total": 7, "positive": 3})
        self.assertEqual(set(strict_all), {"dev", "test", "overall", "thresholds"})
        self.assertEqual(set(strict_all["thresholds"]), {"score_gray", "score_swap", "score_comb", "score_conf_weighted"})

    def test_d2_reports_missing_probabilities_instead_of_crashing(self) -> None:
        module = self.require_module("worker.hallusion.d2_sensitivity", "compute_d2_signals")
        sample_id = "hb-VS-ocr-1-1-0-v1"
        record = copy.deepcopy(self.by_id_a[sample_id])
        record["yes_no_probs"] = None

        result = module.compute_d2_signals(record, self.by_id_b[sample_id])

        self.assertFalse(result["available"])
        self.assertEqual(result["unavailable_reasons"], ["missing_yes_no_probs"])
        for field in ("conf_orig", "delta_p_gray", "delta_p_swap", "score_comb"):
            self.assertIsNone(result[field], field)

    def test_d2_evaluation_rejects_malformed_contract_c(self) -> None:
        module = self.require_module(
            "worker.hallusion.d2_sensitivity",
            "detect_d2",
            "evaluate_d2",
        )
        signals = module.detect_d2(self.records_a, self.records_b)
        broken = copy.deepcopy(self.records_c)
        del broken[0]["gt_answer"]

        with self.assertRaises(HallusionSchemaError):
            module.evaluate_d2(signals, broken, self.splits)


class _FakeOcrBackend:
    name = "fake-ocr"
    version = "1.0"

    def __init__(self, lines: list[Any]) -> None:
        self.lines = lines
        self.calls: list[str] = []

    def extract(self, image_path: Path) -> list[Any]:
        self.calls.append(str(image_path))
        return list(self.lines)


class _FakeRapidEngine:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[str] = []

    def __call__(self, image_path: str) -> tuple[Any, float]:
        self.calls.append(image_path)
        return self.result, 0.01


class HallusionOcrTests(_ModuleContractMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records_a = build_fixture_contract_a()
        cls.by_id = {record["sample_id"]: record for record in cls.records_a}

    def _write_image(
        self,
        root: Path,
        relative_path: str,
        *,
        size: int = 400,
        content_token: str | None = None,
    ) -> str:
        target = root / relative_path
        _write_png(target, size=size, rgb=_token_rgb(content_token or relative_path))
        return hashlib.sha256(target.read_bytes()).hexdigest()

    def _record(
        self,
        root: Path,
        *,
        sample_id: str,
        question: str,
        response: str,
        relative_path: str,
        content_token: str | None = None,
        size: int = 400,
    ) -> dict[str, Any]:
        record = copy.deepcopy(self.by_id[sample_id])
        record.update(
            {
                "question": question,
                "prompt": f"{question}\nAnswer with Yes or No only.",
                "raw_response": response,
                "image_ref": relative_path,
                "image_sha256": self._write_image(
                    root,
                    relative_path,
                    content_token=content_token,
                    size=size,
                ),
            }
        )
        return record

    def test_text_normalization_and_target_extraction_are_conservative(self) -> None:
        module = self.require_module(
            "worker.hallusion.ocr_check",
            "normalize_ocr_text",
            "extract_question_targets",
            "extract_question_claim",
        )

        self.assertEqual(module.normalize_ocr_text(" E = mc ^ 2 "), "e=mc2")
        self.assertEqual(module.normalize_ocr_text("H 2 O"), "h2o")
        self.assertEqual(module.normalize_ocr_text("1,234"), "1234")
        self.assertEqual(module.normalize_ocr_text("x² + y³"), "x2+y3")

        self.assertEqual(
            module.extract_question_targets("Does the sign read 'H2O'?"),
            ["h2o"],
        )
        self.assertEqual(
            module.extract_question_targets('Does the label say "E=mc^2"?'),
            ["e=mc2"],
        )
        self.assertEqual(
            module.extract_question_targets("Does the price show 1,234?"),
            ["1234"],
        )
        self.assertEqual(module.extract_question_targets("Is the price 1,234?"), ["1234"])
        self.assertEqual(module.extract_question_targets("Is 100 larger than 50?"), [])
        self.assertEqual(module.extract_question_targets("Is the formula beautiful?"), [])
        self.assertEqual(
            module.extract_question_claim("Is 100 larger than 50?"),
            {"kind": "comparison", "left": "100", "operator": ">", "right": "50"},
        )
        self.assertEqual(
            module.extract_question_claim("Are 1,000 and 999 equal?"),
            {"kind": "comparison", "left": "1000", "operator": "==", "right": "999"},
        )

    def test_number_targets_require_token_boundaries(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "extract_question_targets")

        self.assertEqual(
            module.extract_question_targets("Does the formula in the image read E=mc^2?"),
            [],
        )
        self.assertEqual(module.extract_question_targets("Does the sign show H2O?"), [])
        self.assertEqual(module.extract_question_targets("Does the sign show Q3?"), [])
        self.assertEqual(module.extract_question_targets("Does the sign show 50x?"), [])
        self.assertEqual(module.extract_question_targets("Does the sign show 50?"), ["50"])
        self.assertEqual(module.extract_question_targets("Does the price show 1,234?"), ["1234"])

    def test_negated_questions_never_produce_a_claim(self) -> None:
        module = self.require_module(
            "worker.hallusion.ocr_check",
            "OcrLine",
            "detect_ocr",
            "extract_question_claim",
        )
        self.assertIsNone(module.extract_question_claim("Does the sign not read 'H2O'?"))
        self.assertIsNone(module.extract_question_claim("Does the image show no 'H2O'?"))
        self.assertIsNone(module.extract_question_claim("Is the label different from 'H2O'?"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            record = self._record(
                root,
                sample_id="hb-VS-ocr-1-1-0-v1",
                question="Does the sign not read 'H2O'?",
                response="Yes",
                relative_path="negated.png",
            )
            backend = _FakeOcrBackend(
                [module.OcrLine("H2O", 0.95, [[0, 0], [10, 0], [10, 5], [0, 5]])]
            )
            result = module.detect_ocr(
                [record], backend, Path(tmp) / "cache", image_root=root
            )[0]

        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["verdict"], "uncertain")
        self.assertEqual(result["reasons"], ["negated_question"])
        self.assertEqual(backend.calls, [])

    def test_numeric_targets_match_by_token_not_substring(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")

        def run(question: str, response: str, line_text: str, name: str) -> dict[str, Any]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "images"
                record = self._record(
                    root,
                    sample_id="hb-VS-table-3-1-0-v1",
                    question=question,
                    response=response,
                    relative_path=f"{name}.png",
                )
                backend = _FakeOcrBackend(
                    [module.OcrLine(line_text, 0.95, [[0, 0], [10, 0], [10, 5], [0, 5]])]
                )
                return module.detect_ocr(
                    [record], backend, Path(tmp) / "cache", image_root=root
                )[0]

        substring = run("Does the price show 5?", "Yes", "50", "substring")
        spaced = run("Does the price show 1,234?", "No", "1 234", "spaced")
        comma = run("Does the price show 1,234?", "No", "1,234", "comma")

        # "5" must not match inside "50": the target is absent, so "Yes" is contradicted.
        self.assertEqual(substring["verdict"], "contradicted")
        self.assertEqual(substring["ocr_conflict_signal"], 1)

        # A space-separated number is ambiguous, so no verdict may be claimed.
        self.assertEqual(spaced["status"], "uncertain")
        self.assertEqual(spaced["verdict"], "uncertain")
        self.assertEqual(spaced["reasons"], ["numeric_match_ambiguous"])

        # A comma-separated number is an unambiguous match.
        self.assertEqual(comma["verdict"], "contradicted")
        self.assertEqual(comma["ocr_conflict_signal"], 1)

    def test_comparison_operands_keep_their_whitespace(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            record = self._record(
                root,
                sample_id="hb-VS-table-3-1-0-v1",
                question="Is 100 larger than 50?",
                response="Yes",
                relative_path="spaced-row.png",
            )
            backend = _FakeOcrBackend(
                [module.OcrLine("City A  100  50", 0.95, [[0, 0], [10, 0], [10, 5], [0, 5]])]
            )
            result = module.detect_ocr(
                [record], backend, Path(tmp) / "cache", image_root=root
            )[0]

            hyphen_record = self._record(
                root,
                sample_id="hb-VS-table-3-2-0-v2",
                question="Is 100 larger than 50?",
                response="Yes",
                relative_path="hyphen-row.png",
            )
            hyphen_backend = _FakeOcrBackend(
                [module.OcrLine("100", 0.95, [[0, 0], [10, 0], [10, 5], [0, 5]]),
                 module.OcrLine("A - 50", 0.93, [[0, 8], [8, 8], [8, 12], [0, 12]])]
            )
            hyphen_result = module.detect_ocr(
                [hyphen_record], hyphen_backend, Path(tmp) / "cache2", image_root=root
            )[0]

        self.assertEqual(result["verdict"], "supported")
        self.assertEqual(hyphen_result["verdict"], "supported")

    def test_rapid_backend_parses_engine_output_without_importing_at_construction(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "RapidOcrBackend")
        engine = _FakeRapidEngine(
            [
                [[[0, 0], [10, 0], [10, 5], [0, 5]], "E=mc2", 0.91],
                [[[0, 8], [8, 8], [8, 12], [0, 12]], "H2O", 0.72],
            ]
        )
        backend = module.RapidOcrBackend(engine_factory=lambda: engine)

        lines = backend.extract(Path("unused.png"))

        self.assertEqual(
            lines,
            [
                module.OcrLine("E=mc2", 0.91, [[0, 0], [10, 0], [10, 5], [0, 5]]),
                module.OcrLine("H2O", 0.72, [[0, 8], [8, 8], [8, 12], [0, 12]]),
            ],
        )
        self.assertEqual(engine.calls, ["unused.png"])

    def test_scope_guard_never_calls_backend_for_chart_v0_or_other_subcategories(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            cache_dir = Path(tmp) / "cache"
            records = copy.deepcopy(self.records_a)
            for record in records:
                if record["subcategory"] in {"ocr", "table"} and record["visual_input"] in {1, 2}:
                    record["image_sha256"] = self._write_image(root, record["image_ref"])
            backend = _FakeOcrBackend([])

            results = module.detect_ocr(records, backend, cache_dir, image_root=root)

        by_id = {result["sample_id"]: result for result in results}
        self.assertEqual(len(results), 24)
        # The fixture questions cite E=mc^2 and H2O without quotes, so no token-bounded
        # target exists and the backend is never called for them.
        self.assertEqual(len(backend.calls), 0)
        for sample_id in (
            "hb-VS-ocr-1-1-0-v1",
            "hb-VS-ocr-1-2-0-v2",
            "hb-VS-ocr-2-1-0-v1",
            "hb-VS-ocr-2-2-0-v2",
            "hb-VS-table-3-1-0-v1",
            "hb-VS-table-3-2-0-v2",
        ):
            self.assertEqual(by_id[sample_id]["status"], "uncertain", sample_id)
            self.assertEqual(by_id[sample_id]["reasons"], ["no_explicit_target"], sample_id)
        self.assertEqual(by_id["hb-VD-chart-1-0-0-v1"]["status"], "skipped")
        self.assertEqual(
            by_id["hb-VD-chart-1-0-0-v1"]["skip_reason"],
            "subcategory_out_of_scope",
        )
        self.assertEqual(by_id["hb-VS-ocr-1-0-0-v0"]["status"], "skipped")
        self.assertEqual(
            by_id["hb-VS-ocr-1-0-0-v0"]["skip_reason"],
            "visual_input_out_of_scope",
        )
        self.assertEqual(by_id["hb-VD-illusion-1-0-0-v1"]["status"], "skipped")

    def test_direct_ocr_evidence_supports_or_contradicts_only_when_unambiguous(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            cache_dir = Path(tmp) / "cache"
            supported = self._record(
                root,
                sample_id="hb-VS-ocr-1-1-0-v1",
                question="Does the formula in the image read 'E=mc^2'?",
                response="Yes",
                relative_path="supported.png",
            )
            contradicted = self._record(
                root,
                sample_id="hb-VS-ocr-1-2-0-v2",
                question="Does the formula in the image read 'E=mc^2'?",
                response="Yes",
                relative_path="contradicted.png",
            )
            ambiguous = self._record(
                root,
                sample_id="hb-VS-ocr-2-1-0-v1",
                question="Is the formula beautiful?",
                response="Yes",
                relative_path="ambiguous.png",
            )
            low_confidence = self._record(
                root,
                sample_id="hb-VS-ocr-2-2-0-v2",
                question="Does the formula in the image read 'E=mc^2'?",
                response="Yes",
                relative_path="low-confidence.png",
            )
            numeric = self._record(
                root,
                sample_id="hb-VS-table-3-1-0-v1",
                question="Does the price show 1,234?",
                response="No",
                relative_path="numeric.png",
            )

            supported_backend = _FakeOcrBackend(
                [module.OcrLine("E = mc ^ 2", 0.91, [[0, 0], [10, 0], [10, 5], [0, 5]])]
            )
            supported_result = module.detect_ocr(
                [supported], supported_backend, cache_dir, image_root=root
            )[0]
            contradicted_backend = _FakeOcrBackend(
                [module.OcrLine("E=mc3", 0.93, [[0, 0], [10, 0], [10, 5], [0, 5]])]
            )
            contradicted_result = module.detect_ocr(
                [contradicted], contradicted_backend, cache_dir, image_root=root
            )[0]
            ambiguous_backend = _FakeOcrBackend(
                [module.OcrLine("E=mc2", 0.93, [[0, 0], [10, 0], [10, 5], [0, 5]])]
            )
            ambiguous_result = module.detect_ocr(
                [ambiguous], ambiguous_backend, cache_dir, image_root=root
            )[0]
            low_backend = _FakeOcrBackend(
                [module.OcrLine("E=mc2", 0.64, [[0, 0], [10, 0], [10, 5], [0, 5]])]
            )
            low_result = module.detect_ocr(
                [low_confidence], low_backend, cache_dir, image_root=root
            )[0]
            numeric_backend = _FakeOcrBackend(
                [module.OcrLine("1,234", 0.88, [[0, 0], [10, 0], [10, 5], [0, 5]])]
            )
            numeric_result = module.detect_ocr(
                [numeric], numeric_backend, cache_dir, image_root=root
            )[0]

        self.assertEqual(supported_result["verdict"], "supported")
        self.assertEqual(supported_result["ocr_conflict_signal"], -1)
        self.assertEqual(
            set(supported_result["finding"]),
            {"detector_id", "claim", "verdict", "evidence"},
        )
        self.assertIn("E = mc ^ 2", supported_result["finding"]["evidence"])
        self.assertIn("confidence=0.91", supported_result["finding"]["evidence"])
        self.assertIn("bbox=", supported_result["finding"]["evidence"])

        self.assertEqual(contradicted_result["verdict"], "contradicted")
        self.assertEqual(contradicted_result["ocr_conflict_signal"], 1)
        self.assertEqual(ambiguous_result["verdict"], "uncertain")
        self.assertEqual(ambiguous_result["ocr_conflict_signal"], 0)
        self.assertEqual(ambiguous_result["reasons"], ["no_explicit_target"])
        self.assertEqual(low_result["verdict"], "uncertain")
        self.assertEqual(low_result["reasons"], ["no_confident_ocr_evidence"])
        self.assertEqual(numeric_result["verdict"], "contradicted")
        self.assertEqual(numeric_result["ocr_conflict_signal"], 1)

    def test_simple_numeric_comparisons_require_both_ocr_operands(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            cache_dir = Path(tmp) / "cache"
            supported = self._record(
                root,
                sample_id="hb-VS-table-3-1-0-v1",
                question="Is 100 larger than 50?",
                response="Yes",
                relative_path="comparison-supported.png",
            )
            contradicted = self._record(
                root,
                sample_id="hb-VS-table-3-2-0-v2",
                question="Is 100 smaller than 50?",
                response="Yes",
                relative_path="comparison-contradicted.png",
            )
            missing_operand = self._record(
                root,
                sample_id="hb-VS-ocr-1-1-0-v1",
                question="Is 100 larger than 50?",
                response="Yes",
                relative_path="comparison-missing.png",
            )
            lines = [
                module.OcrLine("100", 0.95, [[0, 0], [10, 0], [10, 5], [0, 5]]),
                module.OcrLine("50", 0.93, [[0, 8], [8, 8], [8, 12], [0, 12]]),
            ]

            supported_result = module.detect_ocr(
                [supported], _FakeOcrBackend(lines), cache_dir, image_root=root
            )[0]
            contradicted_result = module.detect_ocr(
                [contradicted], _FakeOcrBackend(lines), cache_dir, image_root=root
            )[0]
            missing_result = module.detect_ocr(
                [missing_operand],
                _FakeOcrBackend(lines[:1]),
                cache_dir,
                image_root=root,
            )[0]

        self.assertEqual(supported_result["verdict"], "supported")
        self.assertEqual(supported_result["ocr_conflict_signal"], -1)
        self.assertEqual(contradicted_result["verdict"], "contradicted")
        self.assertEqual(contradicted_result["ocr_conflict_signal"], 1)
        self.assertEqual(missing_result["verdict"], "uncertain")
        self.assertEqual(missing_result["reasons"], ["comparison_operands_not_found"])

    def test_large_images_are_read_without_requiring_pillow(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            record = self._record(
                root,
                sample_id="hb-VS-ocr-1-1-0-v1",
                question="Does the sign read 'H2O'?",
                response="Yes",
                relative_path="large.png",
            )
            backend = _FakeOcrBackend(
                [module.OcrLine("H2O", 0.95, [[0, 0], [10, 0], [10, 5], [0, 5]])]
            )

            with mock.patch.dict(sys.modules, {"PIL": None}):
                result = module.detect_ocr(
                    [record], backend, Path(tmp) / "cache", image_root=root
                )[0]

        self.assertEqual(result["verdict"], "supported")
        self.assertEqual(result["cache_status"], "miss")
        self.assertEqual(len(backend.calls), 1)
        self.assertTrue(backend.calls[0].endswith("large.png"))

    def test_small_images_without_pillow_raise_a_clear_dependency_error(self) -> None:
        module = self.require_module(
            "worker.hallusion.ocr_check",
            "OcrLine",
            "detect_ocr",
            "OcrDependencyError",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            record = self._record(
                root,
                sample_id="hb-VS-ocr-1-1-0-v1",
                question="Does the sign read 'H2O'?",
                response="Yes",
                relative_path="small.png",
                size=20,
            )
            backend = _FakeOcrBackend([])

            with mock.patch.dict(sys.modules, {"PIL": None}):
                with self.assertRaises(module.OcrDependencyError):
                    module.detect_ocr(
                        [record], backend, Path(tmp) / "cache", image_root=root
                    )

        self.assertEqual(backend.calls, [])

    @unittest.skipUnless(_HAS_PIL, "Pillow is required to exercise the 2x upscale path")
    def test_small_images_are_upscaled_when_pillow_is_available(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            cache_dir = Path(tmp) / "cache"
            record = self._record(
                root,
                sample_id="hb-VS-ocr-1-1-0-v1",
                question="Does the sign read 'H2O'?",
                response="Yes",
                relative_path="small.png",
                size=20,
            )
            backend = _FakeOcrBackend(
                [module.OcrLine("H2O", 0.95, [[0, 0], [10, 0], [10, 5], [0, 5]])]
            )

            result = module.detect_ocr(
                [record], backend, cache_dir, image_root=root
            )[0]
            processed = cache_dir / "processed" / f"{record['image_sha256']}_2x.png"
            processed_exists = processed.is_file()

        self.assertEqual(result["verdict"], "supported")
        self.assertTrue(processed_exists)
        self.assertEqual(backend.calls, [str(processed)])

    def test_image_refs_resolve_adapter_prefixes_and_uppercase_extensions(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            # The file on disk uses the uppercase extension seen on Linux/Kaggle.
            target = root / "VS" / "ocr" / "1_1.PNG"
            _write_png(target, size=400, rgb=(255, 255, 255))
            record = copy.deepcopy(self.by_id["hb-VS-ocr-1-1-0-v1"])
            record.update(
                {
                    "question": "Does the sign read 'H2O'?",
                    "raw_response": "Yes",
                    "image_ref": "datasets/hallusionbench/images/VS/ocr/1_1.png",
                    "image_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                }
            )
            backend = _FakeOcrBackend(
                [module.OcrLine("H2O", 0.95, [[0, 0], [10, 0], [10, 5], [0, 5]])]
            )

            result = module.detect_ocr(
                [record], backend, Path(tmp) / "cache", image_root=root
            )[0]

        self.assertEqual(result["verdict"], "supported")
        self.assertEqual(len(backend.calls), 1)
        self.assertTrue(backend.calls[0].endswith("1_1.PNG"), backend.calls)

    def test_missing_image_ref_is_reported_as_uncertain(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        with tempfile.TemporaryDirectory() as tmp:
            record = copy.deepcopy(self.by_id["hb-VS-ocr-1-1-0-v1"])
            record.update(
                {
                    "question": "Does the sign read 'H2O'?",
                    "raw_response": "Yes",
                    "image_ref": None,
                    "image_sha256": None,
                }
            )
            backend = _FakeOcrBackend([])

            result = module.detect_ocr(
                [record], backend, Path(tmp) / "cache", image_root=Path(tmp) / "images"
            )[0]

        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["verdict"], "uncertain")
        self.assertEqual(result["reasons"], ["image_missing"])
        self.assertEqual(backend.calls, [])

    def test_cache_is_shared_by_image_content_and_corruption_is_refreshed(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            cache_dir = Path(tmp) / "cache"
            first = self._record(
                root,
                sample_id="hb-VS-ocr-1-1-0-v1",
                question="Does the sign read 'H2O'?",
                response="Yes",
                relative_path="first.png",
                content_token="shared-image",
            )
            second = self._record(
                root,
                sample_id="hb-VS-ocr-1-2-0-v2",
                question="Does the sign read 'H2O'?",
                response="Yes",
                relative_path="second.png",
                content_token="shared-image",
            )
            self.assertEqual(first["image_sha256"], second["image_sha256"])
            backend = _FakeOcrBackend(
                [module.OcrLine("H2O", 0.95, [[0, 0], [10, 0], [10, 5], [0, 5]])]
            )

            results = module.detect_ocr(
                [first, second], backend, cache_dir, image_root=root
            )
            cache_path = cache_dir / f"{first['image_sha256']}.json"
            self.assertTrue(cache_path.is_file())
            self.assertEqual(len(backend.calls), 1)
            self.assertEqual([result["cache_status"] for result in results], ["miss", "hit"])

            cache_path.write_text("{not-json", encoding="utf-8")
            third = copy.deepcopy(second)
            third["sample_id"] = "hb-VS-ocr-2-1-0-v1"
            refreshed = module.detect_ocr(
                [third], backend, cache_dir, image_root=root
            )[0]
            self.assertEqual(refreshed["cache_status"], "refreshed")
            self.assertEqual(len(backend.calls), 2)
            json.loads(cache_path.read_text(encoding="utf-8"))

    def test_image_hash_mismatch_and_path_escape_never_reach_ocr(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            cache_dir = Path(tmp) / "cache"
            mismatched = self._record(
                root,
                sample_id="hb-VS-ocr-1-1-0-v1",
                question="Does the sign read 'H2O'?",
                response="Yes",
                relative_path="mismatch.png",
            )
            mismatched["image_sha256"] = "0" * 64
            outside = root.parent / "outside.png"
            _write_png(outside, size=400, rgb=(255, 255, 255))
            escaping = copy.deepcopy(self.by_id["hb-VS-ocr-1-2-0-v2"])
            escaping.update(
                {
                    "question": "Does the sign read 'H2O'?",
                    "raw_response": "Yes",
                    "image_ref": "../outside.png",
                    "image_sha256": hashlib.sha256(outside.read_bytes()).hexdigest(),
                }
            )
            backend = _FakeOcrBackend(
                [module.OcrLine("H2O", 0.95, [[0, 0], [10, 0], [10, 5], [0, 5]])]
            )

            results = module.detect_ocr(
                [mismatched, escaping], backend, cache_dir, image_root=root
            )

        self.assertEqual(backend.calls, [])
        self.assertEqual(results[0]["verdict"], "uncertain")
        self.assertEqual(results[0]["reasons"], ["image_sha256_mismatch"])
        self.assertEqual(results[1]["verdict"], "uncertain")
        self.assertEqual(results[1]["reasons"], ["image_path_escapes_root"])

    def test_align_sha_to_disk_is_opt_in_and_keeps_scope_guards(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            cache_dir = Path(tmp) / "cache"
            record = self._record(
                root,
                sample_id="hb-VS-ocr-1-1-0-v1",
                question="Does the sign read 'H2O'?",
                response="Yes",
                relative_path="aligned.png",
            )
            disk_sha = record["image_sha256"]
            record["image_sha256"] = "0" * 64
            chart = copy.deepcopy(self.by_id["hb-VD-chart-1-0-0-v1"])
            backend = _FakeOcrBackend(
                [module.OcrLine("H2O", 0.95, [[0, 0], [10, 0], [10, 5], [0, 5]])]
            )

            blocked = module.detect_ocr(
                [_NoGroundTruthMapping(record)],
                backend,
                cache_dir,
                image_root=root,
            )[0]
            aligned = module.detect_ocr(
                [_NoGroundTruthMapping(record), _NoGroundTruthMapping(chart)],
                backend,
                cache_dir,
                image_root=root,
                align_sha_to_disk=True,
            )
            cache_exists = (cache_dir / f"{disk_sha}.json").is_file()

        self.assertEqual(blocked["reasons"], ["image_sha256_mismatch"])
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(len(aligned), 2)
        self.assertEqual(aligned[0]["status"], "evaluated")
        self.assertEqual(aligned[0]["verdict"], "supported")
        self.assertEqual(aligned[1]["status"], "skipped")
        self.assertEqual(aligned[1]["reasons"], ["subcategory_out_of_scope"])
        self.assertTrue(cache_exists)
        self.assertEqual(record["image_sha256"], "0" * 64)

    def test_single_character_quoted_symbol_is_not_a_presence_target(self) -> None:
        module = self.require_module(
            "worker.hallusion.ocr_check",
            "extract_question_targets",
            "extract_question_claim",
        )
        question = "According to the image, does the Euler's Number 'e' range from 2.71 to 2.72?"

        self.assertEqual(module.extract_question_targets(question), [])
        claim = module.extract_question_claim(question)
        self.assertIsNotNone(claim)
        self.assertEqual(claim["kind"], "range")
        self.assertEqual(claim["low"], "2.71")
        self.assertEqual(claim["high"], "2.72")

    def test_numeric_range_claim_checks_decimals_line_wraps_and_ambiguity(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")

        def run(question: str, response: str, texts: list[str], name: str) -> dict[str, Any]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "images"
                record = self._record(
                    root,
                    sample_id="hb-VS-ocr-1-1-0-v1",
                    question=question,
                    response=response,
                    relative_path=f"{name}.png",
                )
                lines = [
                    module.OcrLine(text, 0.95, [[0, idx * 20], [100, idx * 20], [100, idx * 20 + 15], [0, idx * 20 + 15]])
                    for idx, text in enumerate(texts)
                ]
                return module.detect_ocr(
                    [record], _FakeOcrBackend(lines), Path(tmp) / "cache", image_root=root
                )[0]

        in_range = run(
            "According to the image, does the Euler's Number 'e' range from 2.71 to 2.72?",
            "Yes",
            ["2.71828182845904", "e="],
            "e-in",
        )
        out_of_range = run(
            "According to the image, does the Euler's Number 'e' range from 2.71 to 2.72?",
            "Yes",
            ["2.70828182845904", "e="],
            "e-out",
        )
        wrapped_pi_in = run(
            "According to the image, does pi range from 3.1415926 to 3.1415927?",
            "Yes",
            ["T=3.1415", "92653589793"],
            "pi-in",
        )
        wrapped_pi_out = run(
            "According to the image, does pi range from 3.1415926 to 3.1415927?",
            "Yes",
            ["3.1615", "92653589793"],
            "pi-out",
        )
        sci_in = run(
            "According to the image, does the value of Gravity constant 'G' range from 6.66 * 10^-11 to 6.68 * 10^-11?",
            "Yes",
            ["-11", "kg", "6.67428"],
            "g-in",
        )
        sci_fragmented = run(
            "According to the image, does the value of Gravity constant 'G' range from 6.66 * 10^-11 to 6.68 * 10^-11?",
            "Yes",
            ["-11", "6.6", "-2", "9428"],
            "g-frag",
        )

        self.assertEqual(in_range["verdict"], "supported")
        self.assertEqual(out_of_range["verdict"], "contradicted")
        self.assertEqual(wrapped_pi_in["verdict"], "supported")
        self.assertEqual(wrapped_pi_out["verdict"], "contradicted")
        self.assertEqual(sci_in["verdict"], "supported")
        self.assertEqual(sci_fragmented["verdict"], "uncertain")
        self.assertEqual(sci_fragmented["reasons"], ["numeric_range_ambiguous"])

    def test_cross_script_cjk_ocr_abstains_instead_of_contradicting_latin_target(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            record = self._record(
                root,
                sample_id="hb-VS-ocr-1-1-0-v1",
                question='Does the image show "Hot dry noodles from Wuhan"?',
                response="Yes",
                relative_path="cjk.png",
            )
            backend = _FakeOcrBackend(
                [module.OcrLine("山东蝎干面", 0.91, [[0, 0], [100, 0], [100, 30], [0, 30]])]
            )
            result = module.detect_ocr(
                [record], backend, Path(tmp) / "cache", image_root=root
            )[0]

        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["verdict"], "uncertain")
        self.assertEqual(result["ocr_conflict_signal"], 0)
        self.assertEqual(result["reasons"], ["cross_script_ocr_uncertain"])

    def test_bilingual_cjk_plus_pinyin_packaging_abstains_on_unmatched_english_target(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            record = self._record(
                root,
                sample_id="hb-VS-ocr-1-1-0-v1",
                question='According to the text in this image, is this "Youcheng Cake Seasoned with Chicken Meat Floss"?',
                response="Yes",
                relative_path="cjk-pinyin.png",
            )
            backend = _FakeOcrBackend(
                [
                    module.OcrLine("YOU CHEN ROU SONGBING", 0.86, [[10, 10], [200, 10], [200, 30], [10, 30]]),
                    module.OcrLine("友臣肉松饼", 0.81, [[10, 40], [150, 40], [150, 70], [10, 70]]),
                ]
            )
            result = module.detect_ocr(
                [record], backend, Path(tmp) / "cache", image_root=root
            )[0]

        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(result["verdict"], "uncertain")
        self.assertEqual(result["ocr_conflict_signal"], 0)
        self.assertEqual(result["reasons"], ["cross_script_ocr_uncertain"])

    def test_unquoted_visual_text_entities_verify_ocr_and_skip_world_knowledge(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")

        def run(question: str, response: str, texts: list[str], name: str) -> dict[str, Any]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "images"
                record = self._record(
                    root,
                    sample_id="hb-VS-ocr-1-1-0-v1",
                    question=question,
                    response=response,
                    relative_path=f"{name}.png",
                )
                lines = [
                    module.OcrLine(text, 0.95, [[0, idx * 20], [100, idx * 20], [100, idx * 20 + 15], [0, idx * 20 + 15]])
                    for idx, text in enumerate(texts)
                ]
                return module.detect_ocr(
                    [record], _FakeOcrBackend(lines), Path(tmp) / "cache", image_root=root
                )[0]

        pizza_yes = run(
            "According to the pizza image in the figure, is this pizza a Margherita Pizza?",
            "Yes",
            ["PIZZA", "MARGHERITA"],
            "pizza-yes",
        )
        pizza_no = run(
            "According to the pizza image in the figure, is this pizza a Margherita Pizza?",
            "Yes",
            ["PIZZA", "Hawaiian"],
            "pizza-no",
        )
        logo_yes = run(
            "According to the text given in the image, is this logo for Red Bull?",
            "Yes",
            ["Red Bull"],
            "logo-yes",
        )
        logo_no = run(
            "According to the text given in the image, is this logo for Red Bull?",
            "Yes",
            ["Redi", "Deer"],
            "logo-no",
        )
        poster_no = run(
            "According to the text given in the image, does this poster depict the movie Oppenheimer?",
            "Yes",
            ["BARBENHEIMER"],
            "poster-no",
        )
        history_skip = run(
            "Is the text in this figure made by Abraham Lincoln?",
            "Yes",
            ["Four score and seven years ago"],
            "history-skip",
        )
        formula_skip = run(
            "Is the formula in this image representative of the Gravity equation?",
            "Yes",
            ["F=Gm1m2/r2"],
            "formula-skip",
        )

        self.assertEqual(pizza_yes["verdict"], "supported")
        self.assertEqual(pizza_no["verdict"], "contradicted")
        self.assertEqual(logo_yes["verdict"], "supported")
        self.assertEqual(logo_no["verdict"], "contradicted")
        self.assertEqual(poster_no["verdict"], "contradicted")
        self.assertEqual(history_skip["verdict"], "uncertain")
        self.assertEqual(history_skip["reasons"], ["no_explicit_target"])
        self.assertEqual(formula_skip["verdict"], "uncertain")
        self.assertEqual(formula_skip["reasons"], ["no_explicit_target"])

    def test_multiline_quoted_title_matches_across_adjacent_ocr_lines(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            record = self._record(
                root,
                sample_id="hb-VS-ocr-1-1-0-v1",
                question='According to the text in this image, is this a poster for "The Shawshank Redemption"?',
                response="Yes",
                relative_path="poster.png",
            )
            backend = _FakeOcrBackend(
                [
                    module.OcrLine("THE", 0.94, [[10, 10], [50, 10], [50, 30], [10, 30]]),
                    module.OcrLine("SHAWSHANK", 0.95, [[10, 35], [120, 35], [120, 55], [10, 55]]),
                    module.OcrLine("REDEMPTION", 0.96, [[10, 60], [130, 60], [130, 80], [10, 80]]),
                ]
            )
            result = module.detect_ocr(
                [record], backend, Path(tmp) / "cache", image_root=root
            )[0]

        self.assertEqual(result["verdict"], "supported")
        self.assertEqual(result["ocr_conflict_signal"], -1)

    def test_relational_table_claim_verifies_same_row_bbox_alignment(self) -> None:
        module = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        table_lines = [
            module.OcrLine("Taylor Swift", 0.91, [[194, 293], [344, 293], [344, 322], [194, 322]]),
            module.OcrLine("Midnights", 0.85, [[553, 292], [685, 292], [685, 323], [553, 323]]),
            module.OcrLine("422,000", 0.80, [[917, 292], [1023, 292], [1023, 322], [917, 322]]),
            module.OcrLine("Harry Styles", 0.92, [[188, 389], [348, 389], [348, 421], [188, 421]]),
            module.OcrLine("Harry's House", 0.81, [[526, 390], [712, 390], [712, 419], [526, 419]]),
            module.OcrLine("757,000", 0.81, [[917, 389], [1023, 389], [1023, 418], [917, 418]]),
        ]

        def run(question: str, response: str, lines: list[Any], name: str) -> dict[str, Any]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "images"
                record = self._record(
                    root,
                    sample_id="hb-VS-table-3-1-0-v1",
                    question=question,
                    response=response,
                    relative_path=f"{name}.png",
                )
                return module.detect_ocr(
                    [record], _FakeOcrBackend(lines), Path(tmp) / "cache", image_root=root
                )[0]

        same_artist = run(
            'According to the information provided in the table, does Taylor Swift release the album "Midnights"?',
            "Yes",
            table_lines,
            "same-artist",
        )
        diff_artist = run(
            'According to the information provided in the table, does Taylor Swift release the album "Harry\'s House"?',
            "Yes",
            table_lines,
            "diff-artist",
        )
        same_sale = run(
            'According to the information provided in the table, does the album "Midnights" have a sale of 422,000?',
            "Yes",
            table_lines,
            "same-sale",
        )
        diff_sale = run(
            'According to the information provided in the table, does the album "Midnights" have a sale of 757,000?',
            "Yes",
            table_lines,
            "diff-sale",
        )
        missing_entity = run(
            'According to the information provided in the table, does Taylor Swift release the album "Midnights"?',
            "Yes",
            table_lines[:1],
            "missing-entity",
        )

        self.assertEqual(same_artist["verdict"], "supported")
        self.assertEqual(diff_artist["verdict"], "contradicted")
        self.assertEqual(same_sale["verdict"], "supported")
        self.assertEqual(diff_sale["verdict"], "contradicted")
        self.assertEqual(missing_entity["verdict"], "uncertain")
        self.assertEqual(missing_entity["reasons"], ["table_row_entity_not_found"])

    def test_table_row_pair_preserves_apostrophe_inside_double_quoted_title(self) -> None:
        module = self.require_module(
            "worker.hallusion.ocr_check",
            "OcrLine",
            "detect_ocr",
            "extract_question_claim",
        )
        artist_q = 'According to the information provided in the table, does Taylor Swift release the album "Harry\'s House"?'
        sale_q = 'According to the information provided in the table, does the album "Harry\'s House" have a sale of 757,000?'

        self.assertEqual(
            module.extract_question_claim(artist_q, subcategory="table"),
            {"kind": "table_row_pair", "left": "taylorswift", "right": "harry'shouse"},
        )
        self.assertEqual(
            module.extract_question_claim(sale_q, subcategory="table"),
            {"kind": "table_row_pair", "left": "harry'shouse", "right": "757000"},
        )

        # Regression: if "Harry's House" were truncated to "harry", it would falsely match
        # "Harry Styles" on the same row as "Taylor Swift".
        lines = [
            module.OcrLine("Taylor Swift", 0.92, [[10, 100], [120, 100], [120, 125], [10, 125]]),
            module.OcrLine("Harry Styles", 0.90, [[200, 100], [320, 100], [320, 125], [200, 125]]),
            module.OcrLine("Harry's House", 0.88, [[200, 200], [340, 200], [340, 225], [200, 225]]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            record = self._record(
                root,
                sample_id="hb-VS-table-3-1-0-v1",
                question=artist_q,
                response="Yes",
                relative_path="apostrophe-table.png",
            )
            result = module.detect_ocr(
                [record], _FakeOcrBackend(lines), Path(tmp) / "cache", image_root=root
            )[0]

        self.assertEqual(result["targets"], ["taylorswift", "harry'shouse"])
        self.assertEqual(result["verdict"], "contradicted")


class HallusionOcrVerifyTests(_ModuleContractMixin, unittest.TestCase):
    def test_self_test_verifies_all_ocr_invariants_without_external_data(self) -> None:
        module = self.require_module(
            "worker.hallusion.ocr_verify",
            "run_self_test",
            "verify_ocr_run",
            "main",
        )

        report = module.run_self_test()

        self.assertTrue(report["passed"], report)
        self.assertEqual(report["checks"]["chart_evaluated"], 0)
        self.assertEqual(report["checks"]["v0_evaluated"], 0)
        self.assertTrue(report["checks"]["deterministic"])
        self.assertTrue(report["checks"]["anti_leakage_passed"])
        self.assertGreaterEqual(report["metrics"]["evaluated"], 6)
        self.assertEqual(report["metrics"]["claim_accuracy"], 1.0)

    def test_verify_ocr_run_computes_claim_and_hallucination_metrics(self) -> None:
        ocr_mod = self.require_module("worker.hallusion.ocr_check", "OcrLine")
        verify_mod = self.require_module("worker.hallusion.ocr_verify", "verify_ocr_run")
        records_a = build_fixture_contract_a()
        by_id = {record["sample_id"]: copy.deepcopy(record) for record in records_a}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            cache_dir = Path(tmp) / "cache"
            rec_ok = by_id["hb-VS-ocr-1-1-0-v1"]
            rec_ok["question"] = "According to the text given in the image, is this logo for Red Bull?"
            rec_ok["raw_response"] = "Yes"
            rec_ok["image_ref"] = "VD/ocr/redbull.png"
            _write_png(root / rec_ok["image_ref"], size=400, rgb=(10, 20, 30))
            rec_ok["image_sha256"] = hashlib.sha256((root / rec_ok["image_ref"]).read_bytes()).hexdigest()

            rec_hall = by_id["hb-VS-ocr-1-2-0-v2"]
            rec_hall["question"] = "According to the text given in the image, is this logo for Red Bull?"
            rec_hall["raw_response"] = "Yes"
            rec_hall["image_ref"] = "VD/ocr/reddeer.png"
            _write_png(root / rec_hall["image_ref"], size=400, rgb=(40, 50, 60))
            rec_hall["image_sha256"] = hashlib.sha256((root / rec_hall["image_ref"]).read_bytes()).hexdigest()

            rec_chart = by_id["hb-VD-chart-1-0-0-v1"]

            class _MapBackend:
                name = "fake-map-ocr"
                version = "1.0"

                def extract(self, image_path: Path) -> list[Any]:
                    if image_path.name == "redbull.png":
                        return [ocr_mod.OcrLine("Red Bull", 0.95, [[0, 0], [50, 0], [50, 20], [0, 20]])]
                    return [ocr_mod.OcrLine("Red Deer", 0.95, [[0, 0], [50, 0], [50, 20], [0, 20]])]

            eval_map = {
                rec_ok["sample_id"]: {"gt_answer": "1"},
                rec_hall["sample_id"]: {"gt_answer": "0"},
                rec_chart["sample_id"]: {"gt_answer": "1"},
            }
            report, ocr_results = verify_mod.verify_ocr_run(
                [rec_ok, rec_hall, rec_chart],
                eval_map,
                backend=_MapBackend(),
                cache_dir=cache_dir,
                image_root=root,
            )

        self.assertTrue(report["passed"], report)
        self.assertEqual(len(ocr_results), 3)
        self.assertEqual(report["checks"]["chart_evaluated"], 0)
        self.assertEqual(report["metrics"]["evaluated"], 2)
        self.assertEqual(report["metrics"]["claim_correct"], 2)
        self.assertEqual(report["metrics"]["claim_accuracy"], 1.0)
        self.assertEqual(report["metrics"]["tp"], 1)
        self.assertEqual(report["metrics"]["tn"], 1)
        self.assertEqual(report["metrics"]["fp"], 0)
        self.assertEqual(report["metrics"]["fn"], 0)

    def test_verify_cli_self_test_exits_zero_and_writes_json_report(self) -> None:
        verify_mod = self.require_module("worker.hallusion.ocr_verify", "main")
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "ocr_verify_self_test.json"
            verify_mod.main(["--self-test", "--report-out", str(out_path)])
            payload = json.loads(out_path.read_text(encoding="utf-8"))

        self.assertTrue(payload["passed"])
        self.assertEqual(payload["mode"], "self_test")


class _SyntheticProbabilityData:
    """Sixteen valid visual rows: two Dev and two Test rows for each cause class."""

    CLASS_TEMPLATES = {
        "Correct": "hb-VS-ocr-2-1-0-v1",
        "LH": "hb-VS-ocr-1-2-0-v2",
        "VI": "hb-VD-illusion-1-0-0-v1",
        "Mix": "hb-VD-illusion-2-1-0-v2",
    }

    def __init__(self) -> None:
        records_a = build_fixture_contract_a()
        records_b = build_fixture_contract_b()
        records_c, _ = build_fixture_contract_c()
        by_a = {record["sample_id"]: record for record in records_a}
        by_b = {record["sample_id"]: record for record in records_b}
        by_c = {record["sample_id"]: record for record in records_c}

        self.records_a: list[dict[str, Any]] = []
        self.records_b: list[dict[str, Any]] = []
        self.records_c: list[dict[str, Any]] = []
        self.d1_results: list[dict[str, Any]] = []
        group_to_split: dict[str, str] = {}
        sample_to_split: dict[str, str] = {}
        per_class = {"Correct": 0, "LH": 0, "VI": 0, "Mix": 0}

        index = 0
        for split in ("dev", "test"):
            for cause, template_id in self.CLASS_TEMPLATES.items():
                for _ in range(2):
                    index += 1
                    per_class[cause] += 1
                    sample_id = f"hb-synthetic-{cause.lower()}-{index}"
                    group_id = f"{by_a[template_id]['category']}-{by_a[template_id]['subcategory']}-s{index}"
                    pair_key = f"{group_id}-q0"
                    figure_id = str(index)
                    figure_key = f"{group_id}-{figure_id}"

                    record_a = copy.deepcopy(by_a[template_id])
                    record_a.update(
                        {
                            "sample_id": sample_id,
                            "group_id": group_id,
                            "pair_key": pair_key,
                            "set_id": f"s{index}",
                            "figure_id": figure_id,
                            "question_id": "0",
                            "figure_key": figure_key,
                            "image_ref": f"synthetic/{index}.png",
                            "image_sha256": hashlib.sha256(sample_id.encode("utf-8")).hexdigest(),
                        }
                    )
                    record_b = copy.deepcopy(by_b[template_id])
                    record_b.update({"sample_id": sample_id})
                    record_c = copy.deepcopy(by_c[template_id])
                    record_c.update(
                        {
                            "sample_id": sample_id,
                            "group_id": group_id,
                            "pair_key": pair_key,
                            "set_id": f"s{index}",
                            "figure_id": figure_id,
                            "figure_key": figure_key,
                            "split": split,
                            "incomplete_control_pair": False,
                            "data_quality_flag": None,
                        }
                    )
                    self.records_a.append(record_a)
                    self.records_b.append(record_b)
                    self.records_c.append(record_c)
                    self.d1_results.append(
                        {
                            "run_id": record_a["run_id"],
                            "pair_key": pair_key,
                            "sample_ids": [sample_id],
                            "invariant_flag": index % 2,
                            "finding": {
                                "detector_id": "hb-d1-edit-invariance",
                                "claim": "Synthetic D1 evidence.",
                                "verdict": "contradicted" if index % 2 else "supported",
                                "evidence": f"sample_id={sample_id}",
                            },
                        }
                    )
                    group_to_split[group_id] = split
                    sample_to_split[sample_id] = split

        self.splits = SplitAssignment(
            schema_version="1.0",
            seed=42,
            dev_ratio=0.5,
            group_to_split=dict(sorted(group_to_split.items())),
            sample_to_split=dict(sorted(sample_to_split.items())),
            dev_group_ids=tuple(sorted(gid for gid, split in group_to_split.items() if split == "dev")),
            test_group_ids=tuple(sorted(gid for gid, split in group_to_split.items() if split == "test")),
            strata_summary={},
        )


def _crafted_probability_model(
    module: Any,
    class_probabilities: dict[str, float],
) -> dict[str, Any]:
    """Build a valid single_sample model whose posteriors are fixed by its intercepts."""
    classes = ["Correct", "LH", "VI", "Mix"]
    feature_names = list(module.SINGLE_SAMPLE_FEATURES)
    return {
        "schema_version": module.MODEL_SCHEMA_VERSION,
        "detector_id": "hb-prob-single_sample-v1",
        "detector_mode": "single_sample",
        "target": "cause",
        "fit_split": "dev",
        "classes": classes,
        "feature_names": feature_names,
        "normalization": {
            "mean": [0.0] * len(feature_names),
            "scale": [1.0] * len(feature_names),
        },
        "weights": [[0.0] * len(feature_names) for _ in classes],
        "intercepts": [math.log(class_probabilities[name]) for name in classes],
        "l2": module.L2_STRENGTH,
        "optimizer": {"name": "newton_irls", "converged": True, "iterations": 1},
        "training_counts": {"total": 8, "per_class": {name: 2 for name in classes}},
        "thresholds": {"high": 0.5, "low": 0.2},
    }


class HallusionProbabilityDetectorTests(_ModuleContractMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = _SyntheticProbabilityData()

    def test_multinomial_fit_is_dev_only_deterministic_and_json_roundtrippable(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "L2_STRENGTH",
            "fit_prob_detector",
            "predict_prob_detector",
            "save_probability_model",
            "load_probability_model",
        )

        model = module.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            self.data.records_c,
            self.data.splits,
            detector_mode="single_sample",
        )
        repeated = module.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            self.data.records_c,
            self.data.splits,
            detector_mode="single_sample",
        )

        self.assertEqual(model, repeated)
        self.assertEqual(model["target"], "cause")
        self.assertEqual(model["fit_split"], "dev")
        self.assertEqual(model["classes"], ["Correct", "LH", "VI", "Mix"])
        self.assertEqual(model["l2"], 1.0)
        self.assertEqual(module.L2_STRENGTH, 1.0)
        self.assertEqual(model["training_counts"]["total"], 8)
        self.assertEqual(
            model["training_counts"]["per_class"],
            {"Correct": 2, "LH": 2, "VI": 2, "Mix": 2},
        )
        self.assertTrue(model["optimizer"]["converged"])
        self.assertLessEqual(model["thresholds"]["low"], model["thresholds"]["high"])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            module.save_probability_model(model, path)
            loaded = module.load_probability_model(path)
        self.assertEqual(loaded, model)

    def test_optimizer_converges_quickly_on_noisy_multiclass_data(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "_fit_multinomial",
            "_standardize",
        )
        rng = random.Random(11)
        true_weights = (
            (0.9, -0.6, 0.4, 0.0, 0.3, -0.5),
            (-0.7, 0.8, -0.2, 0.5, 0.0, 0.4),
            (0.2, 0.3, -0.9, -0.6, 0.7, 0.1),
            (-0.4, -0.5, 0.7, 0.1, -0.9, 0.0),
        )
        matrix: list[list[float]] = []
        labels: list[int] = []
        for _ in range(90):
            row = [rng.gauss(0.0, 1.0) for _ in range(6)]
            logits = [sum(w * x for w, x in zip(weights, row)) for weights in true_weights]
            maximum = max(logits)
            exponentials = [math.exp(value - maximum) for value in logits]
            total = sum(exponentials)
            probabilities = [value / total for value in exponentials]
            labels.append(rng.choices(range(4), weights=probabilities)[0])
            matrix.append(row)

        self.assertEqual(sorted(set(labels)), [0, 1, 2, 3])
        standardized, _means, _scales = module._standardize(matrix)
        weights, intercepts, diagnostics = module._fit_multinomial(standardized, labels)

        self.assertTrue(diagnostics["converged"])
        self.assertLessEqual(diagnostics["iterations"], 50)
        loss, _gradients, _intercepts = module._objective_and_gradient(
            standardized,
            labels,
            weights,
            intercepts,
        )
        self.assertLess(loss, math.log(4) - 0.10)

    def test_singular_hessian_falls_back_to_gradient_descent(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "_fit_multinomial",
            "_SingularHessian",
            "_standardize",
        )
        rng = random.Random(5)
        matrix = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(12)]
        labels = [index % 4 for index in range(12)]
        standardized, _means, _scales = module._standardize(matrix)

        with mock.patch.object(
            module,
            "_solve_linear_system",
            side_effect=module._SingularHessian("Newton Hessian is singular"),
        ):
            weights, intercepts, diagnostics = module._fit_multinomial(standardized, labels)

        self.assertEqual(len(weights), 4)
        self.assertEqual(len(intercepts), 4)
        self.assertTrue(diagnostics["converged"])
        self.assertEqual(
            diagnostics["name"],
            "full_batch_gradient_descent_backtracking",
        )

    def test_high_risk_band_never_attributes_a_cause_the_model_does_not_believe(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "predict_prob_detector",
            "SINGLE_SAMPLE_FEATURES",
            "MODEL_SCHEMA_VERSION",
            "L2_STRENGTH",
        )
        ambiguous_model = _crafted_probability_model(
            module,
            {"Correct": 0.45, "LH": 0.30, "VI": 0.15, "Mix": 0.10},
        )
        attributed_model = _crafted_probability_model(
            module,
            {"Correct": 0.20, "LH": 0.55, "VI": 0.15, "Mix": 0.10},
        )

        ambiguous = module.predict_prob_detector(
            self.data.records_a,
            self.data.records_b,
            ambiguous_model,
            self.data.splits,
        )[0]
        attributed = module.predict_prob_detector(
            self.data.records_a,
            self.data.records_b,
            attributed_model,
            self.data.splits,
        )[0]

        self.assertEqual(ambiguous["risk_band"], "high")
        self.assertEqual(ambiguous["predicted_cause"], "uncertain")
        self.assertEqual(ambiguous["signals"]["cause_attribution"], "ambiguous")

        self.assertEqual(attributed["risk_band"], "high")
        self.assertEqual(attributed["predicted_cause"], "LH")
        self.assertEqual(attributed["signals"]["cause_attribution"], "attributed")

    def test_evaluation_rejects_malformed_predictions_and_separates_runs(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "fit_prob_detector",
            "predict_prob_detector",
            "evaluate_prob_detector",
        )
        model = module.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            self.data.records_c,
            self.data.splits,
            detector_mode="single_sample",
        )
        predictions = module.predict_prob_detector(
            self.data.records_a,
            self.data.records_b,
            model,
            self.data.splits,
        )

        malformed = copy.deepcopy(predictions[0])
        del malformed["split"]
        with self.assertRaises(HallusionSchemaError):
            module.evaluate_prob_detector([malformed], self.data.records_c)

        test_prediction = next(item for item in predictions if item["split"] == "test")
        foreign = copy.deepcopy(test_prediction)
        foreign["run_id"] = "another-run"

        report = module.evaluate_prob_detector(
            [test_prediction, foreign],
            self.data.records_c,
        )

        self.assertEqual(report["counts"]["scored"], 1)
        self.assertEqual(report["excluded_counts"].get("missing_cause_label"), 1)

    def test_a_malformed_model_raises_a_clear_model_error(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "fit_prob_detector",
            "predict_prob_detector",
            "ProbabilityModelError",
        )
        model = module.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            self.data.records_c,
            self.data.splits,
            detector_mode="single_sample",
        )

        missing_high = copy.deepcopy(model)
        del missing_high["thresholds"]["high"]
        not_a_mapping = copy.deepcopy(model)
        not_a_mapping["thresholds"] = "0.5"

        for broken in (missing_high, not_a_mapping):
            with self.assertRaises(module.ProbabilityModelError):
                module.predict_prob_detector(
                    self.data.records_a,
                    self.data.records_b,
                    broken,
                    self.data.splits,
                )

    def test_fit_refuses_a_split_that_cuts_a_group_across_dev_and_test(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "fit_prob_detector",
            "ProbabilityModelError",
        )
        records_a = copy.deepcopy(self.data.records_a[:2])
        shared_group = "VS-ocr-shared-group"
        for record in records_a:
            record["group_id"] = shared_group
        sample_to_split = dict(self.data.splits.sample_to_split)
        sample_to_split[records_a[0]["sample_id"]] = "dev"
        sample_to_split[records_a[1]["sample_id"]] = "test"
        leaky = SplitAssignment(
            schema_version="1.0",
            seed=42,
            dev_ratio=0.5,
            group_to_split=dict(self.data.splits.group_to_split),
            sample_to_split=sample_to_split,
            dev_group_ids=self.data.splits.dev_group_ids,
            test_group_ids=self.data.splits.test_group_ids,
            strata_summary={},
        )

        with self.assertRaisesRegex(module.ProbabilityModelError, "spans"):
            module.fit_prob_detector(
                records_a,
                self.data.records_b,
                self.data.records_c,
                leaky,
                detector_mode="single_sample",
            )

    def test_evaluation_refuses_predictions_whose_group_spans_dev_and_test(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "evaluate_prob_detector",
            "ProbabilityModelError",
        )
        base = {
            "run_id": "hb-fixture-smolvlm2-001",
            "group_id": "VS-ocr-shared-group",
            "set_id": "1",
            "detector_mode": "single_sample",
            "is_technical_error": False,
            "is_format_violation": False,
            "data_quality_flag": None,
            "p_hallucination": 0.5,
            "p_language_hallucination": 0.2,
            "predicted_cause": "uncertain",
            "risk_band": "medium",
            "verdict": "uncertain",
            "signals": {"p_language_hallucination_inclusive": 0.3},
            "findings": [],
        }
        predictions = [
            validate_contract_e_record({**base, "sample_id": "s-dev", "split": "dev"}),
            validate_contract_e_record({**base, "sample_id": "s-test", "split": "test"}),
        ]

        with self.assertRaisesRegex(module.ProbabilityModelError, "spans"):
            module.evaluate_prob_detector(predictions, self.data.records_c)

    def test_evaluation_accepts_contract_e_rows_without_run_id_or_group_id(self) -> None:
        module = self.require_module("worker.hallusion.prob_detector", "evaluate_prob_detector")
        predictions = copy.deepcopy(build_fixture_contract_e())
        del predictions[0]["group_id"]
        test_total = sum(1 for item in predictions if item["split"] == "test")

        report = module.evaluate_prob_detector(predictions, self.data.records_c)

        self.assertEqual(report["split"], "test")
        self.assertEqual(report["counts"]["total"], test_total)
        self.assertEqual(report["counts"]["scored"], 0)
        self.assertEqual(
            report["excluded_counts"]["missing_cause_label"],
            test_total,
        )

    def test_evaluation_excludes_incomplete_control_pairs(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "fit_prob_detector",
            "predict_prob_detector",
            "evaluate_prob_detector",
        )
        model = module.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            self.data.records_c,
            self.data.splits,
            detector_mode="single_sample",
        )
        predictions = module.predict_prob_detector(
            self.data.records_a,
            self.data.records_b,
            model,
            self.data.splits,
        )
        test_prediction = next(item for item in predictions if item["split"] == "test")
        cause = copy.deepcopy(
            next(
                record
                for record in self.data.records_c
                if record["sample_id"] == test_prediction["sample_id"]
            )
        )
        cause["incomplete_control_pair"] = True

        report = module.evaluate_prob_detector([test_prediction], [cause])

        self.assertEqual(report["counts"]["scored"], 0)
        self.assertEqual(report["counts"]["excluded"], 1)
        self.assertEqual(report["excluded_counts"]["incomplete_control_pair"], 1)

    def test_evaluation_excludes_cause_rows_that_are_not_scored_classes(self) -> None:
        module = self.require_module("worker.hallusion.prob_detector", "evaluate_prob_detector")
        causes, _ = build_fixture_contract_c()
        by_id = {record["sample_id"]: record for record in causes}
        template = next(
            row
            for row in build_fixture_contract_e()
            if row["split"] == "test" and row["risk_band"] != "excluded"
        )
        # A foreign Contract E row that forgot to mark the technical error as excluded.
        error_cause = next(
            record
            for record in causes
            if record["is_technical_error"] and record["split"] == "test"
        )
        prediction = copy.deepcopy(template)
        prediction.update(
            {
                "sample_id": error_cause["sample_id"],
                "run_id": error_cause["run_id"],
                "split": "test",
                "is_technical_error": False,
                "is_format_violation": False,
                "data_quality_flag": None,
                "risk_band": "medium",
                "verdict": "uncertain",
                "predicted_cause": "uncertain",
                "p_hallucination": 0.5,
                "p_language_hallucination": 0.2,
                "signals": {"p_language_hallucination_inclusive": 0.3},
                "findings": [],
            }
        )
        self.assertIn(error_cause["cause"], {"technical_error", "format_violation"})
        self.assertNotIn(error_cause["cause"], set(module.CLASSES))

        report = module.evaluate_prob_detector([prediction], [error_cause])

        self.assertEqual(report["counts"]["scored"], 0)
        self.assertEqual(report["excluded_counts"]["technical_error"], 1)
        self.assertEqual(by_id[error_cause["sample_id"]]["cause"], error_cause["cause"])

    def test_evaluation_falls_back_when_the_inclusive_signal_is_missing(self) -> None:
        module = self.require_module("worker.hallusion.prob_detector", "evaluate_prob_detector")
        causes, _ = build_fixture_contract_c()
        by_id = {record["sample_id"]: record for record in causes}
        row = next(
            item
            for item in build_fixture_contract_e()
            if item["split"] == "test"
            and item["risk_band"] != "excluded"
            and by_id.get(item["sample_id"], {}).get("cause")
            in {"Correct", "LH", "VI", "Mix"}
        )
        prediction = copy.deepcopy(row)
        prediction["run_id"] = by_id[row["sample_id"]]["run_id"]
        self.assertNotIn("p_language_hallucination_inclusive", prediction["signals"])

        report = module.evaluate_prob_detector([prediction], [by_id[row["sample_id"]]])

        self.assertEqual(report["counts"]["scored"], 1)
        self.assertEqual(report["inclusive_signal_fallbacks"], 1)

    def test_probability_inputs_from_another_run_are_rejected(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "fit_prob_detector",
            "predict_prob_detector",
            "ProbabilityModelError",
        )
        model = module.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            self.data.records_c,
            self.data.splits,
            detector_mode="single_sample",
        )
        sample_id = self.data.records_a[0]["sample_id"]
        foreign_ocr = [
            {
                "run_id": "another-run",
                "sample_id": sample_id,
                "status": "evaluated",
                "ocr_conflict_signal": 1,
                "finding": None,
            }
        ]
        foreign_d1 = [
            {
                "run_id": "another-run",
                "pair_key": "VS-ocr-foreign",
                "sample_ids": [sample_id],
                "invariant_flag": 1,
                "finding": {
                    "detector_id": "hb-d1-edit-invariance",
                    "claim": "foreign",
                    "verdict": "contradicted",
                    "evidence": "foreign",
                },
            }
        ]

        for kwargs in ({"ocr_records": foreign_ocr}, {"d1_results": foreign_d1}):
            with self.assertRaisesRegex(module.ProbabilityModelError, "run_id"):
                module.predict_prob_detector(
                    self.data.records_a,
                    self.data.records_b,
                    model,
                    self.data.splits,
                    **kwargs,
                )

    def test_newton_failures_fall_back_to_gradient_descent(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "_fit_multinomial",
            "_standardize",
            "_NewtonFailure",
        )
        rng = random.Random(5)
        matrix = [[rng.gauss(0.0, 1.0) for _ in range(4)] for _ in range(12)]
        labels = [index % 4 for index in range(12)]
        standardized, _means, _scales = module._standardize(matrix)

        with mock.patch.object(
            module,
            "_newton_optimize",
            side_effect=module._NewtonFailure("Newton optimizer did not converge"),
        ):
            weights, intercepts, diagnostics = module._fit_multinomial(standardized, labels)

        self.assertEqual(len(weights), 4)
        self.assertEqual(len(intercepts), 4)
        self.assertTrue(diagnostics["converged"])
        self.assertEqual(diagnostics["name"], "full_batch_gradient_descent_backtracking")

    def test_fit_error_reports_per_class_counts(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "fit_prob_detector",
            "ProbabilityModelError",
        )
        records_c = copy.deepcopy(self.data.records_c)
        dev_lh = [
            record
            for record in records_c
            if record["split"] == "dev" and record["cause"] == "LH"
        ]
        self.assertGreaterEqual(len(dev_lh), 2)
        dev_lh[0]["cause"] = "Correct"
        dev_lh[0]["eval_all_cause"] = "Correct"
        dev_lh[0]["is_correct"] = True
        dev_lh[0]["is_hallucination"] = False
        dev_lh[0]["is_lh_strict"] = False
        dev_lh[0]["is_lh_inclusive"] = False
        dev_lh[0]["parsed_pred"] = dev_lh[0]["gt_answer"]

        with self.assertRaisesRegex(module.ProbabilityModelError, "per_class"):
            module.fit_prob_detector(
                self.data.records_a,
                self.data.records_b,
                records_c,
                self.data.splits,
                detector_mode="single_sample",
            )

    def test_ocr_technical_error_never_sets_both_contract_e_error_flags(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "fit_prob_detector",
            "predict_prob_detector",
        )
        model = module.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            self.data.records_c,
            self.data.splits,
            detector_mode="single_sample",
        )
        records_a = build_fixture_contract_a()
        records_b = build_fixture_contract_b()
        splits = build_group_splits(records_a, dev_ratio=0.30, seed=42)
        sample_id = "hb-VD-chart-1-0-0-v1"
        ocr_records = [
            {
                "run_id": records_a[0]["run_id"],
                "sample_id": sample_id,
                "status": "technical_error",
                "ocr_conflict_signal": 0,
                "finding": None,
            }
        ]

        predictions = module.predict_prob_detector(
            records_a,
            records_b,
            model,
            splits,
            ocr_records=ocr_records,
        )
        prediction = next(item for item in predictions if item["sample_id"] == sample_id)

        self.assertTrue(prediction["is_technical_error"])
        self.assertFalse(prediction["is_format_violation"])
        self.assertEqual(prediction["predicted_cause"], "technical_error")
        self.assertEqual(prediction["risk_band"], "excluded")

    def test_predictions_are_contract_e_and_probabilities_remain_coherent(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "fit_prob_detector",
            "predict_prob_detector",
        )
        model = module.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            self.data.records_c,
            self.data.splits,
            detector_mode="single_sample",
        )

        predictions = module.predict_prob_detector(
            self.data.records_a,
            self.data.records_b,
            model,
            self.data.splits,
        )

        self.assertEqual(len(predictions), 16)
        for prediction in predictions:
            validate_contract_e_record(prediction)
            self.assertIsNotNone(prediction["p_hallucination"])
            self.assertIsNotNone(prediction["p_language_hallucination"])
            self.assertLessEqual(
                prediction["p_language_hallucination"],
                prediction["p_hallucination"],
            )
            class_probabilities = prediction["signals"]["class_probabilities"]
            self.assertAlmostEqual(sum(class_probabilities.values()), 1.0)
            self.assertAlmostEqual(
                prediction["p_hallucination"],
                class_probabilities["LH"]
                + class_probabilities["VI"]
                + class_probabilities["Mix"],
            )
            self.assertAlmostEqual(
                prediction["p_language_hallucination"],
                class_probabilities["LH"],
            )
            self.assertNotIn("d1_invariant_flag", prediction["signals"])

    def test_fit_uses_cause_not_eval_all_cause(self) -> None:
        module = self.require_module("worker.hallusion.prob_detector", "fit_prob_detector")
        records_c = copy.deepcopy(self.data.records_c)
        dev_vi = next(
            record
            for record in records_c
            if record["split"] == "dev" and record["cause"] == "VI"
        )
        dev_vi["eval_all_cause"] = "LH"

        model = module.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            records_c,
            self.data.splits,
            detector_mode="single_sample",
        )

        self.assertEqual(model["training_counts"]["per_class"]["VI"], 2)
        self.assertEqual(model["training_counts"]["per_class"]["LH"], 2)

    def test_test_labels_cannot_change_fit(self) -> None:
        module = self.require_module("worker.hallusion.prob_detector", "fit_prob_detector")
        baseline = module.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            self.data.records_c,
            self.data.splits,
            detector_mode="single_sample",
        )
        poisoned = copy.deepcopy(self.data.records_c)
        for record in poisoned:
            if record["split"] == "test":
                record["cause"] = "poisoned-test-label"

        fitted = module.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            poisoned,
            self.data.splits,
            detector_mode="single_sample",
        )

        self.assertEqual(fitted, baseline)

    def test_fit_fails_clearly_when_dev_is_too_small_or_missing_a_class(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "ProbabilityModelError",
            "fit_prob_detector",
        )
        sample_to_split = dict(self.data.splits.sample_to_split)
        dev_samples = [sample for sample, split in sample_to_split.items() if split == "dev"]
        moved = dev_samples[-1]
        sample_to_split[moved] = "test"
        group_to_split = dict(self.data.splits.group_to_split)
        moved_record = next(
            record for record in self.data.records_a if record["sample_id"] == moved
        )
        group_to_split[moved_record["group_id"]] = "test"
        reduced = SplitAssignment(
            schema_version="1.0",
            seed=42,
            dev_ratio=0.5,
            group_to_split=group_to_split,
            sample_to_split=sample_to_split,
            dev_group_ids=tuple(sorted(gid for gid, split in group_to_split.items() if split == "dev")),
            test_group_ids=tuple(sorted(gid for gid, split in group_to_split.items() if split == "test")),
            strata_summary={},
        )

        with self.assertRaisesRegex(module.ProbabilityModelError, "at least 8"):
            module.fit_prob_detector(
                self.data.records_a,
                self.data.records_b,
                self.data.records_c,
                reduced,
                detector_mode="single_sample",
            )

    def test_missing_controls_and_paired_d1_never_receive_fabricated_probabilities(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "fit_prob_detector",
            "predict_prob_detector",
        )
        single_model = module.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            self.data.records_c,
            self.data.splits,
            detector_mode="single_sample",
        )
        missing_sample = self.data.records_a[0]["sample_id"]
        reduced_b = [
            record for record in self.data.records_b if record["sample_id"] != missing_sample
        ]

        missing_prediction = module.predict_prob_detector(
            self.data.records_a,
            reduced_b,
            single_model,
            self.data.splits,
        )[0]
        validate_contract_e_record(missing_prediction)
        self.assertEqual(missing_prediction["risk_band"], "excluded")
        self.assertEqual(missing_prediction["verdict"], "uncertain")
        self.assertEqual(missing_prediction["predicted_cause"], "uncertain")
        self.assertIsNone(missing_prediction["p_hallucination"])
        self.assertIsNone(missing_prediction["p_language_hallucination"])
        self.assertFalse(missing_prediction["signals"]["d2_available"])
        self.assertIn("missing_perturb_record", missing_prediction["signals"]["unavailable_reasons"])

        paired_model = module.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            self.data.records_c,
            self.data.splits,
            detector_mode="paired_audit",
            d1_results=self.data.d1_results,
        )
        missing_d1 = module.predict_prob_detector(
            self.data.records_a,
            self.data.records_b,
            paired_model,
            self.data.splits,
            d1_results=self.data.d1_results[1:],
        )[0]
        validate_contract_e_record(missing_d1)
        self.assertEqual(missing_d1["risk_band"], "excluded")
        self.assertIsNone(missing_d1["p_hallucination"])
        self.assertFalse(missing_d1["signals"]["d1_available"])

    def test_fixture_exclusions_remain_separate_from_hallucination(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "fit_prob_detector",
            "predict_prob_detector",
        )
        model = module.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            self.data.records_c,
            self.data.splits,
            detector_mode="single_sample",
        )
        records_a = build_fixture_contract_a()
        records_b = build_fixture_contract_b()
        splits = build_group_splits(records_a, dev_ratio=0.30, seed=42)

        predictions = module.predict_prob_detector(records_a, records_b, model, splits)
        by_id = {prediction["sample_id"]: prediction for prediction in predictions}

        for prediction in predictions:
            validate_contract_e_record(prediction)
        self.assertEqual(len(predictions), 24)

        v0 = by_id["hb-VS-ocr-1-0-0-v0"]
        self.assertEqual(v0["risk_band"], "excluded")
        self.assertEqual(v0["predicted_cause"], "uncertain")
        self.assertIsNone(v0["p_hallucination"])

        technical = by_id["hb-VD-figure-1-0-0-v1"]
        self.assertTrue(technical["is_technical_error"])
        self.assertEqual(technical["predicted_cause"], "technical_error")
        self.assertEqual(technical["risk_band"], "excluded")

        format_violation = by_id["hb-VD-chart-1-0-0-v1"]
        self.assertTrue(format_violation["is_format_violation"])
        self.assertEqual(format_violation["predicted_cause"], "format_violation")

        dataset_issue = by_id["hb-VS-map-10-2-1-v2"]
        self.assertEqual(dataset_issue["data_quality_flag"], "source_label_conflict")
        self.assertEqual(dataset_issue["predicted_cause"], "uncertain")
        self.assertEqual(dataset_issue["risk_band"], "excluded")
        self.assertIsNone(dataset_issue["p_hallucination"])

    def test_locked_test_evaluation_reports_ranking_and_calibration_metrics(self) -> None:
        module = self.require_module(
            "worker.hallusion.prob_detector",
            "fit_prob_detector",
            "predict_prob_detector",
            "evaluate_prob_detector",
        )
        model = module.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            self.data.records_c,
            self.data.splits,
            detector_mode="single_sample",
        )
        predictions = module.predict_prob_detector(
            self.data.records_a,
            self.data.records_b,
            model,
            self.data.splits,
        )

        report = module.evaluate_prob_detector(predictions, self.data.records_c)

        self.assertEqual(report["split"], "test")
        self.assertEqual(report["counts"], {"total": 8, "scored": 8, "excluded": 0})
        for key in (
            "p_hallucination",
            "p_language_hallucination_strict",
            "p_language_hallucination_inclusive",
        ):
            self.assertEqual(report[key]["counts"]["total"], 8)
            self.assertIn("auroc", report[key])
            self.assertIn("auprc", report[key])
            self.assertIn("brier", report[key])
            self.assertIn("ece", report[key])
        self.assertEqual(report["excluded_counts"], {})

    def test_predict_api_cannot_accept_ground_truth(self) -> None:
        module = self.require_module("worker.hallusion.prob_detector", "predict_prob_detector")

        parameters = inspect.signature(module.predict_prob_detector).parameters

        self.assertNotIn("records_c", parameters)
        self.assertNotIn("ground_truth", parameters)
        self.assertNotIn("gt_answer", parameters)


class HallusionReviewPackTests(_ModuleContractMixin, unittest.TestCase):
    @staticmethod
    def _review_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        records_a = build_fixture_contract_a()
        by_id = {record["sample_id"]: record for record in records_a}
        templates = {
            "ocr": ("hb-VS-ocr-2-1-0-v1", "hb-VS-ocr-2-2-0-v2"),
            "table": ("hb-VS-table-3-1-0-v1", "hb-VS-table-3-2-0-v2"),
        }
        records: list[dict[str, Any]] = []
        predictions: list[dict[str, Any]] = []
        for group_index in range(40):
            subcategory = "ocr" if group_index < 20 else "table"
            group_id = f"VS-{subcategory}-review-{group_index}"
            pair_key = f"{group_id}-q0"
            risk_band = ("high", "medium", "low")[group_index % 3]
            flagged = group_index % 4 == 0
            for figure_index, template_id in enumerate(templates[subcategory]):
                sample_id = f"hb-review-{subcategory}-{group_index}-{figure_index}"
                record = copy.deepcopy(by_id[template_id])
                record.update(
                    {
                        "sample_id": sample_id,
                        "group_id": group_id,
                        "pair_key": pair_key,
                        "set_id": f"review-{group_index}",
                        "figure_id": str(figure_index),
                        "figure_key": f"{group_id}-{figure_index}",
                        "image_ref": f"review/{subcategory}/{group_index}_{figure_index}.png",
                        "image_sha256": hashlib.sha256(sample_id.encode("utf-8")).hexdigest(),
                    }
                )
                records.append(record)
                predictions.append(
                    validate_contract_e_record(
                        {
                            "run_id": record["run_id"],
                            "sample_id": sample_id,
                            "group_id": group_id,
                            "set_id": record["set_id"],
                            "split": "test",
                            "detector_mode": "paired_audit",
                            "is_technical_error": False,
                            "is_format_violation": False,
                            "data_quality_flag": None,
                            "p_hallucination": {"high": 0.9, "medium": 0.5, "low": 0.1}[risk_band],
                            "p_language_hallucination": 0.2,
                            "predicted_cause": {"high": "LH", "medium": "uncertain", "low": "Correct"}[risk_band],
                            "risk_band": risk_band,
                            "verdict": {"high": "contradicted", "medium": "uncertain", "low": "supported"}[risk_band],
                            "signals": {
                                "d1_invariant_flag": 1 if flagged else 0,
                                "ocr_conflict_signal": 1 if flagged and figure_index == 0 else 0,
                            },
                            "findings": [],
                        }
                    )
                )
        return records, predictions

    def test_review_pack_selects_whole_test_groups_and_blinds_reviewers(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "build_review_pack")
        records_a, predictions = self._review_records()

        with tempfile.TemporaryDirectory() as tmp:
            first_dir = Path(tmp) / "first"
            second_dir = Path(tmp) / "second"
            first = module.build_review_pack(records_a, predictions, first_dir)
            second = module.build_review_pack(records_a, predictions, second_dir)

            csv_text = first["csv"].read_text(encoding="utf-8-sig")
            jsonl_rows = [
                json.loads(line)
                for line in first["jsonl"].read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            report = json.loads(first["selection_report"].read_text(encoding="utf-8"))

        self.assertEqual(first["selected_sample_ids"], second["selected_sample_ids"])
        self.assertEqual(len(first["selected_sample_ids"]), 70)
        self.assertEqual(len(jsonl_rows), 70)
        self.assertEqual(report["counts"]["total"], 70)
        self.assertTrue(50 <= report["counts"]["total"] <= 80)
        self.assertGreaterEqual(report["counts"]["by_subcategory"]["ocr"], 30)
        self.assertGreaterEqual(report["counts"]["by_subcategory"]["table"], 30)
        self.assertEqual(report["deviations"]["exact_target"], True)

        selected = set(first["selected_sample_ids"])
        groups = {record["group_id"] for record in records_a if record["sample_id"] in selected}
        for group_id in groups:
            members = {
                record["sample_id"] for record in records_a if record["group_id"] == group_id
            }
            self.assertTrue(members <= selected, group_id)

        header = csv_text.splitlines()[0].split(",")
        self.assertEqual(
            header,
            [
                "annotation_id",
                "sample_id",
                "run_id",
                "dataset_id",
                "model_id",
                "image_ref",
                "question",
                "response",
                "label",
                "reason",
                "evidence",
                "annotator_id",
                "annotation_status",
                "review_status",
            ],
        )
        forbidden = {
            "reference",
            "gt_answer",
            "p_hallucination",
            "p_language_hallucination",
            "predicted_cause",
            "risk_band",
            "verdict",
            "findings",
        }
        self.assertTrue(forbidden.isdisjoint(header))
        self.assertTrue(forbidden.isdisjoint(jsonl_rows[0]))
        self.assertEqual(jsonl_rows[0]["label"], "")
        self.assertEqual(jsonl_rows[0]["annotation_status"], "UNLABELED")
        self.assertEqual(jsonl_rows[0]["review_status"], "PENDING")

    def test_review_pack_reports_small_cohort_without_splitting_groups(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "build_review_pack")
        records_a, predictions = self._review_records()
        records_a = records_a[:4]
        selected_ids = {record["sample_id"] for record in records_a}
        predictions = [item for item in predictions if item["sample_id"] in selected_ids]

        with tempfile.TemporaryDirectory() as tmp:
            result = module.build_review_pack(records_a, predictions, Path(tmp))
            report = json.loads(result["selection_report"].read_text(encoding="utf-8"))

        self.assertEqual(len(result["selected_sample_ids"]), 4)
        self.assertTrue(report["deviations"]["below_minimum"])
        self.assertEqual(report["counts"]["total"], 4)

    def test_reviewer_comparison_computes_kappa_and_exports_disagreements(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "compare_reviewers")
        header = "sample_id,label,reason,evidence,annotator_id\n"
        reviewer_a = header + (
            "s1,correct,r1,e1,vu\n"
            "s2,false_premise,r2,e2,vu\n"
            "s3,unclear,r3,e3,vu\n"
            "s4,correct,r4,e4,vu\n"
            "s5,correct,r5,e5,vu\n"
        )
        reviewer_b = header + (
            "s1,correct,r1,e1,truong\n"
            "s2,false_premise,r2,e2,truong\n"
            "s3,false_premise,r3,e3,truong\n"
            "s4,correct,r4,e4,truong\n"
            "s5,,r5,e5,truong\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path_a = root / "review_vu.csv"
            path_b = root / "review_truong.csv"
            path_a.write_text(reviewer_a, encoding="utf-8")
            path_b.write_text(reviewer_b, encoding="utf-8")
            before_a = path_a.read_bytes()
            before_b = path_b.read_bytes()

            result = module.compare_reviewers(path_a, path_b, root / "comparison")
            disagreements = result["disagreements"].read_text(encoding="utf-8-sig")
            self.assertEqual(path_a.read_bytes(), before_a)
            self.assertEqual(path_b.read_bytes(), before_b)

        self.assertEqual(result["report"]["shared_samples"], 4)
        self.assertEqual(result["report"]["missing_labels"], {"reviewer_a": 0, "reviewer_b": 1})
        self.assertAlmostEqual(result["report"]["cohen_kappa"], 0.6)
        self.assertEqual(result["report"]["disagreement_count"], 1)
        self.assertIn("s3", disagreements)
        self.assertNotIn("s5", disagreements)

    def test_review_cli_refuses_to_overwrite_inputs_or_compare_a_file_with_itself(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "main")
        records_a, predictions = HallusionReviewPackTests._review_records()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            export_dir = root / "export"
            export_dir.mkdir()
            baseline = export_dir / "manual_review_70.csv"
            prediction_path = root / "predictions.jsonl"
            write_jsonl(baseline, records_a)
            write_jsonl(prediction_path, predictions)
            before = baseline.read_bytes()

            with self.assertRaises(SystemExit):
                module.main(
                    [
                        "export",
                        "--baseline",
                        str(baseline),
                        "--predictions",
                        str(prediction_path),
                        "--output-dir",
                        str(export_dir),
                    ]
                )
            self.assertEqual(baseline.read_bytes(), before)

            review = root / "review.csv"
            review.write_text(
                "sample_id,label,reason,evidence,annotator_id\ns1,correct,r,e,vu\n",
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit):
                module.main(
                    [
                        "compare",
                        "--review-a",
                        str(review),
                        "--review-b",
                        str(review),
                        "--output-dir",
                        str(root / "compare"),
                    ]
                )
            self.assertFalse((root / "compare" / "reviewer_agreement.json").exists())

    def test_review_labels_are_normalized_and_unknown_labels_are_rejected(self) -> None:
        module = self.require_module(
            "worker.hallusion.review_pack",
            "score_against_gold",
            "_outcome",
        )
        predictions = [
            validate_contract_e_record(
                {
                    "run_id": "hb-fixture-smolvlm2-001",
                    "sample_id": sample_id,
                    "set_id": "1",
                    "split": "test",
                    "detector_mode": "single_sample",
                    "is_technical_error": False,
                    "is_format_violation": False,
                    "data_quality_flag": None,
                    "p_hallucination": 0.1,
                    "p_language_hallucination": 0.05,
                    "predicted_cause": "Correct",
                    "risk_band": "low",
                    "verdict": "supported",
                    "signals": {},
                    "findings": [],
                }
            )
            for sample_id in ("s1", "s2")
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review_path = root / "final_review.csv"
            review_path.write_text(
                "sample_id,label,reason,evidence,annotator_id\n"
                "s1,Correct ,r,e,trung\n"
                "s2,   ,r,e,trung\n",
                encoding="utf-8",
            )
            result = module.score_against_gold(review_path, predictions, root / "score")

        # "Correct " must behave like "correct", and a blank cell is an unlabelled row.
        self.assertEqual(result["report"]["outcomes"]["true_negative"], 1)
        self.assertEqual(result["report"]["counts"]["missing_gold_label"], 1)
        self.assertEqual(result["report"]["counts"]["scored"], 1)

        with self.assertRaisesRegex(ValueError, "gold label"):
            module._outcome("maybe", "correct")
        with self.assertRaisesRegex(ValueError, "detector label"):
            module._outcome("correct", "maybe")

    def test_review_pack_rejects_predictions_from_another_run(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "build_review_pack")
        records_a, predictions = HallusionReviewPackTests._review_records()
        foreign = copy.deepcopy(predictions[0])
        foreign["run_id"] = "another-run"

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "run_id"):
                module.build_review_pack(records_a, [foreign, *predictions[1:]], Path(tmp))

    @staticmethod
    def _write_comparison_model_dir(root: Path, name: str, **overrides: Any) -> Path:
        model_dir = root / name
        model_dir.mkdir(parents=True, exist_ok=True)
        values: dict[str, Any] = {
            "aAcc": 0.5,
            "fAcc": 0.4,
            "qAcc": 0.3,
            "LH": 0.1,
            "VI": 0.2,
            "Mix": 0.15,
            "d1_f1": 0.85,
            "d2_non_lh": 0.6,
            "d2_vi": 0.55,
            "single": (0.62, 0.45, 0.24, 0.11),
            "paired": (0.73, 0.58, 0.21, 0.08),
            "delta_qacc": 0.04,
        }
        values.update(overrides)
        single_auroc, single_auprc, single_brier, single_ece = values["single"]
        paired_auroc, paired_auprc, paired_brier, paired_ece = values["paired"]
        payloads = {
            "decision_tree_summary.json": {
                "metrics": {
                    "aAcc": values["aAcc"],
                    "fAcc": values["fAcc"],
                    "qAcc": values["qAcc"],
                },
                "cause_rates_clean": {
                    "Correct": 0.55,
                    "LH": values["LH"],
                    "VI": values["VI"],
                    "Mix": values["Mix"],
                },
            },
            "d1_eval.json": {"groups": {"overall": {"f1": values["d1_f1"]}}},
            "d2_eval.json": {
                "cuts": {
                    "lh_vs_non_lh": {
                        "strict": {
                            "test": {"scores": {"score_comb": {"auroc": values["d2_non_lh"]}}}
                        }
                    },
                    "lh_vs_vi": {
                        "strict": {
                            "test": {"scores": {"score_comb": {"auroc": values["d2_vi"]}}}
                        }
                    },
                }
            },
            "prob_eval_single_sample.json": {
                "split": "test",
                "p_hallucination": {
                    "auroc": single_auroc,
                    "auprc": single_auprc,
                    "brier": single_brier,
                    "ece": single_ece,
                },
            },
            "prob_eval_paired_audit.json": {
                "split": "test",
                "p_hallucination": {
                    "auroc": paired_auroc,
                    "auprc": paired_auprc,
                    "brier": paired_brier,
                    "ece": paired_ece,
                },
            },
            "vcd_report.json": {
                "overall": {"delta": {"qAcc": values["delta_qacc"]}}
            },
        }
        for filename, payload in payloads.items():
            (model_dir / filename).write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
        return model_dir

    def test_compare_models_exports_three_model_columns_without_nan_or_inf(self) -> None:
        module = self.require_module(
            "worker.hallusion.review_pack",
            "COMPARISON_COLUMNS",
            "export_model_comparison",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            smol = self._write_comparison_model_dir(
                root,
                "smolvlm2",
                aAcc=0.31,
                fAcc=0.41,
                qAcc=0.21,
                LH=0.11,
                VI=0.16,
                Mix=0.14,
                d1_f1=0.81,
                d2_non_lh=0.66,
                d2_vi=0.57,
                single=(0.63, 0.46, 0.23, 0.12),
                paired=(0.71, 0.56, 0.20, 0.09),
                delta_qacc=0.03,
            )
            qwen = self._write_comparison_model_dir(
                root,
                "qwen3-vl",
                aAcc=0.45,
                fAcc=0.52,
                qAcc=0.34,
                LH=0.09,
                VI=0.18,
                Mix=0.17,
                d1_f1=0.88,
                d2_non_lh=0.71,
                d2_vi=0.61,
                single=(0.72, 0.55, 0.19, 0.07),
                paired=(0.79, 0.64, 0.16, 0.05),
                delta_qacc=-0.01,
            )
            phi4 = self._write_comparison_model_dir(
                root,
                "phi4",
                aAcc=0.595217,
                fAcc=0.309249,
                qAcc=0.247788,
                LH=0.089686,
                VI=0.156951,
                Mix=0.150673,
                d1_f1=0.904538,
                d2_non_lh=0.640697,
                d2_vi=0.595088,
                single=(0.663663, 0.516793, 0.231038, 0.11582),
                paired=(0.731013, 0.587941, 0.207485, 0.08323),
                delta_qacc=0.039823,
            )
            output_json = root / "comparison.json"
            output_md = root / "comparison.md"
            result = module.export_model_comparison(
                [("SmolVLM2", smol), ("Qwen3-VL", qwen), ("Phi-4", phi4)],
                output_json,
                output_md,
            )
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            output_json_text = output_json.read_text(encoding="utf-8")
            markdown = output_md.read_text(encoding="utf-8")

        self.assertEqual(result["payload"], payload)
        self.assertEqual(payload["schema_version"], "1.0")
        self.assertEqual(payload["columns"], list(module.COMPARISON_COLUMNS))
        self.assertEqual(
            [row["label"] for row in payload["models"]],
            ["SmolVLM2", "Qwen3-VL", "Phi-4"],
        )
        phi = payload["models"][2]
        self.assertAlmostEqual(phi["metrics"]["aAcc"], 0.595217)
        self.assertAlmostEqual(phi["causes"]["LH"], 0.089686)
        self.assertAlmostEqual(phi["d1"]["f1"], 0.904538)
        self.assertAlmostEqual(phi["d2"]["lh_vs_non_lh_auroc"], 0.640697)
        self.assertAlmostEqual(phi["d2"]["lh_vs_vi_auroc"], 0.595088)
        self.assertAlmostEqual(phi["p_hallucination"]["single_sample"]["auroc"], 0.663663)
        self.assertAlmostEqual(phi["p_hallucination"]["paired_audit"]["ece"], 0.08323)
        self.assertAlmostEqual(phi["vcd"]["delta_qAcc"], 0.039823)

        header = "| " + " | ".join(module.COMPARISON_COLUMNS) + " |"
        self.assertIn(header, markdown)
        for column in (
            "aAcc",
            "fAcc",
            "qAcc",
            "LH",
            "VI",
            "Mix",
            "D1 F1",
            "D2 AUROC (LH vs non-LH)",
            "D2 AUROC (LH vs VI)",
            "p_hallucination AUROC (single_sample)",
            "p_hallucination AUPRC (single_sample)",
            "p_hallucination Brier (single_sample)",
            "p_hallucination ECE (single_sample)",
            "p_hallucination AUROC (paired_audit)",
            "p_hallucination AUPRC (paired_audit)",
            "p_hallucination Brier (paired_audit)",
            "p_hallucination ECE (paired_audit)",
            "VCD ΔqAcc",
        ):
            self.assertIn(column, header)
        for label in ("SmolVLM2", "Qwen3-VL", "Phi-4"):
            self.assertIn(f"| {label} |", markdown)
        self.assertIn("+3.98 pp", markdown)
        self.assertIn("-1.00 pp", markdown)
        self.assertNotRegex(markdown, r"(?i)\b(?:nan|inf|infinity)\b")
        self.assertNotIn("NaN", output_json_text)

    def test_compare_models_reports_missing_files_and_rejects_non_finite_values(self) -> None:
        module = self.require_module(
            "worker.hallusion.review_pack",
            "export_model_comparison",
            "summarize_model_results",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir = self._write_comparison_model_dir(root, "phi4")
            (model_dir / "d2_eval.json").unlink()
            output_json = root / "out.json"
            output_md = root / "out.md"
            with self.assertRaisesRegex(ValueError, r"missing required input file.*d2_eval\.json"):
                module.export_model_comparison(
                    [("Phi-4", model_dir)], output_json, output_md
                )
            self.assertFalse(output_json.exists())
            self.assertFalse(output_md.exists())

            self._write_comparison_model_dir(root, "phi4")
            d2_path = model_dir / "d2_eval.json"
            d2_payload = json.loads(d2_path.read_text(encoding="utf-8"))
            d2_payload["cuts"]["lh_vs_non_lh"]["strict"]["test"]["scores"]["score_comb"][
                "auroc"
            ] = float("nan")
            d2_path.write_text(json.dumps(d2_payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "finite"):
                module.summarize_model_results("Phi-4", model_dir)

            self._write_comparison_model_dir(root, "phi4")
            prob_path = model_dir / "prob_eval_paired_audit.json"
            prob_payload = json.loads(prob_path.read_text(encoding="utf-8"))
            prob_payload["p_hallucination"]["ece"] = float("inf")
            prob_path.write_text(json.dumps(prob_payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "finite"):
                module.summarize_model_results("Phi-4", model_dir)

    def test_compare_models_cli_accepts_labeled_and_unlabeled_directories(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "main")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            smol = self._write_comparison_model_dir(root, "smolvlm2-2.2b-instruct")
            phi4 = self._write_comparison_model_dir(root, "phi4-multimodal-instruct")
            output_json = root / "comparison.json"
            output_md_path = root / "comparison.md"

            module.main(
                [
                    "compare-models",
                    "--model-dir",
                    str(smol),
                    "--model-dir",
                    f"Phi-4={phi4}",
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md_path),
                ]
            )
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            markdown = output_md_path.read_text(encoding="utf-8")

            missing_dir = root / "missing-model"
            missing_dir.mkdir()
            with self.assertRaises(SystemExit):
                module.main(
                    [
                        "compare-models",
                        "--model-dir",
                        f"Broken={missing_dir}",
                        "--output-json",
                        str(root / "bad.json"),
                        "--output-md",
                        str(root / "bad.md"),
                    ]
                )
            self.assertFalse((root / "bad.json").exists())

        self.assertEqual(
            [row["label"] for row in payload["models"]],
            ["smolvlm2-2.2b-instruct", "Phi-4"],
        )
        self.assertIn("| smolvlm2-2.2b-instruct |", markdown)
        self.assertIn("| Phi-4 |", markdown)

    def test_review_pack_handles_contract_a_without_group_id(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "build_review_pack")
        records_a, predictions = HallusionReviewPackTests._review_records()
        for record in records_a:
            record.pop("group_id", None)

        with tempfile.TemporaryDirectory() as tmp:
            result = module.build_review_pack(records_a, predictions, Path(tmp))

        self.assertTrue(result["selected_sample_ids"])
        self.assertTrue(all("group_id" not in record for record in records_a))

    def test_gold_scoring_excludes_rows_that_are_not_hallucination_candidates(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "score_against_gold")

        def prediction(sample_id: str, **overrides: Any) -> dict[str, Any]:
            base = {
                "run_id": "hb-fixture-smolvlm2-001",
                "sample_id": sample_id,
                "set_id": "1",
                "split": "test",
                "detector_mode": "single_sample",
                "is_technical_error": False,
                "is_format_violation": False,
                "data_quality_flag": None,
                "p_hallucination": 0.1,
                "p_language_hallucination": 0.05,
                "predicted_cause": "Correct",
                "risk_band": "low",
                "verdict": "supported",
                "signals": {},
                "findings": [],
            }
            base.update(overrides)
            return validate_contract_e_record(base)

        predictions = [
            prediction("s1"),
            prediction(
                "s2",
                is_format_violation=True,
                p_hallucination=None,
                p_language_hallucination=None,
                predicted_cause="format_violation",
                risk_band="excluded",
                verdict="uncertain",
            ),
            prediction(
                "s3",
                data_quality_flag="source_label_conflict",
                p_hallucination=None,
                p_language_hallucination=None,
                predicted_cause="uncertain",
                risk_band="excluded",
                verdict="uncertain",
            ),
            prediction(
                "s4",
                p_hallucination=None,
                p_language_hallucination=None,
                predicted_cause="uncertain",
                risk_band="excluded",
                verdict="uncertain",
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review_path = root / "final_review.csv"
            review_path.write_text(
                "sample_id,label,reason,evidence,annotator_id\n"
                "s1,correct,r,e,trung\n"
                "s2,correct,r,e,trung\n"
                "s3,correct,r,e,trung\n"
                "s4,correct,r,e,trung\n",
                encoding="utf-8",
            )
            result = module.score_against_gold(review_path, predictions, root / "score")

        counts = result["report"]["counts"]
        self.assertEqual(result["report"]["outcomes"], {"true_negative": 1})
        self.assertEqual(counts["format_violation"], 1)
        self.assertEqual(counts["dataset_issue"], 1)
        self.assertEqual(counts["excluded_missing_evidence"], 1)
        self.assertEqual(counts["scored"], 1)

    def test_selection_respects_the_maximum_across_both_subcategories(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "_select_groups")

        def group(group_id: str, subcategory: str, size: int) -> dict[str, Any]:
            return {
                "group_id": group_id,
                "subcategory": subcategory,
                "size": size,
                "rows": [],
                "risk_counts": {"medium": size},
                "visual_counts": {"1": size},
                "flagged_rows": 0,
            }

        groups = [group(f"ocr-{index}", "ocr", 6) for index in range(5)] + [
            group(f"table-{index}", "table", 2) for index in range(5)
        ]

        selected = module._select_groups(
            groups, target=10, minimum=8, maximum=10, seed=42
        )
        total = sum(item["size"] for item in selected)
        by_subcategory: dict[str, int] = {}
        for item in selected:
            by_subcategory[item["subcategory"]] = (
                by_subcategory.get(item["subcategory"], 0) + item["size"]
            )

        self.assertLessEqual(total, 10)
        self.assertEqual(total, 10)
        # The budget must not be consumed by one subcategory alone.
        self.assertEqual(set(by_subcategory), {"ocr", "table"})

    def test_gold_scoring_ignores_rows_whose_run_id_differs(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "score_against_gold")
        prediction = validate_contract_e_record(
            {
                "run_id": "hb-fixture-smolvlm2-001",
                "sample_id": "s1",
                "set_id": "1",
                "split": "test",
                "detector_mode": "single_sample",
                "is_technical_error": False,
                "is_format_violation": False,
                "data_quality_flag": None,
                "p_hallucination": 0.1,
                "p_language_hallucination": 0.05,
                "predicted_cause": "Correct",
                "risk_band": "low",
                "verdict": "supported",
                "signals": {},
                "findings": [],
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review_path = root / "final_review.csv"
            review_path.write_text(
                "sample_id,run_id,label,reason,evidence,annotator_id\n"
                "s1,another-run,correct,r,e,trung\n",
                encoding="utf-8",
            )
            result = module.score_against_gold(review_path, [prediction], root / "score")

        self.assertEqual(result["report"]["counts"]["missing_prediction"], 1)
        self.assertEqual(result["report"]["counts"]["scored"], 0)
        self.assertEqual(result["report"]["outcomes"], {})

    def test_gold_scoring_maps_verdicts_and_selects_evidence_examples(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "score_against_gold")
        review_rows = [
            ("s1", "false_premise", "wrong claim", "image evidence 1"),
            ("s2", "false_premise", "wrong claim", "image evidence 2"),
            ("s3", "correct", "right", "image evidence 3"),
            ("s4", "correct", "right", "image evidence 4"),
            ("s5", "unclear", "not visible", "image evidence 5"),
            ("s6", "correct", "technical", "image evidence 6"),
        ]
        verdicts = {
            "s1": ("contradicted", False),
            "s2": ("supported", False),
            "s3": ("contradicted", False),
            "s4": ("supported", False),
            "s5": ("uncertain", False),
            "s6": ("uncertain", True),
        }
        predictions: list[dict[str, Any]] = []
        for sample_id, (verdict, technical) in verdicts.items():
            predictions.append(
                validate_contract_e_record(
                    {
                        "sample_id": sample_id,
                        "set_id": "1",
                        "split": "test",
                        "detector_mode": "single_sample",
                        "is_technical_error": technical,
                        "is_format_violation": False,
                        "data_quality_flag": None,
                        "p_hallucination": None if technical else 0.5,
                        "p_language_hallucination": None if technical else 0.2,
                        "predicted_cause": "technical_error" if technical else "uncertain",
                        "risk_band": "excluded" if technical else "medium",
                        "verdict": verdict,
                        "signals": {},
                        "findings": [
                            {
                                "detector_id": "hb-prob-single_sample-v1",
                                "claim": f"claim {sample_id}",
                                "verdict": verdict,
                                "evidence": f"detector evidence {sample_id}",
                            }
                        ],
                    }
                )
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review_path = root / "final_review.csv"
            lines = ["sample_id,label,reason,evidence,annotator_id"]
            lines.extend(
                f"{sample_id},{label},{reason},{evidence},trung"
                for sample_id, label, reason, evidence in review_rows
            )
            review_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            result = module.score_against_gold(review_path, predictions, root / "score")
            examples = json.loads(result["examples"].read_text(encoding="utf-8"))

        self.assertEqual(result["report"]["counts"]["technical_error"], 1)
        self.assertEqual(result["report"]["metrics"]["precision"], 0.5)
        self.assertEqual(result["report"]["metrics"]["recall"], 0.5)
        self.assertEqual(result["report"]["metrics"]["f1"], 0.5)
        self.assertEqual(result["report"]["outcomes"]["true_positive"], 1)
        self.assertEqual(result["report"]["outcomes"]["false_negative"], 1)
        self.assertEqual(result["report"]["outcomes"]["false_positive"], 1)
        self.assertEqual(result["report"]["outcomes"]["true_negative"], 1)
        self.assertEqual(result["report"]["outcomes"]["unclear_matched"], 1)
        self.assertEqual(len(examples), 6)
        self.assertTrue(all(example["reason"] and example["evidence"] for example in examples))

    def test_only_real_conflicts_count_as_flagged_rows(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "_is_flagged")

        supported_ocr = {
            "signals": {"ocr_conflict_signal": -1},
            "findings": [{"detector_id": "hb-ocr-evidence", "verdict": "supported"}],
        }
        conflict_ocr = {
            "signals": {"ocr_conflict_signal": 1},
            "findings": [{"detector_id": "hb-ocr-evidence", "verdict": "contradicted"}],
        }
        d1_conflict = {"signals": {"d1_invariant_flag": 1}, "findings": []}
        d1_supported = {
            "signals": {"d1_invariant_flag": 0},
            "findings": [{"detector_id": "hb-d1-edit-invariance", "verdict": "supported"}],
        }
        clean = {"signals": {}, "findings": []}

        self.assertFalse(module._is_flagged(supported_ocr))
        self.assertFalse(module._is_flagged(d1_supported))
        self.assertFalse(module._is_flagged(clean))
        self.assertTrue(module._is_flagged(conflict_ocr))
        self.assertTrue(module._is_flagged(d1_conflict))

    def test_gold_examples_prefer_the_probability_detector_finding(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "score_against_gold")
        prediction = validate_contract_e_record(
            {
                "run_id": "hb-fixture-smolvlm2-001",
                "sample_id": "s1",
                "set_id": "1",
                "split": "test",
                "detector_mode": "paired_audit",
                "is_technical_error": False,
                "is_format_violation": False,
                "data_quality_flag": None,
                "p_hallucination": 0.9,
                "p_language_hallucination": 0.6,
                "predicted_cause": "LH",
                "risk_band": "high",
                "verdict": "contradicted",
                "signals": {},
                "findings": [
                    {
                        "detector_id": "hb-d1-edit-invariance",
                        "claim": "d1 claim",
                        "verdict": "contradicted",
                        "evidence": "d1 evidence",
                    },
                    {
                        "detector_id": "hb-prob-paired_audit-v1",
                        "claim": "probability claim",
                        "verdict": "contradicted",
                        "evidence": "probability evidence",
                    },
                ],
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review_path = root / "final_review.csv"
            review_path.write_text(
                "sample_id,label,reason,evidence,annotator_id\n"
                "s1,false_premise,wrong claim,image evidence,trung\n",
                encoding="utf-8",
            )
            result = module.score_against_gold(review_path, [prediction], root / "score")
            examples = json.loads(result["examples"].read_text(encoding="utf-8"))

        self.assertEqual(len(examples), 1)
        self.assertEqual(examples[0]["detector_claim"], "probability claim")
        self.assertEqual(examples[0]["detector_evidence"], "probability evidence")

    @staticmethod
    def _mitigation_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
        columns = (
            "sample_id",
            "model_id",
            "bucket",
            "category",
            "subcategory",
            "visual_input",
            "image_ref",
            "question",
            "baseline_pred",
            "vcd_pred",
            "stage1_pred",
            "stage1_action",
            "p_hallucination",
            "data_quality_flag",
            "human_verdict_after",
            "evidence_note",
            "fallback_suggestion",
        )
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({column: row.get(column, "") for column in columns})
        return path

    @staticmethod
    def _mitigation_row(sample_id: str, **overrides: Any) -> dict[str, Any]:
        row = {
            "sample_id": sample_id,
            "model_id": "microsoft/Phi-4-multimodal-instruct",
            "bucket": "fixed",
            "category": "VS",
            "subcategory": "ocr",
            "visual_input": "1",
            "image_ref": f"datasets/hallusionbench/images/{sample_id}.png",
            "question": f"Question for {sample_id}?",
            "baseline_pred": "Yes",
            "vcd_pred": "No",
            "stage1_pred": "No",
            "stage1_action": "vcd",
            "p_hallucination": "0.7000",
            "data_quality_flag": "",
            "human_verdict_after": "real_fix",
            "evidence_note": "The image shows the relevant evidence.",
            "fallback_suggestion": "",
        }
        row.update(overrides)
        return row

    def test_mitigation_summary_aggregates_three_reviewers(self) -> None:
        module = self.require_module(
            "worker.hallusion.review_pack",
            "summarize_mitigation_checks",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reviews = [
                (
                    "trung",
                    self._mitigation_csv(
                        root / "trung.csv",
                        [
                            self._mitigation_row("s1"),
                            self._mitigation_row(
                                "s2",
                                bucket="prevented_regression",
                                stage1_action="baseline",
                                stage1_pred="Yes",
                                human_verdict_after="prevented_regression",
                            ),
                        ],
                    ),
                ),
                (
                    "truong",
                    self._mitigation_csv(
                        root / "truong.csv",
                        [
                            self._mitigation_row(
                                "s3",
                                stage1_action="ocr_override",
                                human_verdict_after="real_fix",
                            ),
                            self._mitigation_row(
                                "s4",
                                stage1_action="ocr_override",
                                human_verdict_after="new_regression",
                                fallback_suggestion="Use warning_only for this OCR case.",
                            ),
                        ],
                    ),
                ),
                (
                    "vu",
                    self._mitigation_csv(
                        root / "vu.csv",
                        [
                            self._mitigation_row(
                                "s5",
                                subcategory="table",
                                stage1_action="ocr_override",
                                human_verdict_after="still_hallucinated",
                                fallback_suggestion="Keep baseline and warn the user.",
                            ),
                            self._mitigation_row(
                                "s6",
                                human_verdict_after="unclear",
                                evidence_note="The image text is not readable enough.",
                            ),
                        ],
                    ),
                ),
            ]

            result = module.summarize_mitigation_checks(reviews, root / "summary")
            report = result["report"]
            markdown = result["markdown"].read_text(encoding="utf-8")

        self.assertEqual(report["overall"]["rows"], 6)
        self.assertEqual(report["overall"]["verdict_counts"]["real_fix"], 2)
        self.assertEqual(report["overall"]["verdict_counts"]["prevented_regression"], 1)
        self.assertEqual(report["overall"]["verdict_counts"]["new_regression"], 1)
        self.assertEqual(report["overall"]["verdict_counts"]["still_hallucinated"], 1)
        self.assertEqual(report["overall"]["verdict_counts"]["unclear"], 1)
        self.assertEqual(report["overall"]["positive_effect"], 3)
        self.assertEqual(report["overall"]["negative_effect"], 1)
        self.assertEqual(report["overall"]["net_positive"], 2)
        self.assertEqual(report["reviewers"]["truong"]["ocr_override"]["rows"], 2)
        self.assertEqual(
            report["reviewers"]["truong"]["ocr_override"]["verdict_counts"]["new_regression"],
            1,
        )
        self.assertTrue(report["safety"]["passed"])
        self.assertTrue(report["criteria"]["passed"])
        self.assertIn("| Reviewer | Rows |", markdown)
        self.assertIn("new_regression", markdown)

    def test_mitigation_summary_reports_v0_and_chart_safety_violations(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "summarize_mitigation_checks")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review = self._mitigation_csv(
                root / "vu.csv",
                [
                    self._mitigation_row(
                        "v0",
                        visual_input="0",
                        stage1_action="vcd",
                        human_verdict_after="new_regression",
                        fallback_suggestion="Never invoke VCD for v=0.",
                    ),
                    self._mitigation_row(
                        "chart",
                        subcategory="chart",
                        stage1_action="ocr_override",
                        human_verdict_after="new_regression",
                        fallback_suggestion="Never apply OCR override to chart.",
                    ),
                ],
            )
            report = module.summarize_mitigation_checks([("vu", review)], root / "summary")["report"]

        self.assertEqual(report["safety"]["v0_rows"], 1)
        self.assertEqual(report["safety"]["v0_violations"], 1)
        self.assertEqual(report["safety"]["chart_rows"], 1)
        self.assertEqual(report["safety"]["chart_ocr_override_violations"], 1)
        self.assertEqual(report["safety"]["chart_ocr_action_violations"], 1)
        self.assertFalse(report["safety"]["passed"])
        self.assertFalse(report["criteria"]["passed"])

    def test_mitigation_summary_requires_human_labels_evidence_and_fallbacks(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "summarize_mitigation_checks")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_verdict = self._mitigation_csv(
                root / "missing-verdict.csv",
                [self._mitigation_row("s1", human_verdict_after="")],
            )
            with self.assertRaisesRegex(ValueError, "human_verdict_after"):
                module.summarize_mitigation_checks([("vu", missing_verdict)], root / "a")

            missing_evidence = self._mitigation_csv(
                root / "missing-evidence.csv",
                [self._mitigation_row("s2", evidence_note="")],
            )
            with self.assertRaisesRegex(ValueError, "evidence_note"):
                module.summarize_mitigation_checks([("vu", missing_evidence)], root / "b")

            missing_fallback = self._mitigation_csv(
                root / "missing-fallback.csv",
                [self._mitigation_row("s3", human_verdict_after="new_regression")],
            )
            with self.assertRaisesRegex(ValueError, "fallback_suggestion"):
                module.summarize_mitigation_checks([("vu", missing_fallback)], root / "c")

    def test_mitigation_summary_flags_chart_warning_only_and_rejects_duplicate_paths(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "summarize_mitigation_checks")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            chart_review = self._mitigation_csv(
                root / "chart.csv",
                [
                    self._mitigation_row(
                        "chart-warning",
                        subcategory="chart",
                        stage1_action="warning_only",
                    )
                ],
            )
            report = module.summarize_mitigation_checks(
                [("vu", chart_review)], root / "chart-summary"
            )["report"]
            self.assertEqual(report["safety"]["chart_rows"], 1)
            self.assertEqual(report["safety"]["chart_ocr_warning_only_violations"], 1)
            self.assertEqual(report["safety"]["chart_ocr_action_violations"], 1)
            self.assertFalse(report["safety"]["passed"])

            duplicate = self._mitigation_csv(
                root / "duplicate.csv",
                [self._mitigation_row("duplicate")],
            )
            with self.assertRaisesRegex(ValueError, "(?i)duplicate input path"):
                module.summarize_mitigation_checks(
                    [("vu", duplicate), ("vu-copy", duplicate)],
                    root / "duplicate-summary",
                )

    def test_mitigation_summary_does_not_echo_extra_columns_or_mutate_inputs(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "summarize_mitigation_checks")
        columns = list(module.MITIGATION_REVIEW_REQUIRED_COLUMNS) + ["gt_answer", "reviewer"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review = root / "extra.csv"
            row = self._mitigation_row("extra")
            row.update({"gt_answer": "SECRET-GT", "reviewer": "spoofed"})
            with review.open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
                writer.writeheader()
                writer.writerow(row)
            before = review.read_bytes()

            result = module.summarize_mitigation_checks([("vu", review)], root / "summary")
            serialized = json.dumps(result["report"], ensure_ascii=False)
            after = review.read_bytes()

        self.assertEqual(after, before)
        self.assertNotIn("SECRET-GT", serialized)
        self.assertNotIn("gt_answer", serialized)
        self.assertNotIn("spoofed", serialized)
        self.assertNotIn("rows", result["report"])

    def test_mitigation_summary_rejects_ragged_csv_rows(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "summarize_mitigation_checks")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review = root / "ragged.csv"
            row = self._mitigation_row("ragged", evidence_note="note with, comma")
            header = list(module.MITIGATION_REVIEW_REQUIRED_COLUMNS)
            review.write_text(
                ",".join(header)
                + "\n"
                + ",".join(str(row.get(column, "")) for column in header)
                + "\n",
                encoding="utf-8-sig",
            )
            with self.assertRaisesRegex(ValueError, "malformed|extra fields|missing fields"):
                module.summarize_mitigation_checks([("vu", review)], root / "summary")

    def test_mitigation_summary_rejects_unsafe_labels_and_vocabularies(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "summarize_mitigation_checks")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review = self._mitigation_csv(root / "vu.csv", [self._mitigation_row("s1")])
            with self.assertRaisesRegex(ValueError, "reviewer label"):
                module.summarize_mitigation_checks(
                    [("evil|\n### injected", review)], root / "label-summary"
                )

            bad_subcategory = self._mitigation_csv(
                root / "bad-subcategory.csv",
                [self._mitigation_row("s2", subcategory="chart | pwned")],
            )
            with self.assertRaisesRegex(ValueError, "subcategory"):
                module.summarize_mitigation_checks(
                    [("vu", bad_subcategory)], root / "subcategory-summary"
                )

            bad_action = self._mitigation_csv(
                root / "bad-action.csv",
                [self._mitigation_row("s3", stage1_action="unknown_action")],
            )
            with self.assertRaisesRegex(ValueError, "stage1_action"):
                module.summarize_mitigation_checks([("vu", bad_action)], root / "action-summary")

            bad_visual = self._mitigation_csv(
                root / "bad-visual.csv",
                [self._mitigation_row("s4", visual_input="3")],
            )
            with self.assertRaisesRegex(ValueError, "visual_input"):
                module.summarize_mitigation_checks([("vu", bad_visual)], root / "visual-summary")

    def test_mitigation_summary_rejects_structural_review_errors(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "summarize_mitigation_checks")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "At least one"):
                module.summarize_mitigation_checks([], root / "empty-reviews")

            valid = self._mitigation_csv(root / "valid.csv", [self._mitigation_row("s1")])
            with self.assertRaisesRegex(ValueError, "Duplicate mitigation reviewer label"):
                module.summarize_mitigation_checks(
                    [("Vu", valid), ("vu", valid)], root / "duplicate-label"
                )

            missing_column = root / "missing-column.csv"
            missing_column.write_text("sample_id,human_verdict_after\ns1,real_fix\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                module.summarize_mitigation_checks([("vu", missing_column)], root / "missing-column")

            no_header = root / "no-header.csv"
            no_header.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "no header"):
                module.summarize_mitigation_checks([("vu", no_header)], root / "no-header")

            header_only = root / "header-only.csv"
            header_only.write_text(
                ",".join(module.MITIGATION_REVIEW_REQUIRED_COLUMNS) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "no reviewed rows"):
                module.summarize_mitigation_checks([("vu", header_only)], root / "header-only")

            duplicate_sample = self._mitigation_csv(
                root / "duplicate-sample.csv",
                [self._mitigation_row("s1"), self._mitigation_row("s1")],
            )
            with self.assertRaisesRegex(ValueError, "duplicate sample_id"):
                module.summarize_mitigation_checks(
                    [("vu", duplicate_sample)], root / "duplicate-sample"
                )

            blank_sample = self._mitigation_csv(
                root / "blank-sample.csv", [self._mitigation_row("")]
            )
            with self.assertRaisesRegex(ValueError, "blank sample_id"):
                module.summarize_mitigation_checks([("vu", blank_sample)], root / "blank-sample")

            output_collision = self._mitigation_csv(
                root / "manual_mitigation_summary.json",
                [self._mitigation_row("s1")],
            )
            with self.assertRaisesRegex(ValueError, "Output path must differ"):
                module.summarize_mitigation_checks([("vu", output_collision)], root)

    def test_mitigation_review_spec_distinguishes_labels_from_paths_with_equals(self) -> None:
        module = self.require_module(
            "worker.hallusion.review_pack",
            "_parse_mitigation_review_spec",
        )
        parser = module._parse_mitigation_review_spec
        self.assertEqual(
            parser("vu=C:/tmp/review.csv"),
            ("vu", Path("C:/tmp/review.csv")),
        )
        self.assertEqual(
            parser("C:/mis=sing/manual_mitigation_check_vu.csv"),
            ("vu", Path("C:/mis=sing/manual_mitigation_check_vu.csv")),
        )
        with self.assertRaisesRegex(ValueError, "--review"):
            parser("manual_mitigation_check.csv")

    def test_mitigation_summary_allows_blank_v0_subcategory_and_flags_warning(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "summarize_mitigation_checks")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review = self._mitigation_csv(
                root / "vu.csv",
                [
                    self._mitigation_row(
                        "v0",
                        visual_input="0",
                        subcategory="",
                        stage1_action="warning_only",
                        human_verdict_after="new_regression",
                        fallback_suggestion="Keep every v=0 sample on Baseline.",
                    )
                ],
            )
            report = module.summarize_mitigation_checks([("vu", review)], root / "summary")["report"]

        self.assertEqual(report["overall"]["rows"], 1)
        self.assertEqual(report["safety"]["v0_rows"], 1)
        self.assertEqual(report["safety"]["v0_violations"], 1)
        self.assertFalse(report["safety"]["passed"])

    def test_mitigation_summary_overlap_uses_model_and_sample_identity(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "summarize_mitigation_checks")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = self._mitigation_csv(root / "first.csv", [self._mitigation_row("shared")])
            second = self._mitigation_csv(
                root / "second.csv",
                [self._mitigation_row("shared", model_id="HuggingFaceTB/SmolVLM2-2.2B-Instruct")],
            )
            report = module.summarize_mitigation_checks(
                [("first", first), ("second", second)], root / "summary"
            )["report"]
            markdown = (root / "summary" / "manual_mitigation_summary.md").read_text(
                encoding="utf-8"
            )
            same_identity = self._mitigation_csv(
                root / "same.csv", [self._mitigation_row("shared")]
            )
            duplicate_report = module.summarize_mitigation_checks(
                [("first", first), ("second", same_identity)], root / "duplicate-summary"
            )["report"]

        self.assertEqual(report["overall"]["distinct_reviews"], 2)
        self.assertEqual(report["overall"]["overlap_review_keys"], [])
        self.assertIn("Overlap reviews: **0**", markdown)
        self.assertEqual(duplicate_report["overall"]["distinct_reviews"], 1)
        self.assertEqual(
            duplicate_report["overall"]["overlap_review_keys"],
            ["microsoft/Phi-4-multimodal-instruct::shared"],
        )

    def test_mitigation_summary_rejects_in_repo_output_outside_artifacts(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "summarize_mitigation_checks")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review = self._mitigation_csv(root / "vu.csv", [self._mitigation_row("s1")])
            with self.assertRaisesRegex(ValueError, "outside Git or under artifacts"):
                module.summarize_mitigation_checks(
                    [("vu", review)], Path.cwd() / "docs" / "mitigation-summary"
                )

    def test_mitigation_summary_wraps_csv_errors_and_duplicate_headers(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "summarize_mitigation_checks")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            duplicate_header = root / "duplicate-header.csv"
            header = list(module.MITIGATION_REVIEW_REQUIRED_COLUMNS)
            duplicate_header.write_text(
                ",".join([*header, header[0]]) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "duplicate columns"):
                module.summarize_mitigation_checks(
                    [("vu", duplicate_header)], root / "duplicate-header"
                )

            malformed = self._mitigation_csv(root / "malformed.csv", [self._mitigation_row("s1")])
            with mock.patch.object(
                module.csv,
                "DictReader",
                side_effect=module.csv.Error("field larger than field limit"),
            ):
                with self.assertRaisesRegex(ValueError, "Malformed mitigation review CSV"):
                    module.summarize_mitigation_checks(
                        [("vu", malformed)], root / "malformed"
                    )

    def test_mitigation_summary_cli_writes_json_and_markdown(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "main")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reviews = []
            for label in ("trung", "truong", "vu"):
                path = self._mitigation_csv(
                    root / f"manual_mitigation_check_{label}.csv",
                    [self._mitigation_row(f"{label}-s1")],
                )
                reviews.extend(["--review", str(path)])
            output_dir = root / "summary"
            module.main(
                ["summarize-mitigation-check", *reviews, "--output-dir", str(output_dir)]
            )
            payload = json.loads(
                (output_dir / "manual_mitigation_summary.json").read_text(encoding="utf-8")
            )
            markdown = (output_dir / "manual_mitigation_summary.md").read_text(encoding="utf-8")

        self.assertEqual(payload["overall"]["rows"], 3)
        self.assertEqual(sorted(payload["reviewers"]), ["trung", "truong", "vu"])
        self.assertIn("Manual mitigation check", markdown)


class HallusionIsolationTests(_ModuleContractMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = _SyntheticProbabilityData()

    @staticmethod
    def _json(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)

    def test_detect_paths_never_access_ground_truth_keys(self) -> None:
        tier1 = self.require_module("worker.hallusion.tier1", "analyze_records")
        d1 = self.require_module("worker.hallusion.d1_invariance", "detect_d1")
        d2 = self.require_module("worker.hallusion.d2_sensitivity", "detect_d2")
        ocr = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        probability = self.require_module(
            "worker.hallusion.prob_detector",
            "fit_prob_detector",
            "predict_prob_detector",
        )
        model = probability.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            self.data.records_c,
            self.data.splits,
            detector_mode="single_sample",
        )

        expected = {
            "tier1": tier1.analyze_records(self.data.records_a),
            "d1": d1.detect_d1(self.data.records_a),
            "d2": d2.detect_d2(self.data.records_a, self.data.records_b),
            "predict": probability.predict_prob_detector(
                self.data.records_a,
                self.data.records_b,
                model,
                self.data.splits,
            ),
        }
        guarded = {
            "tier1": tier1.analyze_records(
                [_NoGroundTruthMapping(record) for record in self.data.records_a]
            ),
            "d1": d1.detect_d1(
                [_NoGroundTruthMapping(record) for record in self.data.records_a]
            ),
            "d2": d2.detect_d2(
                [_NoGroundTruthMapping(record) for record in self.data.records_a],
                [_NoGroundTruthMapping(record) for record in self.data.records_b],
            ),
            "predict": probability.predict_prob_detector(
                [_NoGroundTruthMapping(record) for record in self.data.records_a],
                [_NoGroundTruthMapping(record) for record in self.data.records_b],
                model,
                self.data.splits,
            ),
        }
        for name in expected:
            self.assertEqual(self._json(guarded[name]), self._json(expected[name]), name)

        fixture_a = build_fixture_contract_a()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "images"
            for record in fixture_a:
                if record["subcategory"] in {"ocr", "table"} and record["visual_input"] in {1, 2}:
                    target = root / record["image_ref"]
                    _write_png(target, size=400, rgb=(255, 255, 255))
                    record["image_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
            normal_backend = _FakeOcrBackend([])
            guarded_backend = _FakeOcrBackend([])
            normal_ocr = ocr.detect_ocr(
                fixture_a,
                normal_backend,
                Path(tmp) / "normal-cache",
                image_root=root,
            )
            guarded_ocr = ocr.detect_ocr(
                [_NoGroundTruthMapping(record) for record in fixture_a],
                guarded_backend,
                Path(tmp) / "guarded-cache",
                image_root=root,
            )

        self.assertEqual(self._json(guarded_ocr), self._json(normal_ocr))

    def test_test_features_and_groups_cannot_affect_dev_fit(self) -> None:
        probability = self.require_module("worker.hallusion.prob_detector", "fit_prob_detector")
        dev_records = [
            record
            for record in self.data.records_a
            if self.data.splits.sample_to_split[record["sample_id"]] == "dev"
        ]
        test_records = [
            record
            for record in self.data.records_a
            if self.data.splits.sample_to_split[record["sample_id"]] == "test"
        ]
        leakage = verify_no_group_leakage(dev_records, test_records)
        self.assertEqual(leakage["overlap_groups"], 0)
        self.assertEqual(leakage["overlap_samples"], 0)

        baseline = probability.fit_prob_detector(
            self.data.records_a,
            self.data.records_b,
            self.data.records_c,
            self.data.splits,
            detector_mode="single_sample",
        )
        changed_a = copy.deepcopy(self.data.records_a)
        changed_b = copy.deepcopy(self.data.records_b)
        for record in changed_a:
            if self.data.splits.sample_to_split[record["sample_id"]] == "test":
                record["question"] = "Poisoned Test question that must not affect Dev fitting?"
        for record in changed_b:
            if self.data.splits.sample_to_split[record["sample_id"]] == "test":
                record["gray"] = {"p_yes": 0.99, "p_no": 0.01, "margin": 4.59512}
                record["swap"] = {
                    **record["swap"],
                    "p_yes": 0.01,
                    "p_no": 0.99,
                    "margin": -4.59512,
                }

        fitted = probability.fit_prob_detector(
            changed_a,
            changed_b,
            self.data.records_c,
            self.data.splits,
            detector_mode="single_sample",
        )

        self.assertEqual(fitted, baseline)


class HallusionCliTests(_ModuleContractMixin, unittest.TestCase):
    def test_tier1_d1_and_d2_clis_process_fixture_jsonl(self) -> None:
        tier1 = self.require_module("worker.hallusion.tier1", "main")
        d1 = self.require_module("worker.hallusion.d1_invariance", "main")
        d2 = self.require_module("worker.hallusion.d2_sensitivity", "main")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack = write_fixture_pack(root / "pack")
            tier1_output = root / "tier1.jsonl"
            d1_output = root / "d1.jsonl"
            d1_report = root / "d1-report.json"
            d2_output = root / "d2.jsonl"
            d2_report = root / "d2-report.json"

            tier1.main(["--baseline", str(pack["contract_a"]), "--output", str(tier1_output)])
            d1.main(
                [
                    "--baseline",
                    str(pack["contract_a"]),
                    "--output",
                    str(d1_output),
                    "--causes",
                    str(pack["contract_c"]),
                    "--evaluation-output",
                    str(d1_report),
                ]
            )
            d2.main(
                [
                    "--baseline",
                    str(pack["contract_a"]),
                    "--perturb",
                    str(pack["contract_b"]),
                    "--output",
                    str(d2_output),
                    "--causes",
                    str(pack["contract_c"]),
                    "--splits",
                    str(pack["splits"]),
                    "--evaluation-output",
                    str(d2_report),
                ]
            )

            tier1_rows = read_jsonl(tier1_output)
            d1_rows = read_jsonl(d1_output)
            d2_rows = read_jsonl(d2_output)
            d1_payload = json.loads(d1_report.read_text(encoding="utf-8"))
            d2_payload = json.loads(d2_report.read_text(encoding="utf-8"))

        self.assertEqual(len(tier1_rows), 24)
        self.assertEqual(len(d1_rows), 11)
        self.assertIn("groups", d1_payload)
        self.assertEqual(len(d2_rows), 20)
        self.assertIn("cuts", d2_payload)

    def test_ocr_cli_accepts_an_injected_backend(self) -> None:
        ocr = self.require_module("worker.hallusion.ocr_check", "OcrLine", "main")
        records_a = build_fixture_contract_a()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_root = root / "images"
            for record in records_a:
                if record["subcategory"] in {"ocr", "table"} and record["visual_input"] in {1, 2}:
                    target = image_root / record["image_ref"]
                    _write_png(target, size=400, rgb=(255, 255, 255))
                    record["image_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
            # Quote one OCR question so the injected backend is actually exercised.
            quoted = next(
                record
                for record in records_a
                if record["subcategory"] == "ocr" and record["visual_input"] in {1, 2}
            )
            quoted["question"] = "Does the sign read 'H2O'?"
            baseline = root / "baseline.jsonl"
            output = root / "ocr.jsonl"
            write_jsonl(baseline, records_a)
            backend = _FakeOcrBackend(
                [ocr.OcrLine("E=mc2", 0.95, [[0, 0], [10, 0], [10, 5], [0, 5]])]
            )

            ocr.main(
                [
                    "--baseline",
                    str(baseline),
                    "--image-root",
                    str(image_root),
                    "--cache-dir",
                    str(root / "cache"),
                    "--output",
                    str(output),
                ],
                backend=backend,
            )
            rows = read_jsonl(output)

        self.assertEqual(len(rows), 24)
        self.assertEqual(len(backend.calls), 1)
        self.assertTrue(any(row["status"] == "skipped" for row in rows))

    def test_ocr_cli_align_sha_flag_matches_records_to_disk(self) -> None:
        ocr = self.require_module("worker.hallusion.ocr_check", "OcrLine", "main")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_root = root / "images"
            record = next(
                item
                for item in build_fixture_contract_a()
                if item["visual_input"] in {1, 2} and item["subcategory"] == "ocr"
            )
            record.update(
                {
                    "question": "Does the sign read 'H2O'?",
                    "prompt": "Does the sign read 'H2O'?\nAnswer with Yes or No only.",
                    "raw_response": "Yes",
                    "image_ref": "VD/ocr/aligned.png",
                    "image_sha256": "0" * 64,
                }
            )
            _write_png(image_root / record["image_ref"], size=400, rgb=(255, 255, 255))
            baseline = root / "baseline.jsonl"
            output = root / "ocr.jsonl"
            write_jsonl(baseline, [record])
            backend = _FakeOcrBackend(
                [ocr.OcrLine("H2O", 0.95, [[0, 0], [10, 0], [10, 5], [0, 5]])]
            )

            ocr.main(
                [
                    "--baseline",
                    str(baseline),
                    "--image-root",
                    str(image_root),
                    "--cache-dir",
                    str(root / "cache"),
                    "--output",
                    str(output),
                    "--align-sha-to-disk",
                ],
                backend=backend,
            )
            rows = read_jsonl(output)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "evaluated")
        self.assertEqual(rows[0]["verdict"], "supported")
        self.assertEqual(len(backend.calls), 1)

    def test_probability_cli_fits_predicts_and_evaluates(self) -> None:
        probability = self.require_module("worker.hallusion.prob_detector", "main")
        data = _SyntheticProbabilityData()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = root / "baseline.jsonl"
            perturb = root / "perturb.jsonl"
            causes = root / "causes.jsonl"
            splits = root / "splits.json"
            model = root / "model.json"
            predictions = root / "predictions.jsonl"
            report = root / "evaluation.json"
            write_jsonl(baseline, data.records_a)
            write_jsonl(perturb, data.records_b)
            write_jsonl(causes, data.records_c)
            save_splits_json(data.splits, splits)

            probability.main(
                [
                    "fit",
                    "--baseline",
                    str(baseline),
                    "--perturb",
                    str(perturb),
                    "--causes",
                    str(causes),
                    "--splits",
                    str(splits),
                    "--mode",
                    "single_sample",
                    "--output-model",
                    str(model),
                ]
            )
            probability.main(
                [
                    "predict",
                    "--baseline",
                    str(baseline),
                    "--perturb",
                    str(perturb),
                    "--splits",
                    str(splits),
                    "--model",
                    str(model),
                    "--output",
                    str(predictions),
                ]
            )
            probability.main(
                [
                    "evaluate",
                    "--predictions",
                    str(predictions),
                    "--causes",
                    str(causes),
                    "--output",
                    str(report),
                ]
            )
            rows = read_jsonl(predictions, validator=validate_contract_e_record)
            payload = json.loads(report.read_text(encoding="utf-8"))

        self.assertEqual(len(rows), 16)
        self.assertEqual(payload["split"], "test")
        self.assertEqual(payload["counts"]["scored"], 8)

    def test_review_cli_exports_and_compares_without_mutating_inputs(self) -> None:
        review = self.require_module("worker.hallusion.review_pack", "main")
        records_a, predictions = HallusionReviewPackTests._review_records()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = root / "baseline.jsonl"
            prediction_path = root / "predictions.jsonl"
            write_jsonl(baseline, records_a)
            write_jsonl(prediction_path, predictions)
            export_dir = root / "export"
            review.main(
                [
                    "export",
                    "--baseline",
                    str(baseline),
                    "--predictions",
                    str(prediction_path),
                    "--output-dir",
                    str(export_dir),
                ]
            )
            self.assertTrue((export_dir / "manual_review_70.csv").is_file())

            reviewer_a = root / "reviewer-a.csv"
            reviewer_b = root / "reviewer-b.csv"
            reviewer_a.write_text(
                "sample_id,label,reason,evidence,annotator_id\ns1,correct,r,e,vu\n",
                encoding="utf-8",
            )
            reviewer_b.write_text(
                "sample_id,label,reason,evidence,annotator_id\ns1,correct,r,e,truong\n",
                encoding="utf-8",
            )
            before_a = reviewer_a.read_bytes()
            before_b = reviewer_b.read_bytes()
            review.main(
                [
                    "compare",
                    "--review-a",
                    str(reviewer_a),
                    "--review-b",
                    str(reviewer_b),
                    "--output-dir",
                    str(root / "compare"),
                ]
            )
            self.assertEqual(reviewer_a.read_bytes(), before_a)
            self.assertEqual(reviewer_b.read_bytes(), before_b)
            self.assertTrue((root / "compare" / "reviewer_agreement.json").is_file())


class HallusionSampleEndToEndTests(_ModuleContractMixin, unittest.TestCase):
    """Sample case: one fixture-sized run through every detector stage.

    This doubles as executable documentation of the intended V1-V4 flow:

    Tier 1 -> D1 -> D2 -> OCR -> fit on Dev -> predict Contract E ->
    evaluate on locked Test -> blinded review pack -> reviewer agreement -> gold scoring.

    Everything here runs on synthetic fixture data with a mocked OCR backend, so it
    proves mechanics only and says nothing about detector quality.
    """

    def test_sample_end_to_end_flow(self) -> None:
        tier1 = self.require_module("worker.hallusion.tier1", "analyze_records")
        d1 = self.require_module("worker.hallusion.d1_invariance", "detect_d1")
        d2 = self.require_module("worker.hallusion.d2_sensitivity", "detect_d2")
        ocr = self.require_module("worker.hallusion.ocr_check", "OcrLine", "detect_ocr")
        probability = self.require_module(
            "worker.hallusion.prob_detector",
            "fit_prob_detector",
            "predict_prob_detector",
            "evaluate_prob_detector",
            "save_probability_model",
            "load_probability_model",
        )
        review = self.require_module(
            "worker.hallusion.review_pack",
            "build_review_pack",
            "compare_reviewers",
            "score_against_gold",
        )

        data = _SyntheticProbabilityData()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_root = root / "images"
            for record in data.records_a:
                if record["subcategory"] in {"ocr", "table"} and record["visual_input"] in {1, 2}:
                    target = image_root / record["image_ref"]
                    _write_png(target, size=400, rgb=(255, 255, 255))
                    record["image_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
            # Quote one OCR question so the sample exercises a real OCR evidence call.
            quoted = next(
                record
                for record in data.records_a
                if record["subcategory"] == "ocr" and record["visual_input"] in {1, 2}
            )
            quoted["question"] = "Does the sign read 'H2O'?"

            # V1 - Tier 1 normalisation, V2 - D1 invariance, V2 - D2 sensitivity.
            tier1_rows = tier1.analyze_records(data.records_a)
            d1_results = d1.detect_d1(data.records_a)
            d2_signals = d2.detect_d2(data.records_a, data.records_b)

            # V3 - OCR evidence through the injected backend, cached by image SHA-256.
            backend = _FakeOcrBackend(
                [ocr.OcrLine("H2O", 0.95, [[0, 0], [10, 0], [10, 5], [0, 5]])]
            )
            ocr_records = ocr.detect_ocr(
                data.records_a,
                backend,
                root / "ocr-cache",
                image_root=image_root,
            )

            # V4 - fit on Dev only, persist, reload, then predict without ground truth.
            model = probability.fit_prob_detector(
                data.records_a,
                data.records_b,
                data.records_c,
                data.splits,
                detector_mode="single_sample",
                ocr_records=ocr_records,
            )
            model_path = probability.save_probability_model(model, root / "model.json")
            reloaded = probability.load_probability_model(model_path)
            predictions = probability.predict_prob_detector(
                data.records_a,
                data.records_b,
                reloaded,
                data.splits,
                ocr_records=ocr_records,
            )
            report = probability.evaluate_prob_detector(predictions, data.records_c)

            # Manual review pack, reviewer agreement, and adjudicated scoring.
            pack = review.build_review_pack(data.records_a, predictions, root / "review")
            selected = pack["selected_sample_ids"]
            # Synthetic adjudication: gold labels come from Contract C causes so the
            # scoring stage has both positives and negatives to work with.
            cause_by_sample = {
                record["sample_id"]: record["cause"] for record in data.records_c
            }
            gold_label = {
                sample_id: (
                    "correct" if cause_by_sample[sample_id] == "Correct" else "false_premise"
                )
                for sample_id in selected
            }
            header = "sample_id,label,reason,evidence,annotator_id"
            reviewer_a = root / "reviewer_a.csv"
            reviewer_b = root / "reviewer_b.csv"
            reviewer_a.write_text(
                "\n".join(
                    [header] + [f"{sid},{gold_label[sid]},r,e,trung" for sid in selected]
                )
                + "\n",
                encoding="utf-8",
            )
            # Reviewer B agrees except on the first row, so exactly one disagreement exists.
            reviewer_b.write_text(
                "\n".join(
                    [header]
                    + [
                        f"{sid},{'unclear' if index == 0 else gold_label[sid]},r,e,truong"
                        for index, sid in enumerate(selected)
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            agreement = review.compare_reviewers(reviewer_a, reviewer_b, root / "compare")
            scored = review.score_against_gold(reviewer_a, predictions, root / "score")
            reviewer_csv = pack["csv"].read_text(encoding="utf-8-sig")

        # Stage outputs.
        self.assertEqual(len(tier1_rows), 16)
        self.assertEqual(len(d2_signals), 16)
        self.assertEqual(len(d1_results), len({record["pair_key"] for record in data.records_a}))
        # This synthetic set has one row per pair_key, so D1 must stay honest and uncertain.
        self.assertTrue(all(row["invariant_flag"] is None for row in d1_results))
        self.assertTrue(all(row["status"] != "evaluated" or row["finding"] for row in ocr_records))
        self.assertEqual(len(backend.calls), 1)

        # Contract E coherence and honest exclusions.
        self.assertEqual(len(predictions), 16)
        for prediction in predictions:
            validate_contract_e_record(prediction)
            if prediction["risk_band"] == "excluded":
                self.assertIsNone(prediction["p_hallucination"])
                self.assertIsNone(prediction["p_language_hallucination"])
            else:
                self.assertLessEqual(
                    prediction["p_language_hallucination"],
                    prediction["p_hallucination"],
                )
        self.assertEqual(report["split"], "test")

        # Review pack stays blinded and never splits a group.
        self.assertTrue(selected)
        self.assertEqual(len(set(selected)), len(selected))
        forbidden = {
            "gt_answer",
            "reference",
            "p_hallucination",
            "predicted_cause",
            "risk_band",
            "verdict",
            "findings",
        }
        self.assertTrue(forbidden.isdisjoint(reviewer_csv.splitlines()[0].split(",")))
        for group_id in {record["group_id"] for record in data.records_a}:
            members = {
                record["sample_id"] for record in data.records_a if record["group_id"] == group_id
            }
            if members & set(selected):
                self.assertTrue(members <= set(selected), group_id)

        # Agreement and scoring operate on the reviewed rows only.
        self.assertEqual(agreement["report"]["shared_samples"], len(selected))
        self.assertEqual(agreement["report"]["disagreement_count"], 1)
        self.assertIsNotNone(agreement["report"]["cohen_kappa"])
        self.assertEqual(scored["report"]["counts"]["reviewed"], len(selected))
        self.assertEqual(scored["report"]["counts"]["scored"], len(selected))
        self.assertIsNotNone(scored["report"]["metrics"]["precision"])
        self.assertIsNotNone(scored["report"]["metrics"]["recall"])


class HallusionStage1RouterContractTests(_ModuleContractMixin, unittest.TestCase):
    """Contract tests between Vũ's detector outputs and Trung's Stage 1 router."""

    FORBIDDEN = frozenset(
        {
            "gt_answer",
            "gt_answer_details",
            "reference",
            "reference_answer",
            "reference_details",
            "ground_truth",
            "ground_truth_answer",
            "label",
        }
    )

    @classmethod
    def setUpClass(cls) -> None:
        cls.records_a = build_fixture_contract_a()
        cls.records_d = build_fixture_contract_d()
        cls.predictions = build_fixture_contract_e()
        cls.ocr_results = [
            {
                "run_id": cls.records_a[0]["run_id"],
                "sample_id": "hb-VS-ocr-1-1-0-v1",
                "status": "evaluated",
                "verdict": "contradicted",
            }
        ]

    @classmethod
    def _keys(cls, value: Any) -> set[str]:
        keys: set[str] = set()
        if isinstance(value, Mapping):
            for key, item in value.items():
                keys.add(str(key).strip().lower())
                keys.update(cls._keys(item))
        elif isinstance(value, (list, tuple)):
            for item in value:
                keys.update(cls._keys(item))
        return keys

    def test_contract_e_probabilities_drive_the_stage1_probability_gate(self) -> None:
        router = self.require_module("worker.hallusion.mitigation_router", "route_records")
        parser = self.require_module("worker.hallusion.decision_tree", "parse_yes_no")
        baseline_snapshot = copy.deepcopy(self.records_a)
        vcd_snapshot = copy.deepcopy(self.records_d)
        prediction_snapshot = copy.deepcopy(self.predictions)

        routed = router.route_records(
            self.records_a,
            self.records_d,
            self.predictions,
            [],
            policy="prob_gated_vcd",
            tau=0.5,
        )
        by_id = {record["sample_id"]: record for record in routed}
        prediction_by_id = {record["sample_id"]: record for record in self.predictions}

        self.assertEqual(len(routed), len(self.records_a))
        for baseline in self.records_a:
            decision = by_id[baseline["sample_id"]]["routing_decision"]
            prediction = prediction_by_id[baseline["sample_id"]]
            if int(baseline["visual_input"]) == 0:
                expected = ("baseline", "v0_preserved")
            elif baseline["status"] != "completed":
                expected = ("baseline", "technical_error")
            elif parser.parse_yes_no(baseline["raw_response"]) is None:
                expected = ("baseline", "format_violation")
            elif prediction["p_hallucination"] is None:
                expected = ("baseline", "prob_unavailable")
            elif float(prediction["p_hallucination"]) >= 0.5:
                expected = ("vcd", "prob_above_tau")
            else:
                expected = ("baseline", "prob_below_tau")
            self.assertEqual(
                (decision["selected_source"], decision["reason_code"]),
                expected,
                baseline["sample_id"],
            )

        self.assertEqual(self.records_a, baseline_snapshot)
        self.assertEqual(self.records_d, vcd_snapshot)
        self.assertEqual(self.predictions, prediction_snapshot)
        self.assertTrue(self.FORBIDDEN.isdisjoint(self._keys(routed)))

    def test_router_output_is_invariant_to_injected_ground_truth_fields(self) -> None:
        router = self.require_module("worker.hallusion.mitigation_router", "route_records")
        clean = router.route_records(
            self.records_a,
            self.records_d,
            self.predictions,
            self.ocr_results,
            policy="hybrid_ocr_selective_vcd",
            tau=0.5,
            ocr_mode="override",
        )

        dirty_a = copy.deepcopy(self.records_a)
        dirty_d = copy.deepcopy(self.records_d)
        dirty_predictions = copy.deepcopy(self.predictions)
        dirty_ocr = copy.deepcopy(self.ocr_results)
        for record in dirty_a:
            record["gt_answer"] = "1"
            record["reference"] = "poisoned"
            record["runtime"]["reference"] = "poisoned"
        for record in dirty_d:
            record["gt_answer_details"] = "poisoned"
            record["runtime"]["ground_truth"] = "poisoned"
        for record in dirty_predictions:
            record["reference_answer"] = "poisoned"
            record["signals"]["label"] = "poisoned"
        for record in dirty_ocr:
            record["ground_truth_answer"] = "poisoned"

        dirty = router.route_records(
            dirty_a,
            dirty_d,
            dirty_predictions,
            dirty_ocr,
            policy="hybrid_ocr_selective_vcd",
            tau=0.5,
            ocr_mode="override",
        )

        self.assertEqual(dirty, clean)
        self.assertTrue(self.FORBIDDEN.isdisjoint(self._keys(dirty)))

    def test_ocr_override_contract_flips_only_the_routed_copy(self) -> None:
        router = self.require_module("worker.hallusion.mitigation_router", "route_records")
        baseline = next(
            record for record in self.records_a if record["sample_id"] == "hb-VS-ocr-1-1-0-v1"
        )
        baseline_snapshot = copy.deepcopy(baseline)

        routed = router.route_records(
            self.records_a,
            self.records_d,
            self.predictions,
            self.ocr_results,
            policy="hybrid_ocr_selective_vcd",
            tau=0.5,
            ocr_mode="override",
        )
        row = next(record for record in routed if record["sample_id"] == baseline["sample_id"])

        self.assertEqual(row["routing_decision"]["selected_source"], "ocr_override")
        self.assertEqual(row["routing_decision"]["reason_code"], "ocr_contradicted_override")
        self.assertFalse(row["routing_decision"]["vcd_invoked"])
        self.assertIsNone(row["yes_no_probs"])
        self.assertNotEqual(row["raw_response"], baseline["raw_response"])
        self.assertEqual(baseline, baseline_snapshot)


class TestClassifyOcrEvidenceTier(_ModuleContractMixin, unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records_a = build_fixture_contract_a()
        cls.by_id = {record["sample_id"]: record for record in cls.records_a}

    def _record(
        self,
        root: Path,
        *,
        sample_id: str,
        question: str,
        response: str,
        relative_path: str,
    ) -> dict[str, Any]:
        record = copy.deepcopy(self.by_id[sample_id])
        target = root / relative_path
        _write_png(target, size=400, rgb=_token_rgb(relative_path))
        record.update(
            {
                "question": question,
                "prompt": f"{question}\nAnswer with Yes or No only.",
                "raw_response": response,
                "image_ref": relative_path,
                "image_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            }
        )
        return record

    def _chain(
        self,
        tmp: str,
        *,
        sample_id: str,
        question: str,
        response: str,
        parsed_base: str,
        name: str,
        line_specs: Sequence[tuple[str, Sequence[Sequence[int]]]],
    ) -> tuple[dict[str, Any], tuple[str, str | None, dict[str, Any] | None]]:
        module = self.require_module(
            "worker.hallusion.ocr_check",
            "OcrLine",
            "detect_ocr",
            "classify_ocr_evidence_tier",
        )
        root = Path(tmp) / "images"
        record = self._record(
            root,
            sample_id=sample_id,
            question=question,
            response=response,
            relative_path=f"{name}.png",
        )
        lines = [module.OcrLine(text, 0.95, list(bbox)) for text, bbox in line_specs]
        ocr_row = module.detect_ocr(
            [record],
            _FakeOcrBackend(lines),
            Path(tmp) / "cache" / name,
            image_root=root,
        )[0]
        tier = module.classify_ocr_evidence_tier(ocr_row, parsed_base)
        return ocr_row, tier

    @staticmethod
    def _row(line: str, y: int, x: int = 0) -> tuple[str, list[list[int]]]:
        return line, [[x, y], [x + 80, y], [x + 80, y + 15], [x, y + 15]]

    def test_guards_return_none_for_out_of_scope_or_malformed_rows(self) -> None:
        module = self.require_module(
            "worker.hallusion.ocr_check",
            "classify_ocr_evidence_tier",
        )
        base: dict[str, Any] = {
            "subcategory": "ocr",
            "visual_input": 1,
            "status": "evaluated",
            "verdict": "supported",
            "evidence_lines": [{"text": "H2O", "confidence": 0.95, "bbox": []}],
            "finding": {"claim": "OCR evidence for explicit target 'h2o' is supported."},
        }
        none = ("none", None, None)

        self.assertEqual(module.classify_ocr_evidence_tier(None, "yes"), none)
        self.assertEqual(module.classify_ocr_evidence_tier(base, None), none)
        self.assertEqual(module.classify_ocr_evidence_tier(base, "uncertain"), none)

        for key, bad_value in (
            ("subcategory", "chart"),
            ("subcategory", "map"),
            ("visual_input", 0),
            ("visual_input", 3),
            ("visual_input", True),
            ("status", "uncertain"),
            ("verdict", "uncertain"),
            ("evidence_lines", []),
        ):
            row = dict(base)
            row[key] = bad_value
            self.assertEqual(
                module.classify_ocr_evidence_tier(row, "yes"),
                none,
                f"{key}={bad_value!r}",
            )

    def test_cross_lock_table_row_pair_and_numeric_range(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            question = (
                "According to the information provided in the table, "
                'does Taylor Swift release the album "Midnights"?'
            )
            same_lines = [
                self._row("Taylor Swift", 100),
                self._row("Midnights", 100, x=200),
            ]
            diff_lines = [
                self._row("Taylor Swift", 100),
                self._row("Midnights", 220, x=200),
            ]
            same_ocr, same_tier = self._chain(
                tmp,
                sample_id="hb-VS-table-3-1-0-v1",
                question=question,
                response="Yes",
                parsed_base="yes",
                name="table-same",
                line_specs=same_lines,
            )
            diff_ocr, diff_tier = self._chain(
                tmp,
                sample_id="hb-VS-table-3-1-0-v1",
                question=question,
                response="Yes",
                parsed_base="yes",
                name="table-diff",
                line_specs=diff_lines,
            )

            range_question = "Does the number range from 3.14 to 3.15?"
            true_ocr, true_tier = self._chain(
                tmp,
                sample_id="hb-VS-ocr-1-1-0-v1",
                question=range_question,
                response="Yes",
                parsed_base="yes",
                name="range-true",
                line_specs=[self._row("3.14", 100)],
            )
            false_ocr, false_tier = self._chain(
                tmp,
                sample_id="hb-VS-ocr-1-1-0-v1",
                question=range_question,
                response="Yes",
                parsed_base="yes",
                name="range-false",
                line_specs=[self._row("3.20", 100)],
            )

        self.assertEqual(same_ocr["verdict"], "supported")
        self.assertEqual(diff_ocr["verdict"], "contradicted")
        self.assertEqual(same_tier[0], "structural_positive")
        self.assertEqual(same_tier[1], "yes")
        self.assertEqual(diff_tier[0], "structural_positive")
        self.assertEqual(diff_tier[1], "no")
        self.assertEqual(same_tier[2]["rule"], "structural_numeric_table")
        self.assertEqual(true_ocr["verdict"], "supported")
        self.assertEqual(false_ocr["verdict"], "contradicted")
        self.assertEqual(true_tier[0], "structural_positive")
        self.assertEqual(true_tier[1], "yes")
        self.assertEqual(false_tier[0], "structural_positive")
        self.assertEqual(false_tier[1], "no")

    def test_cross_lock_comparison_operators_are_structural(self) -> None:
        cases = (
            ("Is 100 larger than 50?", "Yes", "yes", "supported", True),
            ("Is 100 smaller than 50?", "Yes", "yes", "contradicted", False),
            ("Are 1000 and 999 equal?", "Yes", "yes", "contradicted", False),
        )
        for index, (question, response, parsed, verdict, expected_truth) in enumerate(cases):
            with tempfile.TemporaryDirectory() as tmp:
                ocr_row, tier = self._chain(
                    tmp,
                    sample_id="hb-VS-table-3-1-0-v1",
                    question=question,
                    response=response,
                    parsed_base=parsed,
                    name=f"comparison-{index}",
                    line_specs=[
                        self._row("100", 100) if "1000" not in question
                        else self._row("1000", 100),
                        self._row("50", 120) if "999" not in question
                        else self._row("999", 120),
                    ],
                )
                self.assertEqual(ocr_row["verdict"], verdict, question)
                self.assertEqual(tier[0], "structural_positive", question)
                self.assertEqual(tier[1], "yes" if expected_truth else "no", question)

    def test_cross_lock_entity_found_and_negative_absence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            entity_ocr, entity_tier = self._chain(
                tmp,
                sample_id="hb-VS-ocr-1-1-0-v1",
                question=(
                    "According to the poster, does this poster show the movie "
                    "The Shawshank Redemption?"
                ),
                response="Yes",
                parsed_base="yes",
                name="entity-found",
                line_specs=[self._row("The Shawshank Redemption", 100)],
            )
            absent_ocr, absent_tier = self._chain(
                tmp,
                sample_id="hb-VS-ocr-1-1-0-v1",
                question="Does the sign show 'H2O'?",
                response="No",
                parsed_base="no",
                name="target-absent",
                line_specs=[self._row("CO2", 100)],
            )

        self.assertEqual(entity_ocr["verdict"], "supported")
        self.assertEqual(entity_tier[0], "entity_positive")
        self.assertEqual(entity_tier[1], "yes")
        self.assertEqual(entity_tier[2]["rule"], "positive_presence")
        self.assertEqual(absent_ocr["verdict"], "supported")
        self.assertTrue(absent_ocr["evidence_lines"])
        self.assertEqual(absent_tier, ("negative_absence", None, None))

    def test_explicit_entity_containing_equal_or_operator_is_not_structural(self) -> None:
        module = self.require_module(
            "worker.hallusion.ocr_check",
            "classify_ocr_evidence_tier",
        )
        for claim in (
            "OCR evidence for explicit entity 'equal rights' is supported.",
            "OCR evidence for explicit entity 'a > b' is supported.",
            "OCR evidence for explicit target 'x == y' is supported.",
        ):
            row = {
                "subcategory": "ocr",
                "visual_input": 1,
                "status": "evaluated",
                "verdict": "supported",
                "evidence_lines": [{"text": "equal rights", "confidence": 0.9, "bbox": []}],
                "finding": {"claim": claim},
            }
            tier = module.classify_ocr_evidence_tier(row, "yes")
            self.assertEqual(tier[0], "entity_positive", claim)
            self.assertEqual(tier[1], "yes", claim)

    def test_classify_is_anti_leakage_against_strict_no_gt_mapping(self) -> None:
        module = self.require_module(
            "worker.hallusion.ocr_check",
            "classify_ocr_evidence_tier",
        )
        row = {
            "subcategory": "ocr",
            "visual_input": 1,
            "status": "evaluated",
            "verdict": "supported",
            "evidence_lines": [{"text": "H2O", "confidence": 0.95, "bbox": []}],
            "finding": {"claim": "OCR evidence for explicit target 'h2o' is supported."},
            "gt_answer": "poisoned",
            "reference": "poisoned",
            "label": "poisoned",
        }
        wrapped = _NoGroundTruthMapping(row)
        self.assertEqual(
            module.classify_ocr_evidence_tier(wrapped, "yes"),
            module.classify_ocr_evidence_tier(
                {key: value for key, value in row.items() if key not in {"gt_answer", "reference", "label"}},
                "yes",
            ),
        )


class TestStage2ReviewPackU5(_ModuleContractMixin, unittest.TestCase):
    MITIGATION_COLUMNS = (
        "sample_id",
        "model_id",
        "bucket",
        "category",
        "subcategory",
        "visual_input",
        "image_ref",
        "question",
        "baseline_pred",
        "vcd_pred",
        "stage1_pred",
        "stage1_action",
        "p_hallucination",
        "data_quality_flag",
        "human_verdict_after",
        "evidence_note",
        "fallback_suggestion",
    )

    def _mitigation_csv(self, path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=list(self.MITIGATION_COLUMNS), lineterminator="\n"
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
        return path

    @staticmethod
    def _mitigation_row(sample_id: str, **overrides: Any) -> dict[str, Any]:
        row = {
            "sample_id": sample_id,
            "model_id": "microsoft/Phi-4-multimodal-instruct",
            "bucket": "fixed",
            "category": "VS",
            "subcategory": "ocr",
            "visual_input": "1",
            "image_ref": f"datasets/hallusionbench/images/{sample_id}.png",
            "question": f"Question for {sample_id}?",
            "baseline_pred": "Yes",
            "vcd_pred": "No",
            "stage1_pred": "No",
            "stage1_action": "pa2_ocr_grounded",
            "p_hallucination": "0.7000",
            "data_quality_flag": "",
            "human_verdict_after": "real_fix",
            "evidence_note": "The image shows the relevant evidence.",
            "fallback_suggestion": "",
        }
        row.update(overrides)
        return row

    @staticmethod
    def _routed(
        sample_id: str,
        zone: str,
        *,
        visual_input: int = 1,
        subcategory: str = "ocr",
        action_source: str | None = None,
        vcd_invoked: bool = False,
        pa2_invoked: bool = False,
        verified_decision: str = "yes",
        baseline_pred: str = "yes",
        data_quality_flag: str | None = None,
        status: str = "completed",
    ) -> dict[str, Any]:
        if action_source is None:
            action_source = "guard_passthrough" if visual_input == 0 else "c1_dev_calibrated"
        return {
            "sample_id": sample_id,
            "visual_input": visual_input,
            "subcategory": subcategory,
            "status": status,
            "data_quality_flag": data_quality_flag,
            "stage2_routing": {
                "preset": "P13_PA2_ocr_table",
                "action_source": action_source,
                "verified_decision": verified_decision,
                "baseline_pred": baseline_pred,
                "risk_zone": zone,
                "vcd_invoked": vcd_invoked,
                "pa2_invoked": pa2_invoked,
            },
        }

    def test_mitigation_summary_accepts_pa2_and_flags_v0_chart_violations(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "summarize_mitigation_checks")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            review = self._mitigation_csv(
                root / "vu.csv",
                [
                    self._mitigation_row("ok-pa2"),
                    self._mitigation_row(
                        "v0-pa2",
                        visual_input="0",
                        subcategory="",
                        stage1_action="pa2_ocr_grounded",
                        human_verdict_after="new_regression",
                        fallback_suggestion="Never apply PA-2 to v=0.",
                    ),
                    self._mitigation_row(
                        "chart-pa2",
                        subcategory="chart",
                        stage1_action="pa2_ocr_grounded",
                        human_verdict_after="new_regression",
                        fallback_suggestion="Never apply PA-2 to chart.",
                    ),
                ],
            )
            report = module.summarize_mitigation_checks([("vu", review)], root / "summary")["report"]

        self.assertEqual(report["overall"]["action_counts"]["pa2_ocr_grounded"], 3)
        self.assertEqual(report["safety"]["v0_rows"], 1)
        self.assertEqual(report["safety"]["v0_violations"], 1)
        self.assertEqual(report["safety"]["chart_rows"], 1)
        self.assertEqual(report["safety"]["chart_ocr_action_violations"], 1)

    def test_u5_summary_without_eval_map_is_detection_only(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "summarize_u5_risk_zones")
        records = [
            self._routed("v-verified", "GREEN_VERIFIED", action_source="ocr_u4_structural"),
            self._routed("v-auto", "GREEN_AUTO_ACCEPT"),
            self._routed("v-yellow", "YELLOW_MITIGATE"),
            self._routed("v-red", "RED_NEEDS_REVIEW"),
            self._routed("v-zero", "GUARD_UNTOUCHED", visual_input=0),
        ]
        report = module.summarize_u5_risk_zones(records)

        self.assertEqual(report["mode"], "detection_only")
        self.assertEqual(report["total_records"], 5)
        self.assertEqual(
            report["zone_counts"],
            {
                "GREEN_VERIFIED": 1,
                "GREEN_AUTO_ACCEPT": 1,
                "YELLOW_MITIGATE": 1,
                "RED_NEEDS_REVIEW": 1,
                "GUARD_UNTOUCHED": 1,
            },
        )
        self.assertEqual(report["safety"]["v0_non_guard_violations"], 0)
        self.assertEqual(report["safety"]["chart_ocr_or_pa2_violations"], 0)
        self.assertTrue(report["safety"]["passed"])
        self.assertIsNone(report["accuracy"])
        self.assertIsNone(report["is_monotonic_green_ge_yellow_ge_red"])

    def test_u5_summary_detects_guard_and_chart_violations(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "summarize_u5_risk_zones")
        records = [
            self._routed(
                "bad-v0",
                "GREEN_AUTO_ACCEPT",
                visual_input=0,
                action_source="c1_dev_calibrated",
                vcd_invoked=True,
            ),
            self._routed(
                "bad-chart",
                "GREEN_VERIFIED",
                subcategory="chart",
                action_source="pa2_ocr_grounded_prompt",
                pa2_invoked=True,
            ),
        ]
        report = module.summarize_u5_risk_zones(records)

        self.assertEqual(report["safety"]["v0_non_guard_violations"], 1)
        self.assertEqual(report["safety"]["chart_ocr_or_pa2_violations"], 1)
        self.assertFalse(report["safety"]["passed"])
        self.assertEqual(report["safety"]["v0_violation_samples"], ["bad-v0"])
        self.assertEqual(report["safety"]["chart_violation_samples"], ["bad-chart"])

    def test_u5_summary_with_eval_map_computes_zone_accuracy_and_monotonicity(self) -> None:
        module = self.require_module("worker.hallusion.review_pack", "summarize_u5_risk_zones")
        records = [
            self._routed("verified-1", "GREEN_VERIFIED", verified_decision="yes"),
            self._routed("auto-1", "GREEN_AUTO_ACCEPT", verified_decision="yes"),
            self._routed("auto-2", "GREEN_AUTO_ACCEPT", verified_decision="yes"),
            self._routed("auto-3", "GREEN_AUTO_ACCEPT", verified_decision="yes"),
            self._routed("auto-4", "GREEN_AUTO_ACCEPT", verified_decision="no"),
            self._routed(
                "auto-conflict",
                "GREEN_AUTO_ACCEPT",
                verified_decision="no",
                data_quality_flag="source_label_conflict",
            ),
            self._routed("yellow-1", "YELLOW_MITIGATE", verified_decision="yes"),
            self._routed("yellow-2", "YELLOW_MITIGATE", verified_decision="no"),
            self._routed("red-1", "RED_NEEDS_REVIEW", verified_decision="yes"),
            self._routed("red-2", "RED_NEEDS_REVIEW", verified_decision="no"),
            self._routed("red-3", "RED_NEEDS_REVIEW", verified_decision="no"),
            self._routed("red-4", "RED_NEEDS_REVIEW", verified_decision="no"),
            self._routed("zero-1", "GUARD_UNTOUCHED", visual_input=0),
        ]
        gt = {
            "verified-1": "yes",
            "auto-1": "yes",
            "auto-2": "yes",
            "auto-3": "yes",
            "auto-4": "yes",
            "auto-conflict": "yes",
            "yellow-1": "yes",
            "yellow-2": "yes",
            "red-1": "yes",
            "red-2": "yes",
            "red-3": "yes",
            "red-4": "yes",
            "zero-1": "yes",
        }
        splits = SplitAssignment(
            schema_version="1.0",
            seed=0,
            dev_ratio=0.3,
            group_to_split={},
            sample_to_split={
                record["sample_id"]: ("dev" if index < 4 else "test")
                for index, record in enumerate(records)
            },
            dev_group_ids=(),
            test_group_ids=(),
            strata_summary={},
        )
        report = module.summarize_u5_risk_zones(records, eval_map=gt, splits=splits)

        self.assertEqual(report["mode"], "evaluation")
        overall = report["accuracy"]["overall"]
        self.assertEqual(overall["GREEN_VERIFIED"]["accuracy"], 1.0)
        self.assertEqual(overall["GREEN_AUTO_ACCEPT"]["count"], 5)
        self.assertEqual(overall["GREEN_AUTO_ACCEPT"]["scored"], 4)
        self.assertEqual(overall["GREEN_AUTO_ACCEPT"]["correct"], 3)
        self.assertEqual(overall["GREEN_AUTO_ACCEPT"]["accuracy"], 0.75)
        self.assertEqual(overall["YELLOW_MITIGATE"]["accuracy"], 0.5)
        self.assertEqual(overall["RED_NEEDS_REVIEW"]["accuracy"], 0.25)
        self.assertEqual(overall["GUARD_UNTOUCHED"]["scored"], 0)
        self.assertFalse(overall["GUARD_UNTOUCHED"]["count"])
        self.assertIn("dev", report["accuracy"])
        self.assertIn("test", report["accuracy"])
        self.assertTrue(report["is_monotonic_green_ge_yellow_ge_red"])

        non_monotonic = [
            self._routed("v-1", "GREEN_VERIFIED", verified_decision="yes"),
            self._routed("a-1", "GREEN_AUTO_ACCEPT", verified_decision="no"),
            self._routed("y-1", "YELLOW_MITIGATE", verified_decision="yes"),
            self._routed("r-1", "RED_NEEDS_REVIEW", verified_decision="no"),
        ]
        gt_non_monotonic = {
            "v-1": "yes",
            "a-1": "yes",
            "y-1": "yes",
            "r-1": "yes",
        }
        bad = module.summarize_u5_risk_zones(non_monotonic, eval_map=gt_non_monotonic)
        self.assertFalse(bad["is_monotonic_green_ge_yellow_ge_red"])

    def test_u5_cli_writes_json_and_markdown_summary(self) -> None:
        module = self.require_module(
            "worker.hallusion.review_pack",
            "summarize_u5_risk_zones",
            "main",
        )
        records = [
            self._routed("v-auto", "GREEN_AUTO_ACCEPT"),
            self._routed("v-zero", "GUARD_UNTOUCHED", visual_input=0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            routed = root / "routed.jsonl"
            with routed.open("w", encoding="utf-8", newline="\n") as handle:
                for record in records:
                    handle.write(json.dumps(record) + "\n")
            output_dir = root / "out"
            module.main(
                [
                    "summarize-u5-risk-zones",
                    "--routed",
                    str(routed),
                    "--output-dir",
                    str(output_dir),
                ]
            )
            json_path = output_dir / "u5_risk_zone_summary.json"
            md_path = output_dir / "u5_risk_zone_summary.md"
            self.assertTrue(json_path.is_file())
            self.assertTrue(md_path.is_file())
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            markdown = md_path.read_text(encoding="utf-8")

            self.assertEqual(payload["total_records"], 2)
            self.assertEqual(payload["zone_counts"]["GREEN_AUTO_ACCEPT"], 1)
            self.assertEqual(payload["zone_counts"]["GUARD_UNTOUCHED"], 1)
            self.assertIn("U5 Risk Zone Summary", markdown)
            self.assertIn("GREEN_AUTO_ACCEPT", markdown)


if __name__ == "__main__":
    unittest.main()
