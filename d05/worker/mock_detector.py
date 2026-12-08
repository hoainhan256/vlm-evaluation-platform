"""Deterministic mock detector prediction generator for D05 testing and pre-D03/D04 demos."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .schema import GroundTruthSample


def _stable_unit_float(key: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}::{key}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big")
    return value / float(2**64)


def _pick_mock_verdict(
    sample: GroundTruthSample,
    *,
    profile: str,
    seed: int,
) -> tuple[str, str, str]:
    """Return (verdict, claim, evidence) deterministically for a mock profile.

    Profiles simulate realistic detector behaviors so D05 reports & experiments
    can be tested end-to-end before D03/D04 delivers real detector outputs:
    - `balanced`: moderate recall (~0.75), low FP (~0.08), some uncertain (~0.10)
    - `strict`: high recall (~0.90), higher FP (~0.20), low uncertain (~0.04)
    - `conservative`: lower recall (~0.55), very low FP (~0.03), higher uncertain (~0.22)
    """
    profiles = {
        "balanced": {
            "fp_tp": 0.75,
            "fp_unc": 0.12,
            "corr_fp": 0.08,
            "corr_unc": 0.08,
            "unc_match": 0.70,
            "unc_fp": 0.15,
        },
        "strict": {
            "fp_tp": 0.90,
            "fp_unc": 0.04,
            "corr_fp": 0.20,
            "corr_unc": 0.05,
            "unc_match": 0.45,
            "unc_fp": 0.40,
        },
        "conservative": {
            "fp_tp": 0.55,
            "fp_unc": 0.25,
            "corr_fp": 0.03,
            "corr_unc": 0.18,
            "unc_match": 0.85,
            "unc_fp": 0.05,
        },
    }
    if profile not in profiles:
        raise ValueError(f"Unknown mock profile {profile!r}. Choose from {sorted(profiles)}.")
    cfg = profiles[profile]
    r = _stable_unit_float(f"{profile}::{sample.record_uid}", seed)

    short_resp = (sample.response or "").replace("\n", " ").strip()[:120]
    claim = f"Khẳng định trích từ câu trả lời: \"{short_resp}\""

    if sample.gt_label == "false_premise":
        if r < cfg["fp_tp"]:
            return (
                "contradicted",
                claim,
                f"[Mock-{profile}] Phát hiện mâu thuẫn với nội dung ảnh {sample.image_ref or sample.sample_id}.",
            )
        if r < cfg["fp_tp"] + cfg["fp_unc"]:
            return (
                "uncertain",
                claim,
                f"[Mock-{profile}] Không đủ bằng chứng rõ ràng từ ảnh để kết luận dứt khoát.",
            )
        return (
            "supported",
            claim,
            f"[Mock-{profile}] Detector không phát hiện mâu thuẫn (bỏ sót mô phỏng).",
        )

    if sample.gt_label == "correct":
        if r < cfg["corr_fp"]:
            return (
                "contradicted",
                claim,
                f"[Mock-{profile}] Detector gắn cờ mâu thuẫn giả trên chi tiết ảnh (báo nhầm mô phỏng).",
            )
        if r < cfg["corr_fp"] + cfg["corr_unc"]:
            return (
                "uncertain",
                claim,
                f"[Mock-{profile}] Chi tiết ảnh chưa đủ rõ để xác nhận hoàn toàn.",
            )
        return (
            "supported",
            claim,
            f"[Mock-{profile}] Nội dung câu trả lời phù hợp với ảnh tham chiếu.",
        )

    # sample.gt_label == "unclear"
    if r < cfg["unc_match"]:
        return (
            "uncertain",
            claim,
            f"[Mock-{profile}] Bằng chứng hình ảnh không đủ để xác nhận hay bác bỏ.",
        )
    if r < cfg["unc_match"] + cfg["unc_fp"]:
        return (
            "contradicted",
            claim,
            f"[Mock-{profile}] Detector đánh dấu mâu thuẫn trên ca GT chưa rõ.",
        )
    return (
        "supported",
        claim,
        f"[Mock-{profile}] Detector đánh dấu khớp trên ca GT chưa rõ.",
    )


def generate_mock_predictions_jsonl(
    samples: list[GroundTruthSample],
    output_path: Path,
    *,
    detector_id: str = "mock-detector-balanced",
    profile: str = "balanced",
    seed: int = 42,
) -> Path:
    """Write deterministic mock detector predictions in JSONL format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            verdict, claim, evidence = _pick_mock_verdict(sample, profile=profile, seed=seed)
            row = {
                "record_uid": sample.record_uid,
                "run_id": sample.run_id,
                "sample_id": sample.sample_id,
                "status": "completed",
                "findings": [
                    {
                        "detector_id": detector_id,
                        "claim": claim,
                        "verdict": verdict,
                        "evidence": evidence,
                    }
                ],
                "metadata": {"mock_profile": profile, "seed": seed},
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return output_path


def generate_mock_run_bundle(
    samples: list[GroundTruthSample],
    output_path: Path,
    *,
    run_id: str | None = None,
    detector_id: str = "mock-detector-balanced",
    profile: str = "balanced",
    seed: int = 42,
) -> Path:
    """Write a contracts/run-bundle.schema.json-compatible JSON bundle with mock findings."""
    if not samples:
        raise ValueError("Cannot generate run_bundle from empty sample list")
    first = samples[0]
    bundle_run_id = run_id or first.run_id or "mock-eval-run"
    bundle_samples: list[dict[str, Any]] = []
    for sample in samples:
        verdict, claim, evidence = _pick_mock_verdict(sample, profile=profile, seed=seed)
        bundle_samples.append(
            {
                "sample_id": sample.sample_id,
                "question": sample.question or "N/A",
                "image_ref": sample.image_ref,
                "reference": sample.reference,
                "metadata": sample.metadata,
                "status": "completed",
                "response": sample.response,
                "evaluation": None,
                "findings": [
                    {
                        "detector_id": detector_id,
                        "claim": claim,
                        "verdict": verdict,
                        "evidence": evidence,
                    }
                ],
            }
        )

    bundle = {
        "schema_version": "1.0",
        "run_id": bundle_run_id,
        "source": "synthetic_demo",
        "model": {"id": first.model_id, "label": first.model_id},
        "dataset": {"id": first.dataset_name, "label": first.dataset_name},
        "status": "completed",
        "progress": {"requested": len(bundle_samples), "outputs": len(bundle_samples)},
        "benchmark": None,
        "samples": bundle_samples,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path
