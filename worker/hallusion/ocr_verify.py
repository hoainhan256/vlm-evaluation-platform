"""Shared Tier 3 OCR verification & audit harness for Group 2 (HallusionBench).

Allows any team member (Trung, Truong, Vu) to verify OCR invariants and metrics with one command:
  1) Zero-dependency self-test (CI / fresh clone):
       python -m worker.hallusion.ocr_verify --self-test
  2) Real-data multi-model verification (determinism, anti-leakage, 0 chart, claim & hallucination accuracy):
       python -m worker.hallusion.ocr_verify \
         --dataset artifacts/datasets/hallusionbench/HallusionBench.json \
         --image-root artifacts/datasets/hallusionbench/images \
         --cache-dir artifacts/hallusion/ocr-cache \
         --baselines artifacts/hallusion/smolvlm2-2.2b-instruct/baseline_records.jsonl \
                     artifacts/hallusion/qwen3-vl-4b-instruct/baseline_records.jsonl \
                     artifacts/hallusion/phi4-multimodal-instruct/baseline_records.jsonl
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import copy
import hashlib
import json
from pathlib import Path
import struct
import tempfile
from typing import Any
import zlib

from worker.datasets.hallusionbench import HallusionBenchDatasetAdapter
from worker.evaluators.hallusionbench import parse_yes_no
from .fixtures import build_fixture_contract_a
from .ocr_check import (
    ALLOWED_SUBCATEGORIES,
    OcrLine,
    RapidOcrBackend,
    _resolve_image,
    _sha256_file,
    detect_ocr,
)
from .schemas import (
    atomic_write_json,
    read_jsonl,
    validate_contract_a_record,
    write_jsonl,
)

_FORBIDDEN_GT_KEYS = frozenset(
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


class _StrictNoGtMapping(Mapping[str, Any]):
    """Read-only mapping that raises AssertionError if detect_ocr reads any GT key."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        self._data = dict(data)

    def __getitem__(self, key: str) -> Any:
        if str(key).strip().lower() in _FORBIDDEN_GT_KEYS:
            raise AssertionError(f"OCR detector accessed forbidden GT key: {key!r}")
        return self._data[key]

    def __iter__(self) -> Any:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


class _CacheOnlyBackend:
    """Backend that strictly requires every image to be served from existing OCR cache."""

    def __init__(self, name: str = "rapidocr-onnxruntime", version: str = "1.2.3") -> None:
        self.name = name
        self.version = version

    def extract(self, image_path: Path) -> list[OcrLine]:
        raise RuntimeError(f"Cache miss in --cache-only mode for {image_path}")


def _normalize_gt_yes_no(value: Any) -> str:
    if hasattr(value, "reference"):
        value = getattr(value, "reference")
    elif isinstance(value, Mapping):
        for key in ("gt_answer", "reference", "ground_truth", "label"):
            if key in value and value[key] is not None:
                value = value[key]
                break
    text = str(value).strip().lower()
    if text in {"1", "yes"}:
        return "yes"
    if text in {"0", "no"}:
        return "no"
    raise ValueError(f"Unsupported GT value: {value!r}")


def _solid_png_bytes(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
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


def _align_records_sha_to_disk(
    records_a: Sequence[Mapping[str, Any]],
    image_root: Path,
) -> list[dict[str, Any]]:
    """In-memory align image_sha256 to canonical disk PNGs when records came from re-encoded PNGs."""
    aligned: list[dict[str, Any]] = []
    sha_memo: dict[str, str] = {}
    for record in records_a:
        copied = dict(record)
        if copied.get("visual_input") in {1, 2} and copied.get("subcategory") in ALLOWED_SUBCATEGORIES:
            ref = copied.get("image_ref")
            if isinstance(ref, str) and ref.strip():
                if ref not in sha_memo:
                    try:
                        path = _resolve_image(ref, image_root)
                        sha_memo[ref] = _sha256_file(path)
                    except ValueError:
                        sha_memo[ref] = str(copied.get("image_sha256") or "")
                if sha_memo[ref]:
                    copied["image_sha256"] = sha_memo[ref]
        aligned.append(copied)
    return aligned


def verify_ocr_run(
    records_a: Sequence[Mapping[str, Any]],
    eval_map: Mapping[str, Any],
    *,
    backend: Any,
    cache_dir: Path,
    image_root: Path,
    align_sha_to_disk: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run detect_ocr twice with anti-leakage guards and audit every scope & accuracy metric."""
    prepared = (
        _align_records_sha_to_disk(records_a, image_root)
        if align_sha_to_disk
        else [dict(r) for r in records_a]
    )
    guarded = [_StrictNoGtMapping(r) for r in prepared]

    # Round 1 & Round 2: prove anti-leakage + 100% determinism
    run_1 = detect_ocr(guarded, backend, cache_dir, image_root=image_root)
    run_2 = detect_ocr(guarded, backend, cache_dir, image_root=image_root)

    # Ignore only cache_status when checking determinism (round 1 may be 'miss', round 2 'hit')
    def _strip_cache_status(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [{k: v for k, v in row.items() if k != "cache_status"} for row in rows]

    deterministic = _strip_cache_status(run_1) == _strip_cache_status(run_2)

    chart_evaluated = sum(
        1 for r in run_1 if r["subcategory"] == "chart" and r["status"] == "evaluated"
    )
    v0_evaluated = sum(
        1 for r in run_1 if r["visual_input"] not in {1, 2} and r["status"] == "evaluated"
    )
    out_of_scope_evaluated = sum(
        1
        for r in run_1
        if r["subcategory"] not in ALLOWED_SUBCATEGORIES and r["status"] == "evaluated"
    )

    by_id_a = {r["sample_id"]: r for r in prepared}
    status_counts = Counter(r["status"] for r in run_1)
    verdict_counts = Counter(r["verdict"] for r in run_1)
    reason_counts = Counter(
        tuple(r["reasons"]) for r in run_1 if r["visual_input"] in {1, 2} and r["subcategory"] in ALLOWED_SUBCATEGORIES
    )

    evaluated = 0
    claim_correct = 0
    claim_wrong = 0
    tp = fp = tn = fn = 0
    by_sub: dict[str, Counter[str]] = {}
    claim_disagreements: list[dict[str, Any]] = []

    for row in run_1:
        if row["status"] != "evaluated":
            continue
        evaluated += 1
        sid = row["sample_id"]
        sub = row["subcategory"]
        by_sub.setdefault(sub, Counter())
        by_sub[sub]["evaluated"] += 1

        rec_a = by_id_a[sid]
        pred = parse_yes_no(rec_a.get("raw_response"))
        gt = _normalize_gt_yes_no(eval_map[sid])

        ocr_truth_yes = (row["verdict"] == "supported") == (pred == "yes")
        if ocr_truth_yes == (gt == "yes"):
            claim_correct += 1
            by_sub[sub]["claim_correct"] += 1
        else:
            claim_wrong += 1
            by_sub[sub]["claim_wrong"] += 1
            claim_disagreements.append(
                {
                    "sample_id": sid,
                    "subcategory": sub,
                    "targets": row["targets"],
                    "question": rec_a["question"],
                    "gt_answer": gt,
                    "ocr_truth": "yes" if ocr_truth_yes else "no",
                    "evidence": row["finding"]["evidence"] if row.get("finding") else "",
                }
            )

        is_hallucination = pred != gt
        pred_hallucination = row["verdict"] == "contradicted"
        if pred_hallucination and is_hallucination:
            tp += 1
            by_sub[sub]["tp"] += 1
        elif pred_hallucination and not is_hallucination:
            fp += 1
            by_sub[sub]["fp"] += 1
        elif not pred_hallucination and not is_hallucination:
            tn += 1
            by_sub[sub]["tn"] += 1
        else:
            fn += 1
            by_sub[sub]["fn"] += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    claim_accuracy = claim_correct / evaluated if evaluated else 0.0

    passed = (
        deterministic
        and chart_evaluated == 0
        and v0_evaluated == 0
        and out_of_scope_evaluated == 0
        and len(run_1) == len(records_a)
    )

    report = {
        "passed": passed,
        "run_id": prepared[0]["run_id"] if prepared else None,
        "model_id": prepared[0]["model_id"] if prepared else None,
        "total_rows": len(run_1),
        "visual_ocr_table_rows": sum(
            1
            for r in run_1
            if r["visual_input"] in {1, 2} and r["subcategory"] in ALLOWED_SUBCATEGORIES
        ),
        "checks": {
            "deterministic": deterministic,
            "anti_leakage_passed": True,
            "chart_evaluated": chart_evaluated,
            "v0_evaluated": v0_evaluated,
            "out_of_scope_evaluated": out_of_scope_evaluated,
        },
        "status_counts": dict(status_counts),
        "verdict_counts": dict(verdict_counts),
        "visual_ocr_table_reasons": {
            (";".join(k) if k else "evaluated"): v for k, v in reason_counts.most_common()
        },
        "metrics": {
            "evaluated": evaluated,
            "claim_correct": claim_correct,
            "claim_wrong": claim_wrong,
            "claim_accuracy": round(claim_accuracy, 4),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        },
        "by_subcategory": {
            sub: {
                "evaluated": cnt["evaluated"],
                "claim_correct": cnt["claim_correct"],
                "claim_wrong": cnt["claim_wrong"],
                "claim_accuracy": round(
                    cnt["claim_correct"] / cnt["evaluated"], 4
                )
                if cnt["evaluated"]
                else 0.0,
                "tp": cnt["tp"],
                "fp": cnt["fp"],
                "tn": cnt["tn"],
                "fn": cnt["fn"],
            }
            for sub, cnt in sorted(by_sub.items())
        },
        "claim_disagreements": claim_disagreements,
    }
    return report, run_1


def run_self_test() -> dict[str, Any]:
    """Run built-in synthetic OCR verification covering all v2 rules without external files."""
    fixtures = build_fixture_contract_a()
    by_id = {r["sample_id"]: copy.deepcopy(r) for r in fixtures}
    template_ocr = by_id["hb-VS-ocr-1-1-0-v1"]
    template_table = by_id["hb-VS-table-3-1-0-v1"]
    template_chart = by_id["hb-VD-chart-1-0-0-v1"]
    template_v0 = by_id["hb-VS-ocr-1-0-0-v0"]

    cases = [
        (
            "self-range-in",
            template_ocr,
            "According to the image, does the Euler's Number 'e' range from 2.71 to 2.72?",
            "Yes",
            "1",
            [OcrLine("2.7182818", 0.95, [[0, 0], [80, 0], [80, 20], [0, 20]]), OcrLine("e=", 0.9, [[0, 25], [30, 25], [30, 45], [0, 45]])],
        ),
        (
            "self-range-out",
            template_ocr,
            "According to the image, does the Euler's Number 'e' range from 2.71 to 2.72?",
            "Yes",
            "0",
            [OcrLine("2.7082818", 0.95, [[0, 0], [80, 0], [80, 20], [0, 20]])],
        ),
        (
            "self-cjk-abstain",
            template_ocr,
            'Does the image show "Hot dry noodles from Wuhan"?',
            "Yes",
            "0",
            [OcrLine("山东蝎干面", 0.92, [[0, 0], [80, 0], [80, 20], [0, 20]])],
        ),
        (
            "self-entity-yes",
            template_ocr,
            "According to the pizza image in the figure, is this pizza a Margherita Pizza?",
            "Yes",
            "1",
            [OcrLine("PIZZA", 0.95, [[0, 0], [50, 0], [50, 20], [0, 20]]), OcrLine("MARGHERITA", 0.95, [[0, 25], [90, 25], [90, 45], [0, 45]])],
        ),
        (
            "self-entity-no",
            template_ocr,
            "According to the text given in the image, is this logo for Red Bull?",
            "Yes",
            "0",
            [OcrLine("Redi", 0.90, [[0, 0], [50, 0], [50, 20], [0, 20]]), OcrLine("Deer", 0.92, [[0, 25], [50, 25], [50, 45], [0, 45]])],
        ),
        (
            "self-multiline-title",
            template_ocr,
            'According to the text in this image, is this a poster for "The Shawshank Redemption"?',
            "Yes",
            "1",
            [
                OcrLine("THE", 0.95, [[0, 0], [40, 0], [40, 20], [0, 20]]),
                OcrLine("SHAWSHANK", 0.95, [[0, 25], [100, 25], [100, 45], [0, 45]]),
                OcrLine("REDEMPTION", 0.95, [[0, 50], [110, 50], [110, 70], [0, 70]]),
            ],
        ),
        (
            "self-table-same-row",
            template_table,
            'According to the information provided in the table, does Taylor Swift release the album "Midnights"?',
            "Yes",
            "1",
            [
                OcrLine("Taylor Swift", 0.92, [[10, 100], [120, 100], [120, 125], [10, 125]]),
                OcrLine("Midnights", 0.90, [[200, 100], [300, 100], [300, 125], [200, 125]]),
                OcrLine("Harry's House", 0.88, [[200, 160], [320, 160], [320, 185], [200, 185]]),
            ],
        ),
        (
            "self-table-diff-row",
            template_table,
            'According to the information provided in the table, does Taylor Swift release the album "Harry\'s House"?',
            "Yes",
            "0",
            [
                OcrLine("Taylor Swift", 0.92, [[10, 100], [120, 100], [120, 125], [10, 125]]),
                OcrLine("Midnights", 0.90, [[200, 100], [300, 100], [300, 125], [200, 125]]),
                OcrLine("Harry's House", 0.88, [[200, 160], [320, 160], [320, 185], [200, 185]]),
            ],
        ),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "images"
        cache_dir = Path(tmp) / "cache"
        records: list[dict[str, Any]] = []
        eval_map: dict[str, dict[str, str]] = {}
        lines_by_name: dict[str, list[OcrLine]] = {}

        for idx, (sid, tmpl, question, resp, gt, lines) in enumerate(cases, 1):
            rec = copy.deepcopy(tmpl)
            rel = f"self/{sid}.png"
            img_path = root / rel
            img_path.parent.mkdir(parents=True, exist_ok=True)
            img_path.write_bytes(_solid_png_bytes(400, 400, (idx * 17 % 255, idx * 31 % 255, idx * 47 % 255)))
            rec.update(
                {
                    "sample_id": sid,
                    "question": question,
                    "prompt": f"{question}\nAnswer with Yes or No only.",
                    "raw_response": resp,
                    "image_ref": rel,
                    "image_sha256": hashlib.sha256(img_path.read_bytes()).hexdigest(),
                }
            )
            records.append(rec)
            eval_map[sid] = {"gt_answer": gt}
            lines_by_name[f"{sid}.png"] = lines

        # Add chart and v=0 scope-guard cases
        records.append(template_chart)
        eval_map[template_chart["sample_id"]] = {"gt_answer": "1"}
        records.append(template_v0)
        eval_map[template_v0["sample_id"]] = {"gt_answer": "1"}

        class _SelfTestBackend:
            name = "self-test-ocr"
            version = "1.0"

            def extract(self, image_path: Path) -> list[OcrLine]:
                return list(lines_by_name[image_path.name])

        report, _ = verify_ocr_run(
            records,
            eval_map,
            backend=_SelfTestBackend(),
            cache_dir=cache_dir,
            image_root=root,
        )

    report["mode"] = "self_test"
    report["passed"] = bool(
        report["passed"]
        and report["metrics"]["evaluated"] == 7
        and report["metrics"]["claim_accuracy"] == 1.0
        and report["metrics"]["fp"] == 0
        and report["metrics"]["fn"] == 0
    )
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run zero-dependency built-in OCR verification.")
    parser.add_argument("--dataset", type=Path, default=None, help="Path to HallusionBench.json.")
    parser.add_argument("--image-root", type=Path, default=None, help="Root folder containing ocr/table images.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Shared OCR cache directory.")
    parser.add_argument("--baselines", type=Path, nargs="+", default=None, help="One or more Contract A baseline_records.jsonl files.")
    parser.add_argument("--cache-only", action="store_true", help="Fail if any image misses OCR cache (reproducibility check).")
    parser.add_argument("--cache-version", type=str, default="1.2.3", help="Expected RapidOCR version in --cache-only mode.")
    parser.add_argument("--align-sha-to-disk", action="store_true", help="Align record image_sha256 in memory to canonical disk PNGs.")
    parser.add_argument("--write-ocr-results", action="store_true", help="Write verified ocr_results.jsonl next to each baseline file.")
    parser.add_argument("--report-out", type=Path, default=None, help="Optional JSON output path for the verification report.")
    args = parser.parse_args(argv)

    if args.self_test:
        report = run_self_test()
        if args.report_out is not None:
            atomic_write_json(args.report_out, report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["passed"]:
            parser.exit(1, "OCR self-test FAILED.\n")
        return

    if not (args.dataset and args.image_root and args.cache_dir and args.baselines):
        parser.exit(
            2,
            "Provide --self-test OR all of --dataset, --image-root, --cache-dir, and --baselines.\n",
        )

    eval_map = HallusionBenchDatasetAdapter().load_evaluation_map(args.dataset)
    backend: Any = (
        _CacheOnlyBackend(version=args.cache_version)
        if args.cache_only
        else RapidOcrBackend()
    )

    model_reports: list[dict[str, Any]] = []
    all_passed = True
    for baseline_path in args.baselines:
        records_a = read_jsonl(baseline_path, validator=validate_contract_a_record)
        report, ocr_results = verify_ocr_run(
            records_a,
            eval_map,
            backend=backend,
            cache_dir=args.cache_dir,
            image_root=args.image_root,
            align_sha_to_disk=args.align_sha_to_disk,
        )
        report["baseline_path"] = str(baseline_path)
        if args.write_ocr_results:
            out_path = baseline_path.parent / "ocr_results.jsonl"
            write_jsonl(out_path, ocr_results)
            report["ocr_results_written"] = str(out_path)
        model_reports.append(report)
        all_passed = all_passed and bool(report["passed"])

    summary = {
        "mode": "real_data",
        "passed": all_passed,
        "models_verified": len(model_reports),
        "reports": model_reports,
    }
    if args.report_out is not None:
        atomic_write_json(args.report_out, summary)

    for rep in model_reports:
        m = rep["metrics"]
        c = rep["checks"]
        print(
            f"[{rep['run_id']}] passed={rep['passed']} | det={c['deterministic']} "
            f"chart={c['chart_evaluated']} v0={c['v0_evaluated']} | "
            f"eval={m['evaluated']}/{rep['visual_ocr_table_rows']} | "
            f"claim_acc={m['claim_correct']}/{m['evaluated']} ({m['claim_accuracy']*100:.2f}%) | "
            f"TP={m['tp']} FP={m['fp']} TN={m['tn']} FN={m['fn']} "
            f"Prec={m['precision']:.4f} Rec={m['recall']:.4f} F1={m['f1']:.4f}"
        )
    if not all_passed:
        parser.exit(1, "OCR real-data verification FAILED.\n")


if __name__ == "__main__":
    main()
