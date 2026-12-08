"""Evaluate the visual D03 detector against an approved D02 MMHal split."""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from uuid import uuid4

from d03 import visual, visual_v2
from worker.model_adapters import ModelAdapter, ModelAdapterError
from worker.runner.config import DatasetResolver
from worker.runner.models import ModelRegistry

from .evaluator import EvaluationConfig, evaluate_detector
from .loader import load_ground_truth
from .reporter import write_evaluation_artifacts
from .schema import DetectorPrediction, Finding

DETECTORS = {"v1": visual, "v2": visual_v2}


def evaluate_reviewed_mmhal(
    ground_truth_path: Path,
    resolver: DatasetResolver,
    adapter: ModelAdapter,
    *,
    experiment_id: str,
    review_visibility: str,
    detector_version: str = "v2",
    progress=lambda *_: None,
) -> dict:
    detector = DETECTORS[detector_version]
    raw = ground_truth_path.read_bytes()
    reviewed = load_ground_truth(ground_truth_path, split_filter="evaluation")
    if not reviewed:
        raise ValueError("Tập evaluation không có nhãn APPROVED.")
    if ground_truth_path.read_bytes() != raw:
        raise ValueError("Tệp nhãn đã đổi trong khi đọc.")
    rows = {}
    for line in raw.decode("utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("review_status") == "APPROVED" and row.get("split") == "evaluation":
                if row.get("dataset_id") not in {"mmhal", "Shengcao1006/MMHal-Bench"}:
                    raise ValueError("Gói nhãn phải chỉ chứa tập MMHal.")
                rows[row.get("record_uid")] = row

    dataset = resolver.load("mmhal")
    image_index = defaultdict(list)
    image_hashes = {}
    for sample in dataset.samples:
        path = sample.image_path
        if path is None or not path.is_file():
            continue
        if path not in image_hashes:
            with path.open("rb") as image:
                image_hashes[path] = sha256(image.read()).hexdigest()
        image_index[(sample.question.strip(), image_hashes[path])].append(sample)

    predictions = []
    image_verified = 0
    try:
        for index, gt in enumerate(reviewed, 1):
            row = rows.get(gt.record_uid, {})
            if not gt.run_id or gt.record_uid != f"{gt.run_id}::{gt.sample_id}" or not gt.sample_id:
                raise ValueError("Mỗi mẫu D02 cần record_uid khớp run_id và sample_id.")
            candidates = image_index[(gt.question.strip(), row.get("image_sha256"))]
            error = None
            findings = ()
            if len(candidates) != 1:
                error = "Không nối được đúng một ảnh MMHal theo câu hỏi và SHA-256 đã review."
            else:
                [sample] = candidates
                image_verified += 1
                if not isinstance(gt.reference, str) or gt.reference.strip() != (sample.reference or "").strip():
                    error = "Tham chiếu của nhãn không khớp snapshot MMHal."
                elif row.get("inference_status") != "completed" or not gt.response.strip():
                    error = "Mẫu đã review thiếu câu trả lời suy luận."
                else:
                    try:
                        findings = tuple(Finding(**item) for item in detector.check_visual_answer(
                            {
                                "sample_id": gt.sample_id, "question": gt.question,
                                "response": gt.response, "reference": gt.reference,
                            },
                            sample.image_path,
                            lambda request: adapter.generate(request).raw_response,
                        ))
                    except (ModelAdapterError, OSError):
                        error = "Worker không đọc được ảnh hoặc model kiểm tra gặp lỗi."
            predictions.append(DetectorPrediction(
                record_uid=gt.record_uid, run_id=gt.run_id, sample_id=gt.sample_id,
                status="failed" if error else "completed", findings=findings,
                error=error, detector_id=detector.VISUAL_DETECTOR_ID,
            ))
            progress(index, len(reviewed))
    finally:
        adapter.close()

    result = evaluate_detector(
        reviewed, predictions,
        config=EvaluationConfig(experiment_id=experiment_id, detector_id_filter=detector.VISUAL_DETECTOR_ID),
    )
    result["experiment"].update({
        "ground_truth_source": "D02",
        "ground_truth_split": "evaluation",
        "ground_truth_sha256": sha256(raw).hexdigest(),
        "review_visibility": review_visibility,
        "distinct_annotators": len({row.get("annotator_id") for row in rows.values() if row.get("annotator_id")}),
        "draft_reasons": sum(str(row.get("reason") or "").lstrip().startswith("[Nháp]") for row in rows.values()),
        "unidentified_reviewers": sum(
            str(row.get("reviewed_by") or "").strip().lower() in {"", "ten_nguoi_duyet"}
            for row in rows.values()
        ),
        "answer_model_ids": sorted({sample.model_id for sample in reviewed}),
        "run_ids": sorted({sample.run_id for sample in reviewed}),
        "dataset_revision": dataset.info.revision,
        "verified_images": image_verified,
        "detector_model_id": adapter.identity.model_id,
        "detector_model_revision": adapter.identity.model_revision,
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--experiment-id", default="d05-mmhal-visual")
    parser.add_argument("--detector-version", choices=DETECTORS, default="v2")
    parser.add_argument("--review-visibility", choices=["previously-public", "internal", "unspecified"], default="unspecified")
    args = parser.parse_args()
    adapter = ModelRegistry().create("smolvlm2-2.2b-instruct")

    def progress(index, total):
        if index % 8 == 0 or index == total:
            print(f"D05 {index}/{total}", file=sys.stderr, flush=True)

    result = evaluate_reviewed_mmhal(
        args.ground_truth, DatasetResolver.from_environment(), adapter,
        experiment_id=args.experiment_id, review_visibility=args.review_visibility,
        detector_version=args.detector_version, progress=progress,
    )
    if not result["overall"]["counts"]["evaluated_samples"]:
        raise SystemExit("Không có mẫu nào chạy detector thành công.")
    write_evaluation_artifacts(result, args.output_dir)
    temporary = args.output_dir / f".web-result-{uuid4()}.json"
    try:
        temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        temporary.replace(args.output_dir / "web-result.json")
    finally:
        temporary.unlink(missing_ok=True)
    print(json.dumps(result["overall"], ensure_ascii=True))


if __name__ == "__main__":
    main()
