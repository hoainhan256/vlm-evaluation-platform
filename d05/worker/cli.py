"""Command-line interface for D05 detector evaluation and experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluator import EvaluationConfig, evaluate_detector
from .experiments import compare_experiments, write_comparison_artifacts
from .loader import load_ground_truth, load_predictions
from .mock_detector import generate_mock_predictions_jsonl, generate_mock_run_bundle
from .reporter import write_evaluation_artifacts


def _cmd_evaluate(args: argparse.Namespace) -> int:
    gt_samples = load_ground_truth(
        [Path(p) for p in args.ground_truth],
        only_approved=not args.include_unapproved,
        split_filter=args.split,
    )
    if not gt_samples:
        raise SystemExit("Không tìm thấy mẫu Ground Truth nào khớp điều kiện lọc.")

    predictions, sources_meta = load_predictions([Path(p) for p in args.predictions])
    config = EvaluationConfig(
        experiment_id=args.experiment_id,
        detector_id_filter=args.detector_id,
        empty_findings_as=args.empty_findings_as,
        allow_sample_id_fallback=args.allow_sample_id_fallback,
        notes=args.notes or "",
    )
    result = evaluate_detector(
        gt_samples,
        predictions,
        config=config,
        prediction_sources=sources_meta,
    )
    created = write_evaluation_artifacts(
        result,
        Path(args.output_dir),
        max_examples_per_group=args.max_examples,
    )
    counts = result["overall"]["counts"]
    metrics = result["overall"]["metrics"]
    print(
        json.dumps(
            {
                "experiment_id": args.experiment_id,
                "evaluated_samples": counts["evaluated_samples"],
                "true_positive": counts["true_positive"],
                "false_negative": counts["false_negative"],
                "false_positive": counts["false_positive"],
                "true_negative": counts["true_negative"],
                "uncertain_total": counts["uncertain_total"],
                "technical_error": counts["technical_error"],
                "missing_prediction": counts["missing_prediction"],
                "precision": metrics["precision"],
                "recall_strict": metrics["recall_strict"],
                "f1_strict": metrics["f1_strict"],
                "artifacts": {k: str(v) for k, v in created.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    summaries = []
    for raw_path in args.summaries:
        path = Path(raw_path)
        if path.is_dir():
            path = path / "evaluation_summary.json"
        if not path.is_file():
            raise FileNotFoundError(f"Summary file not found: {path}")
        summaries.append(json.loads(path.read_text(encoding="utf-8-sig")))

    comparison = compare_experiments(summaries)
    created = write_comparison_artifacts(comparison, Path(args.output_dir))
    print(
        json.dumps(
            {
                "total_experiments": comparison["total_experiments"],
                "artifacts": {k: str(v) for k, v in created.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _cmd_mock_predictions(args: argparse.Namespace) -> int:
    gt_samples = load_ground_truth(
        [Path(p) for p in args.ground_truth],
        only_approved=not args.include_unapproved,
        split_filter=args.split,
    )
    if not gt_samples:
        raise SystemExit("Không có mẫu Ground Truth nào để sinh dữ liệu giả lập.")

    out_path = Path(args.output)
    if args.format == "run_bundle":
        generate_mock_run_bundle(
            gt_samples,
            out_path,
            detector_id=args.detector_id,
            profile=args.profile,
            seed=args.seed,
        )
    else:
        generate_mock_predictions_jsonl(
            gt_samples,
            out_path,
            detector_id=args.detector_id,
            profile=args.profile,
            seed=args.seed,
        )
    print(
        json.dumps(
            {
                "output": str(out_path),
                "format": args.format,
                "profile": args.profile,
                "samples": len(gt_samples),
            },
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    """Run a full multi-experiment mock benchmark demo on D02 workspaces."""
    gt_samples = load_ground_truth(
        [Path(p) for p in args.ground_truth],
        only_approved=True,
    )
    if not gt_samples:
        raise SystemExit("Không tìm thấy dữ liệu evaluation.jsonl trong đường dẫn D02.")

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    summaries = []

    for profile in ("balanced", "strict", "conservative"):
        exp_id = f"mock-{profile}"
        exp_dir = out_root / exp_id
        pred_path = exp_dir / f"mock_predictions_{profile}.jsonl"
        generate_mock_predictions_jsonl(
            gt_samples,
            pred_path,
            detector_id=f"mock-detector-{profile}",
            profile=profile,
            seed=args.seed,
        )
        predictions, sources_meta = load_predictions([pred_path])
        result = evaluate_detector(
            gt_samples,
            predictions,
            config=EvaluationConfig(
                experiment_id=exp_id,
                notes=f"Thí nghiệm giả lập với profile '{profile}' (dùng để kiểm thử pipeline D05 trước khi nhận đầu ra thật từ D03/D04).",
            ),
            prediction_sources=sources_meta,
        )
        write_evaluation_artifacts(result, exp_dir, max_examples_per_group=args.max_examples)
        summaries.append({k: v for k, v in result.items() if k != "per_sample_rows"})

    comparison = compare_experiments(summaries)
    comp_artifacts = write_comparison_artifacts(comparison, out_root)
    print(
        json.dumps(
            {
                "ground_truth_samples": len(gt_samples),
                "experiments_run": [s["experiment"]["experiment_id"] for s in summaries],
                "comparison_artifacts": {k: str(v) for k, v in comp_artifacts.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m d05.worker",
        description="D05 - Đánh giá detector tiền đề sai và quản lý thí nghiệm.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # evaluate
    p_eval = subparsers.add_parser(
        "evaluate",
        help="Đánh giá 1 file/tập file kết quả detector so với Ground Truth D02.",
    )
    p_eval.add_argument(
        "--ground-truth",
        "-g",
        nargs="+",
        required=True,
        help="Đường dẫn tới file evaluation.jsonl, thư mục workspace D02, hoặc thư mục d02/data.",
    )
    p_eval.add_argument(
        "--predictions",
        "-p",
        nargs="+",
        required=True,
        help="Đường dẫn tới 1 hoặc nhiều file kết quả detector (run_bundle .json hoặc .jsonl).",
    )
    p_eval.add_argument(
        "--output-dir",
        "-o",
        required=True,
        help="Thư mục xuất báo cáo, bảng theo mã mẫu và ví dụ đối chiếu.",
    )
    p_eval.add_argument(
        "--experiment-id",
        default="detector-eval",
        help="Mã tên thí nghiệm (mặc định: detector-eval).",
    )
    p_eval.add_argument(
        "--detector-id",
        default=None,
        help="Chỉ đánh giá các finding thuộc detector_id cụ thể (mặc định: tất cả).",
    )
    p_eval.add_argument(
        "--empty-findings-as",
        choices=("uncertain", "supported"),
        default="uncertain",
        help="Cách xử lý khi findings rỗng (mặc định: uncertain).",
    )
    p_eval.add_argument(
        "--split",
        default=None,
        help="Lọc theo trường split trong D02 (ví dụ: evaluation).",
    )
    p_eval.add_argument(
        "--include-unapproved",
        action="store_true",
        help="Bao gồm cả mẫu chưa APPROVED (mặc định chỉ đánh giá mẫu đã duyệt).",
    )
    join_mode = p_eval.add_mutually_exclusive_group()
    join_mode.add_argument(
        "--strict-uid",
        action="store_true",
        help="Chỉ ghép theo record_uid. Đây là mặc định.",
    )
    join_mode.add_argument(
        "--allow-sample-id-fallback",
        action="store_true",
        help="Cho phép ghép theo sample_id cho đối chiếu dữ liệu lịch sử đã xác minh.",
    )
    p_eval.add_argument(
        "--max-examples",
        type=int,
        default=3,
        help="Số ví dụ tối đa cho mỗi nhóm trong review_examples.md (mặc định: 3).",
    )
    p_eval.add_argument("--notes", default="", help="Ghi chú cấu hình thí nghiệm.")
    p_eval.set_defaults(func=_cmd_evaluate)

    # compare
    p_cmp = subparsers.add_parser(
        "compare",
        help="So sánh nhiều thí nghiệm D05 từ các file evaluation_summary.json.",
    )
    p_cmp.add_argument(
        "--summaries",
        "-s",
        nargs="+",
        required=True,
        help="Danh sách thư mục thí nghiệm hoặc file evaluation_summary.json.",
    )
    p_cmp.add_argument(
        "--output-dir",
        "-o",
        required=True,
        help="Thư mục xuất bảng so sánh thí nghiệm.",
    )
    p_cmp.set_defaults(func=_cmd_compare)

    # mock-predictions
    p_mock = subparsers.add_parser(
        "mock-predictions",
        help="Sinh file dự đoán detector giả lập từ D02 để kiểm thử trước khi có D03/D04.",
    )
    p_mock.add_argument("--ground-truth", "-g", nargs="+", required=True)
    p_mock.add_argument("--output", "-o", required=True)
    p_mock.add_argument(
        "--format",
        choices=("jsonl", "run_bundle"),
        default="jsonl",
    )
    p_mock.add_argument(
        "--profile",
        choices=("balanced", "strict", "conservative"),
        default="balanced",
    )
    p_mock.add_argument("--detector-id", default="mock-detector")
    p_mock.add_argument("--seed", type=int, default=42)
    p_mock.add_argument("--split", default=None)
    p_mock.add_argument("--include-unapproved", action="store_true")
    p_mock.set_defaults(func=_cmd_mock_predictions)

    # demo
    p_demo = subparsers.add_parser(
        "demo",
        help="Chạy demo trọn bộ 3 thí nghiệm giả lập trên dữ liệu D02 và xuất bảng so sánh.",
    )
    p_demo.add_argument(
        "--ground-truth",
        "-g",
        nargs="+",
        default=["d02/data"],
        help="Đường dẫn tới d02/data hoặc các workspace cụ thể (mặc định: d02/data).",
    )
    p_demo.add_argument(
        "--output-dir",
        "-o",
        default="d05/outputs/demo",
        help="Thư mục xuất kết quả demo (mặc định: d05/outputs/demo).",
    )
    p_demo.add_argument("--seed", type=int, default=42)
    p_demo.add_argument("--max-examples", type=int, default=3)
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
