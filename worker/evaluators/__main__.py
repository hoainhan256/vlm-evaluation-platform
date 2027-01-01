"""Run score audits without modifying the input run bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from worker.datasets.io import read_json_utf8
from .artifact_import import import_benchmark_artifacts
from .historical import evaluate_historical_bundle
from .mmhal import apply_mmhal_chat_scores, audit_mmhal_bundle
from .mmhal_judge import DEFAULT_LOCAL_MODEL, DEFAULT_PROVIDER, judge_mmhal_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    mmhal = subparsers.add_parser("audit-mmhal", help="Recompute MMHal summary from saved per-sample scores")
    mmhal.add_argument("bundle", type=Path)
    mmhal.add_argument("--expected-count", type=int)
    mmhal.add_argument("--expected-total", type=float)
    mmhal.add_argument("--expected-below", type=int)
    chat = subparsers.add_parser("apply-mmhal-chat-scores", help="Apply GPT-6 scores to a worker bundle and print the evaluated copy")
    chat.add_argument("bundle", type=Path)
    chat.add_argument("scores", type=Path)
    judge = subparsers.add_parser("judge-mmhal", help="Automatically score a completed MMHal worker bundle via API, Cloud GPU, or Local judge")
    judge.add_argument("bundle", type=Path)
    judge.add_argument("--mode", choices=("api", "local", "cloud"), required=True)
    judge.add_argument("--provider", default=DEFAULT_PROVIDER)
    judge.add_argument("--base-url", default="")
    judge.add_argument("--api-model", default="")
    judge.add_argument("--local-model", default=DEFAULT_LOCAL_MODEL)
    judge.add_argument("--cloud-url", default="")
    judge.add_argument("--cloud-platform", default="kaggle_api")
    judge.add_argument("--cloud-gpu", default="NvidiaTeslaT4")
    judge.add_argument("--progress-file", type=Path, default=None)
    judge.add_argument("--output", type=Path, default=None)
    imported = subparsers.add_parser("import-artifacts", help="Re-score the cloned project's POPE/HallusionBench pilot results and audit saved MMHal scores")
    imported.add_argument("--benchmark-root", type=Path, required=True)
    imported.add_argument("--output-dir", type=Path, default=Path("artifacts/b06"))
    imported.add_argument("--hallusion-ref", default="origin/benchmark/hallusionbench")
    imported.add_argument("--overwrite", action="store_true")
    historical = subparsers.add_parser("evaluate-bundle", help="Re-evaluate a POPE/HallusionBench bundle or audit saved MMHal scores")
    historical.add_argument("bundle", type=Path)
    historical.add_argument("--output", type=Path, default=None)
    historical.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "audit-mmhal":
            bundle = read_json_utf8(args.bundle)
            report = audit_mmhal_bundle(
                bundle,
                expected_sample_count=args.expected_count,
                expected_score_total=args.expected_total,
                expected_below_threshold=args.expected_below,
            ).to_dict()
        elif args.command == "apply-mmhal-chat-scores":
            source_bytes = args.bundle.read_bytes()
            report = apply_mmhal_chat_scores(
                json.loads(source_bytes), read_json_utf8(args.scores), source_bytes=source_bytes,
            )
        elif args.command == "judge-mmhal":
            source_bytes = args.bundle.read_bytes()
            report = judge_mmhal_bundle(
                json.loads(source_bytes),
                source_bytes=source_bytes,
                mode=args.mode,
                provider=args.provider,
                base_url=args.base_url or None,
                api_model=args.api_model or None,
                local_model=args.local_model,
                cloud_url=args.cloud_url or None,
                cloud_platform=args.cloud_platform,
                cloud_gpu=args.cloud_gpu,
                progress_file=args.progress_file,
            )
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        elif args.command == "import-artifacts":
            report = import_benchmark_artifacts(
                args.benchmark_root,
                args.output_dir,
                hallusion_ref=args.hallusion_ref,
                overwrite=args.overwrite,
            )
        else:
            source_path = args.bundle.resolve()
            output_path = args.output.resolve() if args.output else source_path.with_name(source_path.stem + ".evaluated.bundle.json")
            if source_path == output_path:
                raise ValueError("Output path must differ from source bundle; input bundles are never overwritten")
            if output_path.exists() and not args.overwrite:
                raise FileExistsError(f"Output bundle exists: {output_path}; pass --overwrite to replace it")
            source_bundle = read_json_utf8(source_path)
            evaluated_bundle, summary = evaluate_historical_bundle(source_bundle)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(evaluated_bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            report = {
                "input_bundle": str(source_path),
                "output_bundle": str(output_path),
                "run_id": evaluated_bundle["run_id"],
                "dataset_id": evaluated_bundle["dataset"]["id"],
                "evaluated_samples": evaluated_bundle["benchmark"]["evaluated_samples"],
                "summary": summary,
            }
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(2, f"Evaluator command failed: {exc}\n")
    print(json.dumps(report, ensure_ascii=args.command in ("apply-mmhal-chat-scores", "judge-mmhal"), indent=2))
    if isinstance(report, dict) and report.get("all_metrics_match_source") is False:
        raise SystemExit(1)
    if isinstance(report, dict) and report.get("ok") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
