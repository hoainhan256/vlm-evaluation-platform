"""CLI for inspecting normalized datasets and importing historical runs into run-bundle v1.0."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from .base import DatasetAdapterError
from .importer import import_historical_run
from .registry import get_dataset_adapter, list_dataset_descriptors


def _cmd_list() -> dict[str, Any] | list[dict[str, Any]]:
    return [asdict(desc) for desc in list_dataset_descriptors()]


def _cmd_inspect(args: argparse.Namespace) -> dict[str, Any]:
    adapter = get_dataset_adapter(args.dataset)
    extra: dict[str, Any] = {}
    if args.strategy:
        extra["strategies"] = args.strategy
    if args.default_strategy:
        extra["default_strategy"] = args.default_strategy
    loaded = adapter.load_dataset(
        args.source,
        artifact_root=args.artifact_root,
        image_dir=args.image_dir,
        sample_ids=args.sample_id,
        offset=args.offset,
        limit=args.limit,
        require_images=args.require_images,
        revision=args.revision,
        **extra,
    )
    model_inputs = [asdict(s.to_model_input()) for s in loaded.samples]
    anti_leakage_ok = all("reference" not in mi and "reference_details" not in mi for mi in model_inputs)
    text_only_count = sum(s.image_ref is None for s in loaded.samples)

    preview = [
        {
            "sample_id": s.sample_id,
            "image_ref": s.image_ref,
            "has_reference": s.reference is not None,
            "metadata_keys": sorted(s.metadata.keys()),
        }
        for s in loaded.samples[: min(5, len(loaded.samples))]
    ]
    return {
        "dataset": loaded.info.to_component(),
        "count": len(loaded.samples),
        "text_only_count": text_only_count,
        "anti_leakage_verified": anti_leakage_ok,
        "preview": preview,
    }


def _cmd_import_run(args: argparse.Namespace) -> dict[str, Any]:
    extra: dict[str, Any] = {}
    if args.strategy:
        extra["strategies"] = args.strategy
    if args.default_strategy:
        extra["default_strategy"] = args.default_strategy
    if args.image_dir is not None:
        extra["image_dir"] = args.image_dir
    if args.require_images:
        extra["require_images"] = True
    if args.sample_id:
        extra["sample_ids"] = args.sample_id
    if args.offset:
        extra["offset"] = args.offset
    if args.limit is not None:
        extra["limit"] = args.limit
    bundle = import_historical_run(
        dataset_id=args.dataset,
        responses_path=args.responses,
        template_path=args.template,
        artifact_root=args.artifact_root,
        run_id=args.run_id,
        model_id=args.model_id,
        model_label=args.model_label,
        model_revision=args.model_revision,
        dataset_revision=args.dataset_revision,
        **extra,
    )
    out_path: Path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.overwrite else "x"
    with out_path.open(mode, encoding="utf-8", newline="\n") as handle:
        json.dump(bundle, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    return {
        "run_id": bundle["run_id"],
        "source": bundle["source"],
        "status": bundle["status"],
        "dataset": bundle["dataset"],
        "progress": bundle["progress"],
        "output": str(out_path),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List registered dataset descriptors as JSON")

    p_inspect = sub.add_parser("inspect", help="Load and summarize a dataset source")
    p_inspect.add_argument("--dataset", required=True, help="Dataset ID (mmhal | pope | hallusionbench)")
    p_inspect.add_argument("--source", required=True, type=Path, help="Dataset JSON/JSONL file or directory")
    p_inspect.add_argument("--artifact-root", type=Path, help="Artifact root directory containing datasets/")
    p_inspect.add_argument("--image-dir", type=Path, help="Explicit directory containing dataset images")
    p_inspect.add_argument("--strategy", action="append", help="POPE split filter (random | popular | adversarial)")
    p_inspect.add_argument("--default-strategy", help="Fallback POPE split when filename/record omits strategy")
    p_inspect.add_argument("--sample-id", action="append", help="Filter by specific sample_id (repeatable)")
    p_inspect.add_argument("--offset", type=int, default=0)
    p_inspect.add_argument("--limit", type=int)
    p_inspect.add_argument("--revision", help="Explicit dataset revision override")
    p_inspect.add_argument("--require-images", action="store_true")

    p_import = sub.add_parser("import-run", help="Import historical responses into a v1.0 run-bundle JSON")
    p_import.add_argument("--dataset", required=True, help="Dataset ID (mmhal | pope | hallusionbench)")
    p_import.add_argument("--responses", required=True, type=Path, help="Historical responses JSON/JSONL or directory")
    p_import.add_argument("--template", type=Path, help="Optional canonical dataset template JSON/JSONL to join")
    p_import.add_argument("--artifact-root", type=Path, help="Optional artifact root directory")
    p_import.add_argument("--image-dir", type=Path, help="Explicit directory containing dataset images")
    p_import.add_argument("--require-images", action="store_true")
    p_import.add_argument("--strategy", action="append", help="Optional POPE split filter")
    p_import.add_argument("--default-strategy", help="Fallback POPE split when filename/record omits strategy")
    p_import.add_argument("--sample-id", action="append", help="Filter by specific sample_id (repeatable)")
    p_import.add_argument("--offset", type=int, default=0)
    p_import.add_argument("--limit", type=int)
    p_import.add_argument("--run-id", required=True)
    p_import.add_argument("--model-id", required=True)
    p_import.add_argument("--model-label", required=True)
    p_import.add_argument("--model-revision")
    p_import.add_argument("--dataset-revision")
    p_import.add_argument("--output", required=True, type=Path)
    p_import.add_argument("--overwrite", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            payload: Any = _cmd_list()
        elif args.command == "inspect":
            payload = _cmd_inspect(args)
        else:
            payload = _cmd_import_run(args)
    except (OSError, ValueError, DatasetAdapterError) as exc:
        parser.exit(1, f"worker.datasets error: {exc}\n")

    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
