"""Command-line interface for the D02 data curation & ground truth pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .adapters import list_adapters
from .annotation import export_annotation_template, import_annotations
from .annotation_review import apply_review_decision, check_annotation_consistency
from .config import DEFAULT_DATA_DIR, read_json, read_jsonl
from .deduplicate import detect_duplicates
from .inventory import load_inventory, save_inventory
from .leakage import detect_leakage
from .pipeline import build_inventory_from_manifest, inspect_split_readiness, run_split_and_audit
from .registry import SourceEntry, SourceRegistry
from .report import write_all_reports
from .ui_server import serve_ui


def _print_json(data: object) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m d02.worker.cli",
        description="D02 multi-source dataset curation, annotation, splitting, and quality-check CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. list-adapters
    sub.add_parser("list-adapters", help="List available input adapters.")

    # 2. register-source
    p_reg = sub.add_parser("register-source", help="Register a dataset or inference source into a manifest JSON.")
    p_reg.add_argument("--manifest", type=Path, required=True)
    p_reg.add_argument("--source-id", required=True)
    p_reg.add_argument("--adapter", required=True)
    p_reg.add_argument("--source-path", required=True)
    p_reg.add_argument("--dataset-id", default="unknown")
    p_reg.add_argument("--dataset-name", default="unknown")
    p_reg.add_argument("--dataset-version", default="unknown")
    p_reg.add_argument("--benchmark-name", default="unknown")
    p_reg.add_argument("--model-id", default="unknown")
    p_reg.add_argument("--model-name", default="unknown")
    p_reg.add_argument("--model-revision", default="unknown")
    p_reg.add_argument("--run-id", default="unknown")
    p_reg.add_argument("--dataset-source-path", default=None)
    p_reg.add_argument("--config-source-path", default=None)
    p_reg.add_argument("--image-root", default=None)
    p_reg.add_argument("--overwrite", action="store_true")

    # 3. ingest (build inventory + quality reports)
    p_ing = sub.add_parser("ingest", help="Ingest sources from manifest, resolve images, detect duplicates, and build inventory.")
    p_ing.add_argument("--manifest", type=Path, required=True)
    p_ing.add_argument("--workspace", type=Path, default=DEFAULT_DATA_DIR)
    p_ing.add_argument("--project-root", type=Path, default=Path("."))
    p_ing.add_argument("--near-dup-threshold", type=int, default=4)

    # 4. export-template
    p_exp = sub.add_parser("export-template", help="Export UTF-8-SIG annotation CSV/JSONL template.")
    p_exp.add_argument("--workspace", type=Path, default=DEFAULT_DATA_DIR)
    p_exp.add_argument("--csv-out", type=Path, default=None)
    p_exp.add_argument("--jsonl-out", type=Path, default=None)
    p_exp.add_argument("--include-ineligible", action="store_true")

    # 5. import-annotations
    p_imp = sub.add_parser("import-annotations", help="Import and validate one or more annotation CSV/JSONL files.")
    p_imp.add_argument("--workspace", type=Path, default=DEFAULT_DATA_DIR)
    p_imp.add_argument("--files", type=Path, nargs="+", required=True)
    p_imp.add_argument("--overwrite-approved", action="store_true")

    # 6. review
    p_rev = sub.add_parser("review", help="Approve, reject, or adjudicate sample annotations.")
    p_rev.add_argument("--workspace", type=Path, default=DEFAULT_DATA_DIR)
    rev_target = p_rev.add_mutually_exclusive_group(required=True)
    rev_target.add_argument("--record-uid")
    rev_target.add_argument("--all-pending", action="store_true", help="Review all non-disputed PENDING annotated samples.")
    p_rev.add_argument("--decision", choices=["APPROVED", "REJECTED"], required=True)
    p_rev.add_argument("--reviewer-id", required=True)
    p_rev.add_argument("--final-label", default=None)
    p_rev.add_argument("--final-reason", default=None)
    p_rev.add_argument("--final-evidence", default=None)
    p_rev.add_argument("--notes", default=None)

    # 7. check-readiness
    p_ready = sub.add_parser("check-readiness", help="Inspect group counts and label balance before splitting.")
    p_ready.add_argument("--workspace", type=Path, default=DEFAULT_DATA_DIR)
    p_ready.add_argument("--allow-unapproved-draft", action="store_true")

    # 8. split
    p_spl = sub.add_parser("split", help="Run group-aware split into prompt_dev and evaluation and audit leakage.")
    p_spl.add_argument("--workspace", type=Path, default=DEFAULT_DATA_DIR)
    p_spl.add_argument("--eval-ratio", type=float, default=0.4)
    p_spl.add_argument("--seed", type=int, default=42)
    p_spl.add_argument("--split-version", default="v1.0")
    p_spl.add_argument("--allow-unapproved-draft", action="store_true")
    p_spl.add_argument("--existing-manifest", type=Path, default=None)

    # 9. check-leakage
    p_leak = sub.add_parser("check-leakage", help="Audit prompt_dev.jsonl vs evaluation.jsonl for leakage.")
    p_leak.add_argument("--prompt-dev", type=Path, required=True)
    p_leak.add_argument("--evaluation", type=Path, required=True)
    p_leak.add_argument("--out", type=Path, default=None)

    # 10. report
    p_rep = sub.add_parser("report", help="Regenerate all D02 reports and 12 quality gates for workspace.")
    p_rep.add_argument("--workspace", type=Path, default=DEFAULT_DATA_DIR)

    # 11. ui (auto-loading local browser UI)
    p_ui = sub.add_parser("ui", help="Launch local annotator UI that auto-loads templates and images from workspace.")
    p_ui.add_argument("--workspace", type=Path, default=DEFAULT_DATA_DIR)
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.add_argument("--no-browser", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "list-adapters":
        _print_json({"adapters": list_adapters()})
        return 0

    if args.command == "register-source":
        manifest_path: Path = args.manifest
        registry = SourceRegistry.load(manifest_path) if manifest_path.is_file() else SourceRegistry()
        entry = SourceEntry.from_dict(
            {
                "source_id": args.source_id,
                "adapter": args.adapter,
                "source_path": args.source_path,
                "dataset_id": args.dataset_id,
                "dataset_name": args.dataset_name,
                "dataset_version": args.dataset_version,
                "benchmark_name": args.benchmark_name,
                "model_id": args.model_id,
                "model_name": args.model_name,
                "model_revision": args.model_revision,
                "run_id": args.run_id,
                "dataset_source_path": args.dataset_source_path,
                "config_source_path": args.config_source_path,
                "image_root": args.image_root,
            }
        )
        registry.register(entry, overwrite=args.overwrite)
        registry.save(manifest_path)
        _print_json({"registered": entry.source_id, "manifest": str(manifest_path)})
        return 0

    if args.command == "ingest":
        res = build_inventory_from_manifest(
            manifest_path=args.manifest,
            workspace_dir=args.workspace,
            project_root=args.project_root,
            near_duplicate_threshold=args.near_dup_threshold,
        )
        _print_json(res)
        return 0

    if args.command == "export-template":
        work = Path(args.workspace)
        inventory = load_inventory(work / "sample_inventory.jsonl")
        csv_out = args.csv_out or (work / "annotation_template.csv")
        jsonl_out = args.jsonl_out or (work / "annotation_template.jsonl")
        res = export_annotation_template(
            inventory,
            csv_path=csv_out,
            jsonl_path=jsonl_out,
            only_eligible=not args.include_ineligible,
        )
        _print_json(res)
        return 0

    if args.command == "import-annotations":
        work = Path(args.workspace)
        inventory = load_inventory(work / "sample_inventory.jsonl")
        res = import_annotations(inventory, args.files, overwrite_approved=args.overwrite_approved)
        save_inventory(inventory, work / "sample_inventory.jsonl")
        _refresh_reports(work, inventory)
        _print_json(res)
        return 0 if res["validation_error_count"] == 0 else 2

    if args.command == "review":
        work = Path(args.workspace)
        inventory = load_inventory(work / "sample_inventory.jsonl")
        if args.all_pending:
            reviewed_uids: list[str] = []
            for rec in inventory:
                if rec.get("eligible_for_annotation") and rec.get("review_status") == "PENDING" and rec.get("label"):
                    apply_review_decision(
                        rec,
                        decision=args.decision,
                        reviewer_id=args.reviewer_id,
                        notes=args.notes,
                    )
                    reviewed_uids.append(rec["record_uid"])
            save_inventory(inventory, work / "sample_inventory.jsonl")
            _refresh_reports(work, inventory)
            _print_json({"reviewed_count": len(reviewed_uids), "decision": args.decision})
            return 0

        target = next((r for r in inventory if r["record_uid"] == args.record_uid), None)
        if target is None:
            print(f"Record not found: {args.record_uid}", file=sys.stderr)
            return 1
        apply_review_decision(
            target,
            decision=args.decision,
            reviewer_id=args.reviewer_id,
            final_label=args.final_label,
            final_reason=args.final_reason,
            final_evidence=args.final_evidence,
            notes=args.notes,
        )
        save_inventory(inventory, work / "sample_inventory.jsonl")
        _refresh_reports(work, inventory)
        _print_json({"record_uid": target["record_uid"], "review_status": target["review_status"], "label": target["label"]})
        return 0

    if args.command == "check-readiness":
        res = inspect_split_readiness(args.workspace, require_approved=not args.allow_unapproved_draft)
        _print_json(res)
        return 0

    if args.command == "split":
        res = run_split_and_audit(
            workspace_dir=args.workspace,
            eval_ratio=args.eval_ratio,
            seed=args.seed,
            split_version=args.split_version,
            require_approved=not args.allow_unapproved_draft,
            existing_manifest_path=args.existing_manifest,
        )
        _print_json(res)
        return 0 if res["leakage_report"]["passed"] else 2

    if args.command == "check-leakage":
        dev = read_jsonl(args.prompt_dev)
        ev = read_jsonl(args.evaluation)
        rep = detect_leakage(dev, ev, output_path=args.out)
        _print_json(rep)
        return 0 if rep["passed"] else 2

    if args.command == "report":
        work = Path(args.workspace)
        inventory = load_inventory(work / "sample_inventory.jsonl")
        paths = _refresh_reports(work, inventory)
        consistency = check_annotation_consistency(inventory)
        _print_json({"report_paths": paths, "consistency": consistency})
        return 0

    if args.command == "ui":
        serve_ui(workspace_dir=args.workspace, port=args.port, open_browser=not args.no_browser)
        return 0

    return 1


def _refresh_reports(work: Path, inventory: list[dict]) -> dict[str, str]:
    registry = SourceRegistry.load(work / "source_registry.json")
    dup_path = work / "duplicate_clusters.json"
    dup_summary = read_json(dup_path) if dup_path.is_file() else detect_duplicates(inventory)
    splits_dir = work / "splits"
    dev_path = splits_dir / "prompt_dev.jsonl"
    eval_path = splits_dir / "evaluation.jsonl"
    manifest_path = splits_dir / "split_manifest.json"
    leak_path = splits_dir / "leakage_report.json"

    prompt_dev = read_jsonl(dev_path) if dev_path.is_file() else None
    evaluation = read_jsonl(eval_path) if eval_path.is_file() else None
    manifest = read_json(manifest_path) if manifest_path.is_file() else None
    leakage = read_json(leak_path) if leak_path.is_file() else None

    return write_all_reports(
        work,
        registry=registry,
        records=inventory,
        duplicate_summary=dup_summary,
        prompt_dev=prompt_dev,
        evaluation=evaluation,
        split_manifest=manifest,
        leakage_report=leakage,
    )


if __name__ == "__main__":
    raise SystemExit(main())
