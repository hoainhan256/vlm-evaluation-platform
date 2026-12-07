"""End-to-end orchestration helpers connecting all stages of the D02 pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import DEFAULT_DATA_DIR, read_json, read_jsonl, write_json
from .deduplicate import detect_duplicates
from .image_identity import resolve_image_identity
from .ingest import ingest_sources
from .inventory import build_inventory, load_inventory, save_inventory
from .leakage import detect_leakage
from .normalize import normalize_record
from .registry import SourceRegistry
from .report import write_all_reports
from .split import analyze_split_readiness, split_dataset


def build_inventory_from_manifest(
    manifest_path: Path,
    workspace_dir: Path = DEFAULT_DATA_DIR,
    project_root: Path | None = None,
    near_duplicate_threshold: int = 4,
) -> dict[str, Any]:
    """Run Registry -> Ingestion -> Validation -> Normalization -> Image Identity -> Deduplication -> Inventory."""
    work_dir = Path(workspace_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    registry = SourceRegistry.load(Path(manifest_path))
    batch = ingest_sources(registry)

    normalized: list[dict[str, Any]] = []
    for raw in batch.records:
        source = registry.get(raw.source_id)
        assert source is not None
        rec = normalize_record(raw, source)
        resolve_image_identity(rec, source=source, project_root=project_root)
        normalized.append(rec)

    dup_summary = detect_duplicates(normalized, near_duplicate_threshold=near_duplicate_threshold)
    inventory = build_inventory(normalized)

    registry_path = registry.save(work_dir / "source_registry.json")
    inventory_path = save_inventory(inventory, work_dir / "sample_inventory.jsonl")
    dup_path = write_json(work_dir / "duplicate_clusters.json", dup_summary)

    report_paths = write_all_reports(
        work_dir,
        registry=registry,
        records=inventory,
        duplicate_summary=dup_summary,
        ingestion_errors=batch.errors,
    )

    return {
        "registry_path": str(registry_path),
        "inventory_path": str(inventory_path),
        "duplicate_clusters_path": str(dup_path),
        "total_records": len(inventory),
        "eligible_records": sum(1 for r in inventory if r["eligible_for_annotation"]),
        "source_errors": batch.errors,
        "report_paths": report_paths,
    }


def run_split_and_audit(
    workspace_dir: Path = DEFAULT_DATA_DIR,
    eval_ratio: float = 0.4,
    seed: int = 42,
    split_version: str = "v1.0",
    require_approved: bool = True,
    existing_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Run Splitting -> Leakage Audit -> Inventory Save -> Full Reports on an existing workspace."""
    work_dir = Path(workspace_dir)
    inventory = load_inventory(work_dir / "sample_inventory.jsonl")
    registry = SourceRegistry.load(work_dir / "source_registry.json")
    dup_path = work_dir / "duplicate_clusters.json"
    dup_summary = read_json(dup_path) if dup_path.is_file() else {}

    splits_dir = work_dir / "splits"
    manifest = split_dataset(
        inventory,
        output_dir=splits_dir,
        eval_ratio=eval_ratio,
        seed=seed,
        split_version=split_version,
        require_approved=require_approved,
        existing_manifest_path=existing_manifest_path,
    )
    save_inventory(inventory, work_dir / "sample_inventory.jsonl")

    prompt_dev = read_jsonl(Path(manifest["outputs"]["prompt_dev"]))
    evaluation = read_jsonl(Path(manifest["outputs"]["evaluation"]))
    leakage_rep = detect_leakage(prompt_dev, evaluation, output_path=splits_dir / "leakage_report.json")

    report_paths = write_all_reports(
        work_dir,
        registry=registry,
        records=inventory,
        duplicate_summary=dup_summary,
        prompt_dev=prompt_dev,
        evaluation=evaluation,
        split_manifest=manifest,
        leakage_report=leakage_rep,
    )
    return {
        "manifest": manifest,
        "leakage_report": leakage_rep,
        "report_paths": report_paths,
    }


def inspect_split_readiness(workspace_dir: Path = DEFAULT_DATA_DIR, require_approved: bool = True) -> dict[str, Any]:
    """Preview sample counts, group counts, and recommended split ratio without writing splits."""
    work_dir = Path(workspace_dir)
    inventory = load_inventory(work_dir / "sample_inventory.jsonl")
    return analyze_split_readiness(inventory, require_approved=require_approved)
