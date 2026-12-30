"""Register local HallusionBench model runs into artifacts/runs/hb-web-* for the Web API."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
import re
import shutil
from typing import Any

from worker.datasets import validate_run_bundle
from .bundle_export import export_hallusion_run_bundle
from .schemas import atomic_write_json, read_jsonl

DEFAULT_WEB_MODELS: tuple[tuple[str, str], ...] = (
    ("smolvlm2", "smolvlm2-2.2b-instruct"),
    ("qwen3", "qwen3-vl-4b-instruct"),
    ("phi4", "phi4-multimodal-instruct"),
)
_SLUG_RE = re.compile(r"^[a-z0-9._-]+$")
_IMAGE_PREFIX = ("datasets", "hallusionbench", "images")


def _first_existing(directory: Path, names: Sequence[str], label: str) -> Path:
    for name in names:
        cand = directory / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not locate {label} in {directory} (tried {list(names)})")


def _resolve_source_image(images_src: Path, image_ref: str) -> tuple[Path, PurePosixPath] | None:
    text = image_ref.replace("\\", "/").strip()
    if not text or "\x00" in text or text.startswith("/"):
        return None
    parts = [p for p in text.split("/") if p]
    if not parts or any(p in {".", ".."} for p in parts):
        return None
    rel_parts = parts[len(_IMAGE_PREFIX) :] if tuple(parts[: len(_IMAGE_PREFIX)]) == _IMAGE_PREFIX else parts
    if not rel_parts:
        return None
    rel_posix = PurePosixPath(*rel_parts)
    src_root = images_src.resolve()
    cand = src_root.joinpath(*rel_posix.parts)
    if cand.is_file():
        resolved = cand.resolve()
        if resolved.is_relative_to(src_root):
            return resolved, rel_posix
    parent = cand.parent
    if parent.is_dir():
        target_lower = cand.name.lower()
        matches = [p for p in parent.iterdir() if p.is_file() and p.name.lower() == target_lower]
        if len(matches) == 1:
            resolved = matches[0].resolve()
            if resolved.is_relative_to(src_root):
                return resolved, rel_posix
    return None


def register_hallusion_web_run(
    model_dir: Path,
    images_src: Path,
    output_root: Path,
    *,
    slug: str,
) -> Path:
    clean_slug = slug.strip().lower()
    if not _SLUG_RE.fullmatch(clean_slug):
        raise ValueError(f"Invalid HallusionBench web slug {slug!r}; must match {_SLUG_RE.pattern}")

    src_dir = Path(model_dir).resolve()
    baseline_path = _first_existing(src_dir, ("baseline_records.jsonl", "contract_a.jsonl"), "baseline JSONL")
    causes_path = _first_existing(src_dir, ("cause_labels.jsonl", "decision_tree_causes.jsonl", "contract_c.jsonl"), "cause labels JSONL")

    baseline_records = read_jsonl(baseline_path)
    cause_records = read_jsonl(causes_path)
    run_id = f"hb-web-{clean_slug}"
    bundle = export_hallusion_run_bundle(
        baseline_records,
        cause_records,
        detector_records=None,
        run_id=run_id,
    )
    validated = validate_run_bundle(bundle)

    run_dir = Path(output_root) / run_id
    images_out = run_dir / "images"
    images_out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_dir / "run-bundle.json", validated)

    copied = 0
    seen_targets: set[PurePosixPath] = set()
    images_src_path = Path(images_src)
    if images_src_path.is_dir():
        for sample in validated["samples"]:
            ref = sample.get("image_ref")
            if not ref:
                continue
            found = _resolve_source_image(images_src_path, str(ref))
            if found is None:
                continue
            src_file, rel_posix = found
            if rel_posix in seen_targets:
                continue
            seen_targets.add(rel_posix)
            dst_file = images_out.joinpath(*rel_posix.parts)
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            if not dst_file.is_file() or dst_file.stat().st_size != src_file.stat().st_size:
                shutil.copy2(src_file, dst_file)
            copied += 1

    stage2_artifact_names = (
        "stage2_mitigation_report.json",
        "routed_stage2_P13_Esel_O_pos.jsonl",
        "routed_stage2_P13_PA2_ocr_table.jsonl",
        "pa2_records.jsonl",
    )
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "run_id": run_id,
        "slug": clean_slug,
        "artifacts_dir": str(src_dir),
        "images_root": str(images_out.resolve()),
        "copied_images": copied,
        "stage2_artifacts": {name: (src_dir / name).is_file() for name in stage2_artifact_names},
    }
    atomic_write_json(run_dir / "hallusion-artifacts.json", manifest)
    return run_dir


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Register all 3 pinned HallusionBench models.")
    parser.add_argument("--hallusion-root", type=Path, default=Path("artifacts/hallusion"))
    parser.add_argument("--images-src", type=Path, default=Path("artifacts/datasets/hallusionbench/images"))
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--slug", default=None)
    args = parser.parse_args(argv)

    if args.all:
        for slug, folder in DEFAULT_WEB_MODELS:
            model_dir = args.hallusion_root / folder
            out = register_hallusion_web_run(model_dir, args.images_src, args.output_root, slug=slug)
            print(f"Registered {slug} -> {out}")
        return

    if args.model_dir is None or not args.slug:
        parser.error("Provide --all or both --model-dir and --slug")
    out = register_hallusion_web_run(args.model_dir, args.images_src, args.output_root, slug=args.slug)
    print(f"Registered {args.slug} -> {out}")


if __name__ == "__main__":
    main()
