"""Deterministic, leak-free Dev/Test splitting by canonical topic group_id for HallusionBench."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from worker.datasets.base import DatasetAdapterError
from worker.datasets.hallusionbench import HallusionBenchDatasetAdapter
from .schemas import atomic_write_json, guard_distinct_paths

SPLITS_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class SplitAssignment:
    """Locked Dev/Test assignment at both topic-group (group_id) and sample_id levels."""

    schema_version: str
    seed: int
    dev_ratio: float
    group_to_split: dict[str, str]
    sample_to_split: dict[str, str]
    dev_group_ids: tuple[str, ...]
    test_group_ids: tuple[str, ...]
    strata_summary: dict[str, dict[str, int]]

    def split_for_sample(self, sample_id: str) -> str | None:
        return self.sample_to_split.get(sample_id)

    def split_for_group(self, group_id: str) -> str | None:
        return self.group_to_split.get(group_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "seed": self.seed,
            "dev_ratio": self.dev_ratio,
            "dev_group_ids": list(self.dev_group_ids),
            "test_group_ids": list(self.test_group_ids),
            "group_to_split": dict(sorted(self.group_to_split.items())),
            "sample_to_split": dict(sorted(self.sample_to_split.items())),
            "strata_summary": {k: dict(v) for k, v in sorted(self.strata_summary.items())},
        }


def _extract_fields(item: Any) -> tuple[str, str, str, str, str | None]:
    if isinstance(item, Mapping):
        meta = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}
        sample_id = str(item.get("sample_id") or "").strip()
        category = str(item.get("category") or meta.get("category") or "").strip().upper()
        raw_sub = item.get("subcategory")
        if raw_sub is None:
            raw_sub = meta.get("subcategory")
        subcategory = str(raw_sub).strip() if raw_sub is not None and not isinstance(raw_sub, bool) else ""
        raw_set = item.get("set_id")
        if raw_set is None:
            raw_set = meta.get("set_id")
        set_id = str(raw_set).strip() if raw_set is not None and not isinstance(raw_set, bool) else ""
        raw_gid = item.get("group_id")
        if raw_gid is None:
            raw_gid = meta.get("group_id")
        group_id = str(raw_gid).strip() if raw_gid is not None and not isinstance(raw_gid, bool) and str(raw_gid).strip() else None
        return sample_id, category, subcategory, set_id, group_id

    # DatasetSample-like object
    sample_id = str(getattr(item, "sample_id", "")).strip()
    meta = getattr(item, "metadata", {}) or {}
    category = str(meta.get("category") or "").strip().upper()
    raw_sub = meta.get("subcategory")
    subcategory = str(raw_sub).strip() if raw_sub is not None and not isinstance(raw_sub, bool) else ""
    raw_set = meta.get("set_id")
    set_id = str(raw_set).strip() if raw_set is not None and not isinstance(raw_set, bool) else ""
    raw_gid = meta.get("group_id")
    group_id = str(raw_gid).strip() if raw_gid is not None and not isinstance(raw_gid, bool) and str(raw_gid).strip() else None
    return sample_id, category, subcategory, set_id, group_id


def canonical_group_id(row: Any) -> str:
    """Derive canonical topic-group identifier preventing set_id collisions across subcategories."""
    _, category, subcategory, set_id, explicit_gid = _extract_fields(row)
    if explicit_gid:
        return explicit_gid
    if not category or not set_id:
        raise ValueError("Cannot derive canonical group_id without category and set_id")
    return f"{category}-{subcategory}-{set_id}" if subcategory else f"{category}-{set_id}"


def build_group_splits(
    samples: Sequence[Any],
    *,
    dev_ratio: float = 0.30,
    seed: int = 42,
) -> SplitAssignment:
    """Create a deterministic Dev/Test split stratified by (category, subcategory) over whole group_ids."""
    if isinstance(dev_ratio, bool) or not isinstance(dev_ratio, (int, float)) or not (0.0 < float(dev_ratio) < 1.0):
        raise ValueError(f"dev_ratio must be strictly between 0 and 1, got {dev_ratio!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if not samples:
        raise ValueError("Cannot build splits from an empty sample list")

    seen_samples: set[str] = set()
    sample_to_group: dict[str, str] = {}
    group_to_stratum: dict[str, tuple[str, str]] = {}

    for idx, item in enumerate(samples):
        sample_id, category, subcategory, set_id, _ = _extract_fields(item)
        if not sample_id:
            raise ValueError(f"Sample at index {idx} has no sample_id")
        if sample_id in seen_samples:
            raise ValueError(f"Duplicate sample_id in split input: {sample_id}")
        if not category:
            raise ValueError(f"Sample {sample_id} is missing category")
        seen_samples.add(sample_id)

        gid = canonical_group_id(item)
        stratum = (category, subcategory)
        prev_stratum = group_to_stratum.get(gid)
        if prev_stratum is not None and prev_stratum != stratum:
            raise ValueError(
                f"group_id {gid!r} spans multiple strata: {prev_stratum} vs {stratum}"
            )
        group_to_stratum[gid] = stratum
        sample_to_group[sample_id] = gid

    stratum_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for gid, stratum in group_to_stratum.items():
        stratum_groups[stratum].append(gid)

    group_to_split: dict[str, str] = {}
    strata_summary: dict[str, dict[str, int]] = {}
    dev_groups: list[str] = []
    test_groups: list[str] = []

    for stratum in sorted(stratum_groups):
        cat, sub = stratum
        stratum_key = f"{cat}/{sub}" if sub else cat
        groups = sorted(stratum_groups[stratum])
        n = len(groups)
        if n == 1:
            n_dev = 0
        else:
            n_dev = max(1, min(n - 1, round(n * float(dev_ratio))))

        stratum_seed = int.from_bytes(
            hashlib.sha256(f"{seed}:{cat}:{sub}".encode("utf-8")).digest()[:8], "big"
        )
        rng = random.Random(stratum_seed)
        shuffled = list(groups)
        rng.shuffle(shuffled)

        s_dev = shuffled[:n_dev]
        s_test = shuffled[n_dev:]
        for gid in s_dev:
            group_to_split[gid] = "dev"
            dev_groups.append(gid)
        for gid in s_test:
            group_to_split[gid] = "test"
            test_groups.append(gid)
        strata_summary[stratum_key] = {
            "total_groups": n,
            "dev_groups": len(s_dev),
            "test_groups": len(s_test),
        }

    dev_sorted = tuple(sorted(dev_groups))
    test_sorted = tuple(sorted(test_groups))
    if not set(dev_sorted).isdisjoint(test_sorted):
        raise AssertionError("Split leakage detected between dev and test groups")

    sample_to_split = {sid: group_to_split[gid] for sid, gid in sorted(sample_to_group.items())}
    return SplitAssignment(
        schema_version=SPLITS_SCHEMA_VERSION,
        seed=seed,
        dev_ratio=float(dev_ratio),
        group_to_split=dict(sorted(group_to_split.items())),
        sample_to_split=sample_to_split,
        dev_group_ids=dev_sorted,
        test_group_ids=test_sorted,
        strata_summary=strata_summary,
    )


def verify_no_group_leakage(
    dev_records: Sequence[Any],
    test_records: Sequence[Any],
) -> dict[str, int]:
    """Assert zero group_id and sample_id overlap between Dev and Test partitions."""
    dev_groups = {canonical_group_id(r) for r in dev_records}
    test_groups = {canonical_group_id(r) for r in test_records}
    overlap_groups = sorted(dev_groups & test_groups)

    dev_samples = {s for r in dev_records if (s := _extract_fields(r)[0])}
    test_samples = {s for r in test_records if (s := _extract_fields(r)[0])}
    overlap_samples = sorted(dev_samples & test_samples)

    if overlap_groups or overlap_samples:
        raise ValueError(
            f"Split leakage detected: overlap_groups={overlap_groups}, overlap_samples={overlap_samples}"
        )
    return {
        "dev_groups": len(dev_groups),
        "test_groups": len(test_groups),
        "overlap_groups": 0,
        "dev_samples": len(dev_samples),
        "test_samples": len(test_samples),
        "overlap_samples": 0,
    }


def save_splits_json(assignment: SplitAssignment, path: Path) -> Path:
    """Atomically write SplitAssignment to strict JSON (allow_nan=False)."""
    return atomic_write_json(path, assignment.to_dict())


def load_splits_json(path: Path) -> SplitAssignment:
    """Load and strictly verify a persisted SplitAssignment JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("Splits JSON must be an object")
    required = ("seed", "dev_ratio", "dev_group_ids", "test_group_ids", "group_to_split", "sample_to_split")
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"Splits JSON missing required field(s): {missing}")

    seed = raw["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"Invalid seed in splits JSON: {seed!r}")
    dev_ratio = raw["dev_ratio"]
    if (
        isinstance(dev_ratio, bool)
        or not isinstance(dev_ratio, (int, float))
        or not (0.0 < float(dev_ratio) < 1.0)
    ):
        raise ValueError(f"Invalid dev_ratio in splits JSON: {dev_ratio!r}")

    def _validated_group_list(val: Any, name: str) -> tuple[str, ...]:
        if not isinstance(val, list) or not all(isinstance(x, str) and x.strip() for x in val):
            raise ValueError(f"{name} must be a list of non-empty strings")
        if len(set(val)) != len(val):
            raise ValueError(f"{name} contains duplicate group_ids")
        return tuple(sorted(val))

    dev_ids = _validated_group_list(raw["dev_group_ids"], "dev_group_ids")
    test_ids = _validated_group_list(raw["test_group_ids"], "test_group_ids")
    if not set(dev_ids).isdisjoint(test_ids):
        raise ValueError("Persisted splits JSON contains overlapping dev/test groups")

    group_to_split = raw["group_to_split"]
    if not isinstance(group_to_split, dict):
        raise ValueError("group_to_split must be a JSON object")
    expected_gts = {gid: "dev" for gid in dev_ids} | {gid: "test" for gid in test_ids}
    if group_to_split != expected_gts:
        raise ValueError("group_to_split is inconsistent with dev_group_ids/test_group_ids")

    sample_to_split = raw["sample_to_split"]
    if not isinstance(sample_to_split, dict) or not all(
        isinstance(k, str) and k.strip() and v in {"dev", "test"} for k, v in sample_to_split.items()
    ):
        raise ValueError("sample_to_split must map non-empty sample_ids to 'dev' or 'test'")

    raw_strata = raw.get("strata_summary")
    if raw_strata is None:
        if "strata_summary" in raw:
            raise ValueError("strata_summary must be a JSON object when present")
        parsed_strata: dict[str, dict[str, int]] = {}
    else:
        if not isinstance(raw_strata, dict) or not all(
            isinstance(k, str) and isinstance(v, Mapping) for k, v in raw_strata.items()
        ):
            raise ValueError("strata_summary must map stratum keys to objects")
        parsed_strata = {k: dict(v) for k, v in raw_strata.items()}

    return SplitAssignment(
        schema_version=str(raw.get("schema_version", SPLITS_SCHEMA_VERSION)),
        seed=seed,
        dev_ratio=float(dev_ratio),
        group_to_split=dict(group_to_split),
        sample_to_split=dict(sample_to_split),
        dev_group_ids=dev_ids,
        test_group_ids=test_ids,
        strata_summary=parsed_strata,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Path to HallusionBench.json")
    parser.add_argument("--output", type=Path, required=True, help="Output path for splits JSON")
    parser.add_argument("--dev-ratio", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    try:
        guard_distinct_paths([args.dataset], [args.output])
        adapter = HallusionBenchDatasetAdapter()
        loaded = adapter.load_dataset(args.dataset, require_images=False)
        assignment = build_group_splits(loaded.samples, dev_ratio=args.dev_ratio, seed=args.seed)
        save_splits_json(assignment, args.output)
    except (OSError, ValueError, DatasetAdapterError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
