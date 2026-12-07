"""Group-aware dataset splitting (prompt_dev / evaluation) with manifest versioning."""

from __future__ import annotations

from collections import Counter, defaultdict
import random
from pathlib import Path
from typing import Any

from .config import VALID_LABELS, read_json, utc_now_iso, write_json, write_jsonl


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def assign_split_groups(
    records: list[dict[str, Any]],
    include_near_duplicates: bool = True,
) -> dict[str, list[int]]:
    """Build connected components across group_id, image_identity_key, image_id, sha256, and near-dups."""
    uf = _UnionFind(len(records))
    buckets: dict[str, list[int]] = defaultdict(list)

    for idx, rec in enumerate(records):
        if rec.get("group_id"):
            buckets[f"group::{rec['group_id']}"].append(idx)
        if rec.get("image_identity_key"):
            buckets[f"imgkey::{rec['image_identity_key']}"].append(idx)
        if rec.get("image_sha256"):
            buckets[f"sha::{rec['image_sha256']}"].append(idx)
        if rec.get("resolved_image_path"):
            buckets[f"path::{rec['resolved_image_path']}"].append(idx)
        if rec.get("image_id"):
            buckets[f"imgid::{rec.get('dataset_id', 'unknown')}::{rec['image_id']}"].append(idx)
        if include_near_duplicates and rec.get("duplicate_cluster_id"):
            buckets[f"cluster::{rec['duplicate_cluster_id']}"].append(idx)

    for indices in buckets.values():
        first = indices[0]
        for other in indices[1:]:
            uf.union(first, other)

    components: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(records)):
        components[uf.find(idx)].append(idx)

    group_map: dict[str, list[int]] = {}
    for comp_num, (_, idxs) in enumerate(sorted(components.items(), key=lambda item: records[item[1][0]]["record_uid"]), start=1):
        sgid = f"sg-{comp_num:05d}"
        group_map[sgid] = idxs
        for i in idxs:
            records[i]["split_group_id"] = sgid
    return group_map


def analyze_split_readiness(records: list[dict[str, Any]], require_approved: bool = True) -> dict[str, Any]:
    """Assess sample counts, group counts, label balance, and dataset coverage prior to splitting."""
    eligible_pool = [
        rec
        for rec in records
        if rec.get("eligible_for_annotation")
        and rec.get("label") in VALID_LABELS
        and (not require_approved or rec.get("review_status") == "APPROVED")
    ]
    unverified_images = [
        rec["record_uid"]
        for rec in eligible_pool
        if rec.get("image_verification_status") not in {"verified", "not_applicable"}
    ]
    label_counts = Counter(rec["label"] for rec in eligible_pool)
    dataset_counts = Counter(rec["dataset_id"] for rec in eligible_pool)
    groups = {rec.get("split_group_id") or rec["record_uid"] for rec in eligible_pool}

    warnings: list[str] = []
    if len(eligible_pool) < 10:
        warnings.append("very_small_sample_count (<10)")
    if len(groups) < 4:
        warnings.append("very_few_independent_groups (<4)")
    for lbl in VALID_LABELS:
        if label_counts[lbl] == 0:
            warnings.append(f"missing_label_in_pool:{lbl}")
        elif label_counts[lbl] < 3:
            warnings.append(f"low_count_for_label:{lbl} ({label_counts[lbl]})")

    recommended_eval_ratio = 0.5 if len(groups) < 30 else 0.4
    rationale = (
        "Small group count (<30): 50/50 preserves enough approved groups in evaluation for reliable error counts."
        if len(groups) < 30
        else "Moderate/large group count (>=30): 60% prompt_dev / 40% evaluation balances prompt iteration and held-out testing."
    )

    return {
        "total_inventory": len(records),
        "eligible_for_split": len(eligible_pool),
        "independent_groups": len(groups),
        "label_distribution": dict(sorted(label_counts.items())),
        "dataset_distribution": dict(sorted(dataset_counts.items())),
        "unverified_image_count": len(unverified_images),
        "recommended_eval_ratio": recommended_eval_ratio,
        "recommendation_rationale": rationale,
        "warnings": warnings,
    }


def split_dataset(
    records: list[dict[str, Any]],
    output_dir: Path,
    eval_ratio: float = 0.4,
    seed: int = 42,
    split_version: str = "v1.0",
    split_reason: str = "Group-aware stratified split by image/group_id to prevent data leakage",
    require_approved: bool = True,
    existing_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Split records into prompt_dev and evaluation without splitting any image/group across sets."""
    if not 0.0 < eval_ratio < 1.0:
        raise ValueError("eval_ratio must be strictly between 0 and 1")

    assign_split_groups(records)
    readiness = analyze_split_readiness(records, require_approved=require_approved)

    # Load frozen assignments from prior split_manifest so new sources never silently mutate old evaluation
    locked_group_splits: dict[str, str] = {}
    locked_uid_splits: dict[str, str] = {}
    if existing_manifest_path and Path(existing_manifest_path).is_file():
        old_manifest = read_json(Path(existing_manifest_path))
        for uid, sp in (old_manifest.get("record_splits") or {}).items():
            locked_uid_splits[uid] = sp
        for rec in records:
            if rec["record_uid"] in locked_uid_splits and rec.get("split_group_id"):
                locked_group_splits[rec["split_group_id"]] = locked_uid_splits[rec["record_uid"]]

    # Reset current split fields on non-locked records
    pool: list[dict[str, Any]] = []
    for rec in records:
        rec["split"] = None
        rec["split_version"] = None
        rec["split_reason"] = None
        if not rec.get("eligible_for_annotation"):
            continue
        if rec.get("label") not in VALID_LABELS:
            continue
        if require_approved and rec.get("review_status") != "APPROVED":
            continue
        pool.append(rec)

    if not pool:
        raise ValueError(
            "No eligible records available for splitting. "
            "Ensure samples are annotated and APPROVED (or pass draft mode for dry-run)."
        )

    groups_dict: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in pool:
        groups_dict[rec["split_group_id"]].append(rec)

    # Check if any group already spans both splits in locked assignments (would indicate conflict)
    for sgid, grp_recs in groups_dict.items():
        prior_splits = {locked_uid_splits[r["record_uid"]] for r in grp_recs if r["record_uid"] in locked_uid_splits}
        if len(prior_splits) > 1:
            raise ValueError(f"Existing split conflict within group {sgid}: {sorted(prior_splits)}")
        if len(prior_splits) == 1:
            locked_group_splits[sgid] = next(iter(prior_splits))

    rng = random.Random(seed)
    unlocked_groups = [sgid for sgid in sorted(groups_dict) if sgid not in locked_group_splits]
    # Sort by dominant label & dataset for stratified allocation across unlocked groups
    def _group_strata(sgid: str) -> tuple[str, str]:
        grp = groups_dict[sgid]
        lbl = Counter(r["label"] for r in grp).most_common(1)[0][0]
        ds = Counter(r["dataset_id"] for r in grp).most_common(1)[0][0]
        return ds, lbl

    by_strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for sgid in unlocked_groups:
        by_strata[_group_strata(sgid)].append(sgid)

    assigned_groups: dict[str, str] = dict(locked_group_splits)
    total_target_eval = max(1, round(len(pool) * eval_ratio)) if len(groups_dict) > 1 else 0
    current_eval_samples = sum(len(groups_dict[g]) for g, s in assigned_groups.items() if s == "evaluation" and g in groups_dict)

    # Allocate stratified groups deterministically
    ordered_strata_groups: list[str] = []
    for strata_key in sorted(by_strata):
        sgids = list(by_strata[strata_key])
        rng.shuffle(sgids)
        # Ensure at least 1 group goes to evaluation when strata has >=2 groups
        if len(sgids) >= 2:
            n_eval_strata = max(1, round(len(sgids) * eval_ratio))
            if n_eval_strata >= len(sgids):
                n_eval_strata = len(sgids) - 1
            for g in sgids[:n_eval_strata]:
                assigned_groups[g] = "evaluation"
                current_eval_samples += len(groups_dict[g])
            for g in sgids[n_eval_strata:]:
                assigned_groups[g] = "prompt_dev"
        else:
            ordered_strata_groups.extend(sgids)

    # Assign remaining singleton strata groups based on remaining eval quota
    rng.shuffle(ordered_strata_groups)
    for sgid in ordered_strata_groups:
        if current_eval_samples < total_target_eval and len(groups_dict) > 1:
            assigned_groups[sgid] = "evaluation"
            current_eval_samples += len(groups_dict[sgid])
        else:
            assigned_groups[sgid] = "prompt_dev"

    prompt_dev_records: list[dict[str, Any]] = []
    evaluation_records: list[dict[str, Any]] = []
    record_splits: dict[str, str] = {}

    for sgid, grp_recs in sorted(groups_dict.items()):
        split_name = assigned_groups[sgid]
        is_locked = sgid in locked_group_splits
        reason_text = f"{split_reason} ({'preserved_from_prior_manifest' if is_locked else 'new_assignment'})"
        for rec in grp_recs:
            rec["split"] = split_name
            rec["split_version"] = split_version
            rec["split_reason"] = reason_text
            record_splits[rec["record_uid"]] = split_name
            if split_name == "prompt_dev":
                prompt_dev_records.append(rec)
            else:
                evaluation_records.append(rec)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt_dev_path = write_jsonl(out_dir / "prompt_dev.jsonl", prompt_dev_records)
    evaluation_path = write_jsonl(out_dir / "evaluation.jsonl", evaluation_records)

    manifest = {
        "schema_version": "1.0",
        "split_version": split_version,
        "split_mode": "official_approved" if require_approved else "draft_unapproved",
        "created_at": utc_now_iso(),
        "seed": seed,
        "eval_ratio_requested": eval_ratio,
        "split_reason": split_reason,
        "grouping_keys": ["group_id", "image_identity_key", "image_sha256", "resolved_image_path", "image_id", "duplicate_cluster_id"],
        "readiness_assessment": readiness,
        "counts": {
            "total_split_samples": len(pool),
            "prompt_dev": len(prompt_dev_records),
            "evaluation": len(evaluation_records),
            "prompt_dev_groups": len({r["split_group_id"] for r in prompt_dev_records}),
            "evaluation_groups": len({r["split_group_id"] for r in evaluation_records}),
        },
        "group_mapping": {sgid: assigned_groups[sgid] for sgid in sorted(groups_dict)},
        "record_splits": record_splits,
        "outputs": {
            "prompt_dev": str(prompt_dev_path),
            "evaluation": str(evaluation_path),
        },
    }
    manifest_path = write_json(out_dir / "split_manifest.json", manifest)
    manifest["manifest_path"] = str(manifest_path)
    return manifest
