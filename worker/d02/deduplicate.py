"""Duplicate and cross-source image relationship detection (without deleting shared-image samples)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from .image_identity import dhash_distance


def detect_duplicates(
    records: list[dict[str, Any]],
    near_duplicate_threshold: int = 4,
) -> dict[str, Any]:
    """Detect exact duplicates, cross-model/dataset shared images, and near duplicates.

    Important: Never deletes records sharing an image; attaches flags and returns review clusters.
    """
    uid_groups: dict[str, list[int]] = defaultdict(list)
    sha_groups: dict[str, list[int]] = defaultdict(list)
    image_id_groups: dict[str, list[int]] = defaultdict(list)
    group_id_groups: dict[str, list[int]] = defaultdict(list)

    for idx, rec in enumerate(records):
        rec["duplicate_flags"] = []
        rec["duplicate_cluster_id"] = None
        uid_groups[rec["record_uid"]].append(idx)
        if rec.get("image_sha256"):
            sha_groups[rec["image_sha256"]].append(idx)
        if rec.get("image_id"):
            image_id_groups[f"{rec.get('dataset_id', 'unknown')}::{rec['image_id']}"].append(idx)
        if rec.get("group_id"):
            group_id_groups[str(rec["group_id"])].append(idx)

    clusters: list[dict[str, Any]] = []
    cluster_counter = 0

    def _add_flag(indices: list[int], flag: str) -> None:
        for i in indices:
            if flag not in records[i]["duplicate_flags"]:
                records[i]["duplicate_flags"].append(flag)

    # 1. Exact duplicate run_id + sample_id
    exact_duplicate_uids: list[str] = []
    for uid, indices in sorted(uid_groups.items()):
        if len(indices) > 1:
            exact_duplicate_uids.append(uid)
            _add_flag(indices, "exact_duplicate")
            for i in indices:
                if "duplicate_run_sample_id" not in records[i]["validation_errors"]:
                    records[i]["validation_errors"].append("duplicate_run_sample_id")
            cluster_counter += 1
            cid = f"dup-{cluster_counter:04d}"
            for i in indices:
                records[i]["duplicate_cluster_id"] = cid
            clusters.append({"cluster_id": cid, "type": "exact_duplicate", "key": uid, "record_uids": [uid] * len(indices)})

    # 2. Same verified image bytes (SHA-256) across samples, models, datasets, questions, or runs
    for sha, indices in sorted(sha_groups.items()):
        if len(indices) <= 1:
            continue
        models = {records[i].get("model_id") for i in indices}
        datasets = {records[i].get("dataset_id") for i in indices}
        samples = {records[i].get("sample_id") for i in indices}
        questions = {records[i].get("question") for i in indices}
        runs = {records[i].get("run_id") for i in indices}

        flags_here: list[str] = []
        if len(samples) > 1:
            flags_here.append("same_image_different_sample")
        if len(models) > 1:
            flags_here.append("same_image_different_model")
        if len(datasets) > 1:
            flags_here.append("same_image_different_dataset")
        if len(questions) > 1:
            flags_here.append("same_image_different_question")
        if len(runs) > 1 and len(models) == 1:
            flags_here.append("same_image_different_run")
        if not flags_here:
            flags_here.append("same_image_exact_content")

        for flag in flags_here:
            _add_flag(indices, flag)

        cluster_counter += 1
        cid = f"img-{cluster_counter:04d}"
        for i in indices:
            if records[i]["duplicate_cluster_id"] is None:
                records[i]["duplicate_cluster_id"] = cid
        clusters.append(
            {
                "cluster_id": cid,
                "type": "shared_image_sha256",
                "sha256": sha,
                "flags": flags_here,
                "record_uids": [records[i]["record_uid"] for i in indices],
            }
        )

    # 3. Same dataset image_id or group_id
    for key, indices in sorted(image_id_groups.items()):
        if len(indices) > 1:
            _add_flag(indices, "related_image_group")
            models = {records[i].get("model_id") for i in indices}
            datasets = {records[i].get("dataset_id") for i in indices}
            questions = {records[i].get("question") for i in indices}
            if len(models) > 1:
                _add_flag(indices, "same_image_different_model")
            if len(datasets) > 1:
                _add_flag(indices, "same_image_different_dataset")
            if len(questions) > 1:
                _add_flag(indices, "same_image_different_question")

    for gid, indices in sorted(group_id_groups.items()):
        if len(indices) > 1:
            _add_flag(indices, "related_image_group")

    # 4. Near-duplicate perceptual dHash (only across distinct SHA-256 files)
    dhash_items: list[tuple[int, str, str]] = [
        (idx, rec["image_dhash"], rec.get("image_sha256") or "")
        for idx, rec in enumerate(records)
        if rec.get("image_dhash")
    ]
    near_pairs: list[dict[str, Any]] = []
    for pos_a in range(len(dhash_items)):
        idx_a, hash_a, sha_a = dhash_items[pos_a]
        for pos_b in range(pos_a + 1, len(dhash_items)):
            idx_b, hash_b, sha_b = dhash_items[pos_b]
            if sha_a and sha_a == sha_b:
                continue
            dist = dhash_distance(hash_a, hash_b)
            if dist <= near_duplicate_threshold:
                _add_flag([idx_a, idx_b], "near_duplicate")
                cid_a = records[idx_a].get("duplicate_cluster_id")
                cid_b = records[idx_b].get("duplicate_cluster_id")
                if cid_a or cid_b:
                    shared_cid = cid_a or cid_b
                else:
                    cluster_counter += 1
                    shared_cid = f"near-{cluster_counter:04d}"
                records[idx_a]["duplicate_cluster_id"] = shared_cid
                records[idx_b]["duplicate_cluster_id"] = shared_cid
                near_pairs.append(
                    {
                        "record_uid_a": records[idx_a]["record_uid"],
                        "record_uid_b": records[idx_b]["record_uid"],
                        "hamming_distance": dist,
                        "cluster_id": shared_cid,
                    }
                )

    flag_counts: dict[str, int] = defaultdict(int)
    for rec in records:
        for flag in rec["duplicate_flags"]:
            flag_counts[flag] += 1

    return {
        "total_records": len(records),
        "exact_duplicate_uids": exact_duplicate_uids,
        "flag_counts": dict(sorted(flag_counts.items())),
        "clusters": clusters,
        "near_duplicate_pairs": near_pairs,
    }
