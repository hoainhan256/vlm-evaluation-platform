"""Data leakage audit across prompt_dev and evaluation splits."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import utc_now_iso, write_json
from .image_identity import dhash_distance


def detect_leakage(
    prompt_dev: list[dict[str, Any]],
    evaluation: list[dict[str, Any]],
    near_duplicate_threshold: int = 4,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Audit prompt_dev vs evaluation for shared images, groups, paths, or near-duplicates."""
    checks = (
        ("group_id", lambda r: r.get("group_id")),
        ("split_group_id", lambda r: r.get("split_group_id")),
        ("image_identity_key", lambda r: r.get("image_identity_key")),
        ("image_sha256", lambda r: r.get("image_sha256")),
        ("resolved_image_path", lambda r: r.get("resolved_image_path")),
        ("image_id", lambda r: f"{r.get('dataset_id', 'unknown')}::{r['image_id']}" if r.get("image_id") else None),
    )

    leaks_by_dimension: dict[str, list[dict[str, Any]]] = {}
    for dim_name, extractor in checks:
        dev_map: dict[str, list[str]] = defaultdict(list)
        eval_map: dict[str, list[str]] = defaultdict(list)
        for rec in prompt_dev:
            val = extractor(rec)
            if val:
                dev_map[str(val)].append(rec["record_uid"])
        for rec in evaluation:
            val = extractor(rec)
            if val:
                eval_map[str(val)].append(rec["record_uid"])

        overlap = sorted(set(dev_map) & set(eval_map))
        leaks_by_dimension[dim_name] = [
            {
                "key": key,
                "prompt_dev_uids": dev_map[key],
                "evaluation_uids": eval_map[key],
            }
            for key in overlap
        ]

    # Cross-split near-duplicate dHash check
    near_dups: list[dict[str, Any]] = []
    for d_rec in prompt_dev:
        dh_a = d_rec.get("image_dhash")
        if not dh_a:
            continue
        for e_rec in evaluation:
            dh_b = e_rec.get("image_dhash")
            if not dh_b:
                continue
            dist = dhash_distance(dh_a, dh_b)
            if dist <= near_duplicate_threshold:
                near_dups.append(
                    {
                        "prompt_dev_uid": d_rec["record_uid"],
                        "evaluation_uid": e_rec["record_uid"],
                        "hamming_distance": dist,
                    }
                )

    unverified_identity = [
        rec["record_uid"]
        for rec in (prompt_dev + evaluation)
        if rec.get("image_verification_status") not in {"verified", "not_applicable"}
        or (rec.get("image_verification_status") == "verified" and not rec.get("image_identity_key"))
    ]

    total_leaks = sum(len(v) for v in leaks_by_dimension.values()) + len(near_dups)
    report = {
        "schema_version": "1.0",
        "generated_at": utc_now_iso(),
        "passed": total_leaks == 0 and len(unverified_identity) == 0,
        "prompt_dev_count": len(prompt_dev),
        "evaluation_count": len(evaluation),
        "total_leakage_findings": total_leaks,
        "leaks_by_dimension": leaks_by_dimension,
        "near_duplicate_cross_split": near_dups,
        "unverified_image_identity_uids": unverified_identity,
    }
    if output_path is not None:
        write_json(output_path, report)
    return report
