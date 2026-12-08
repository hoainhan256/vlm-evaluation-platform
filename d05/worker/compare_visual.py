"""Build a paired comparison on the exact same reviewed samples and detector model."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def compare_paired(before: dict, after: dict) -> dict:
    identity = ("ground_truth_sha256", "dataset_revision", "detector_model_id", "detector_model_revision")
    a, b = before["experiment"], after["experiment"]
    if not a.get("ground_truth_sha256") or any(a.get(key) != b.get(key) for key in identity):
        raise ValueError("Hai lần chạy phải dùng cùng nhãn, snapshot và checkpoint.")
    earlier = {row["record_uid"]: row for row in before["per_sample_rows"]}
    later = {row["record_uid"]: row for row in after["per_sample_rows"]}
    if (len(earlier) != len(before["per_sample_rows"]) or len(later) != len(after["per_sample_rows"])
            or earlier.keys() != later.keys()):
        raise ValueError("Hai lần chạy không có cùng tập record_uid duy nhất.")
    for uid, row in later.items():
        if any(row[key] != earlier[uid][key] for key in ("run_id", "sample_id", "question", "response", "reference", "gt_label")):
            raise ValueError(f"Mẫu {uid} đã thay đổi đầu vào hoặc nhãn.")
    return {
        "baseline_experiment_id": a["experiment_id"],
        "ground_truth_sha256": a["ground_truth_sha256"],
        "after": after,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = compare_paired(json.loads(args.before.read_bytes()), json.loads(args.after.read_bytes()))
    with TemporaryDirectory(dir=args.output.parent) as directory:
        temporary = Path(directory) / "comparison.json"
        temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        temporary.replace(args.output)
