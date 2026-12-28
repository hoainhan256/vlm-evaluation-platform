"""Offline, blind review and held-out scoring. Never imported by the detector."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from d03.mmhal_v3 import METHOD

FIELDS = ["run_id", "sample_id", "image_ref", "split", "question", "response",
          "reviewer_a", "reviewer_b", "adjudicated", "types", "evidence"]


def export(bundles, target):
    with target.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for bundle in bundles:
            for s in bundle["samples"]:
                if s["status"] != "completed":
                    continue
                identity = s["metadata"].get("image_id") or s["metadata"].get("image_sha256")
                if not identity:
                    raise ValueError("Missing stable image ID")
                split = "dev" if int(hashlib.sha256(str(identity).encode()).hexdigest(), 16) % 5 == 0 else "test"
                writer.writerow(dict(run_id=bundle["run_id"], split=split,
                                     **{k: s[k] for k in ("sample_id", "image_ref", "question", "response")}))


def ratio(a, b):
    return a / b if b else None


def report(labels, predictions):
    n = len(labels)
    a, b = (Counter(row[k] for row in labels) for k in ("reviewer_a", "reviewer_b"))
    expected = sum(a[k] * b[k] for k in a)
    agree = sum(row["reviewer_a"] == row["reviewer_b"] for row in labels)
    counts = Counter(dict.fromkeys(["TP", "TN", "FP", "FN", "uncertain", "technical", "unreviewable"], 0))
    positives = 0
    for row, prediction in zip(labels, predictions, strict=True):
        gold = row["adjudicated"]
        if gold == "uncertain":
            counts["unreviewable"] += 1
            continue
        positives += gold == "yes"
        if prediction in ("uncertain", "technical"):
            counts[prediction] += 1
        else:
            counts[("T" if prediction == gold else "F") + ("P" if prediction == "yes" else "N")] += 1
    return dict(counts, kappa=ratio(n * agree - expected, n*n - expected),
                precision=ratio(counts["TP"], counts["TP"] + counts["FP"]),
                recall_all=ratio(counts["TP"], positives),
                coverage=ratio(sum(counts[k] for k in ("TP", "TN", "FP", "FN")), n-counts["unreviewable"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["export", "score"])
    parser.add_argument("csv", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    runs = [json.loads((d/"run-bundle.json").read_bytes()) for d in args.runs]
    if len({b["run_id"] for b in runs}) != len(runs) or any(
            b["dataset"]["id"].lower() not in {"mmhal", "shengcao1006/mmhal-bench"} for b in runs):
        raise ValueError("Expected distinct MMHal runs")
    if args.mode == "export":
        return export(runs, args.csv)
    samples, predictions = {}, {}
    for d, bundle in zip(args.runs, runs):
        saved = json.loads((d/f"d04-{METHOD}.json").read_bytes())
        if saved["detector_id"] != METHOD:
            raise ValueError("Wrong detector")
        for s in bundle["samples"]:
            if s["status"] == "completed":
                samples[bundle["run_id"], s["sample_id"]] = s
        for r in saved["rows"]:
            verdicts = {f["verdict"] for f in r["findings"]}
            predictions[bundle["run_id"], r["sample_id"]] = (
                "technical" if r["error"] else "yes" if "contradicted" in verdicts
                else "no" if verdicts == {"supported"} else "uncertain")
    with args.csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    seen, splits = set(), {}
    for row in rows:
        key = row["run_id"], row["sample_id"]
        sample = samples[key]
        if key in seen or any(row[k] != sample[k] for k in ("question", "response", "image_ref")):
            raise ValueError(f"Duplicate or changed input: {key}")
        seen.add(key)
        image = sample["metadata"].get("image_id") or sample["metadata"].get("image_sha256")
        if not image or row["split"] not in ("dev", "test") or splits.setdefault(image, row["split"]) != row["split"]:
            raise ValueError(f"Invalid image split: {key}")
        if any(row[k] not in ("yes", "no", "uncertain") for k in ("reviewer_a", "reviewer_b", "adjudicated")):
            raise ValueError(f"Incomplete human review: {key}")
    if seen != samples.keys() or seen != predictions.keys():
        raise ValueError("Review and detector must cover identical samples")
    for split in ("dev", "test"):
        subset = [r for r in rows if r["split"] == split]
        print(split, json.dumps(report(subset, [predictions[r["run_id"], r["sample_id"]] for r in subset])))


if __name__ == "__main__":
    main()
