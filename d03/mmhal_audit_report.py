"""Join saved MMHal runs and offline module probes without exposing labels to inference."""
import argparse
import csv
import json
from pathlib import Path

from d03.mmhal_audit import (baseline, fingerprint, matches, outcome, probe_metrics,
                             read, summarize, vocabulary)


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def keyed(rows, key):
    result = {key(row): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate sample ID")
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("experiment", "run", "review", "audit"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    folder, dest = args.experiment, args.audit
    lock = read(folder/"split.json")
    bundle = args.run/"run-bundle.json"
    if fingerprint(bundle) != lock["bundle"] or fingerprint(args.review) != lock["review"]:
        raise ValueError("Source files changed")
    run = read(bundle)
    review = keyed([r for r in records(args.review) if r["model_id"] == run["model"]["id"]], lambda r: r["sample_id"])
    samples = keyed(run["samples"], lambda s: s["sample_id"])
    parts = keyed(lock["rows"], lambda r: r["id"])
    if not samples.keys() == parts.keys() == review.keys():
        raise ValueError("Sample IDs differ")
    if len({r["image"] for r in parts.values()}) != len(parts):
        raise ValueError("Check repeated images before running the audit")
    lexicon = vocabulary([samples[k] for k in parts if parts[k]["split"] == "dev"])
    (dest/"lexicon.json").write_text(json.dumps(lexicon, indent=2), encoding="utf-8")
    findings = keyed(jsonl(folder/"dev-check.jsonl"), lambda r: r["id"])
    test = keyed(read(args.run/"d04-mmhal-grounded-v3.json")["rows"], lambda r: r["sample_id"])
    if any(set(rows) != {k for k, p in parts.items() if p["split"] == split}
           for split, rows in (("dev", findings), ("test", test))):
        raise ValueError("Wrong split")
    findings.update(test)
    targets = keyed(records(dest/"targets.csv"), lambda r: f"mmhal-{int(r['id']):03d}")
    probes = keyed(jsonl(dest/"filtered.jsonl"), lambda r: r["id"])
    if probes.keys() != targets.keys() or not probes.keys() <= parts.keys():
        raise ValueError("Wrong probe sample IDs")
    results = []
    for sid, s in samples.items():
        ref = review[sid]
        if (ref["question"] != s["question"] or ref["model_answer"] != s["response"]
                or ref["image_file"] != Path(s["image_ref"]).name):
            raise ValueError(f"Inputs differ at {sid}")
        tags = s["metadata"]["image_content"]
        pred, mentions, missing = baseline(s["response"], tags, lexicon)
        fs = findings[sid]["findings"]
        v3 = "technical" if findings[sid].get("error") else next(
            v for v in ("contradicted", "uncertain", "supported") if any(f["verdict"] == v for f in fs))
        gold = ref["review_label"]
        target = targets.get(sid)
        hit = matches(target, fs) if target else None
        results.append(dict(id=sid, split=parts[sid]["split"], category=parts[sid]["category"], review=gold,
                            baseline=pred, baseline_result=outcome(gold, pred), v3=v3, v3_result=outcome(gold, v3),
                            question=s["question"], response=s["response"], image_content=", ".join(tags),
                            mentions=", ".join(mentions), absent_tags=", ".join(missing),
                            target=" | ".join(target[k] for k in ("object", "kind", "value")) if hit is not None else "",
                            exact_match=hit, claims="\n".join(f["claim"] for f in fs), evidence=ref["review_evidence"]))
    write(dest/"cases.csv", results)
    summary, grid, details = {}, [], []
    for split in ("dev", "test"):
        subset = [r for r in results if r["split"] == split]
        sample = [p for sid, p in probes.items() if parts[sid]["split"] == split]
        valid = [p for p in sample if not p.get("error")]
        info = summary[split] = {"n": len(subset), "probes": len(valid), "technical": len(sample)-len(valid)}
        for name in ("baseline", "v3"):
            info[name] = summarize([r[name+"_result"] for r in subset])
            info[name]["uncertain"] = sum(r[name] == "uncertain" for r in subset)
        info["targets"] = sum(r["exact_match"] is not None for r in subset)
        info["matched"] = sum(r["exact_match"] is True for r in subset)
        for d in (.20, .35, .50):
            for t in (.1, .3, .5):
                rows = [probe_metrics(p, d, t) for p in valid]
                if rows:
                    grid.append(dict(split=split, dino=d, siglip=t, n=len(rows),
                                     **{k: sum(r[k] for r in rows) for k in rows[0]}))
                if (d, t) == (.35, .5):
                    for p, row in zip(valid, rows):
                        details.append(dict(id=p["id"], split=split, obj=p["obj"], negative=p["negative"],
                                            roi=p["roi"], v3_hit=p["v3_hit"], v3_false_alarm=p["v3_false_alarm"],
                                            score_positive=p["scores"][0],
                                            score_negative=p["scores"][1], **row))
    if grid:
        write(dest/"thresholds.csv", grid)
        write(dest/"regions.csv", details)
    (dest/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
