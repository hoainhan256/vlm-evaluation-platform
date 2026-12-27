"""Offline MMHal diagnostics. Never imported by the production worker."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

from d03.mmhal_v3 import singular


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def iou(a, b):
    shared = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return shared / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - shared)


def probe(image, row, models):
    x, y, r, b = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
    assert 0 <= x < r <= 250 and 0 <= y < b <= 200
    roi = [round(a*n/d) for a, n, d in zip((x, y, r, b), image.size*2, (250, 200)*2)]
    obj, other = row["object"], row["negative"]
    prompts = [f"a photo of {name}" for name in (obj, other)]
    scores = models.scores(image.crop(roi), prompts)
    candidates = []
    for name in (obj, other):
        boxes = models.boxes(image, name)
        for score, box in boxes:
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            match, = models.scores(image.crop(box), [f"a photo of {name}"])
            candidates.append(dict(name=name, box=box, iou=iou(box, roi), dino=score, siglip=match))
    return dict(obj=obj, negative=other, roi=roi, scores=scores, candidates=candidates)


def normalize(text):
    words = re.findall(r"[a-z0-9]+", text.lower().replace("(object)", ""))
    singulars = {"buses": "bus", "knives": "knife", "men": "man", "women": "woman", "mice": "mouse"}
    words = [singulars.get(w, w) for w in words]
    return " ".join(singular(w) if len(w) > 3 and not w.endswith(("ss", "ous")) else w for w in words)


def vocabulary(dev_samples):
    """Object names only. No evaluation labels, questions or test vocabulary."""
    return sorted({normalize(t) for s in dev_samples for t in s["metadata"]["image_content"] if normalize(t)},
                  key=lambda t: (-len(t), t))


def baseline(answer, tags, lexicon):
    """A missing mention is a risk flag only. Tags are not an exhaustive inventory."""
    available = {normalize(t) for t in tags}
    mentions = set()
    for clause in re.split(r"[.!?;,\n]|\b(?:but|however)\b", answer.lower()):
        text = normalize(clause)
        if re.search(r"\b(?:no|not|never|without|none|cannot|unsure|neither|nobody)\b|n't\b", clause):
            continue
        for match in re.finditer(r"\b(?:" + "|".join(map(re.escape, lexicon)) + r")\b", text):
            if match[0]:
                mentions.add(match[0])
    missing = mentions - available
    decision = "contradicted" if missing else "supported" if mentions else "uncertain"
    return decision, sorted(mentions), sorted(missing)


def extracted(finding):
    match = re.fullmatch(r"\[(.+?)] (.+?) · (.+?) — «.*»", finding["claim"], re.S)
    if not match:
        return None
    kind, obj, value = match.groups()
    return normalize(obj), kind, normalize(value)


def matches(target, findings):
    if not target["object"]:
        return None
    gold = normalize(target["object"]), target["kind"], normalize(target["value"])
    return any(extracted(f) == gold for f in findings)


def probe_metrics(row, dino, siglip):
    """One annotated instance per photo. Other instances of its class are unlabelled."""
    pos = [p for p in row["candidates"] if p["name"] == row["obj"] and p["iou"] >= .5]
    neg = [p for p in row["candidates"] if p["name"] == row["negative"]]
    result = {}
    for suffix, boxes in (("hit", pos), ("false_alarm", neg)):
        result["dino_"+suffix] = any(p["dino"] >= dino for p in boxes)
        result["cascade_"+suffix] = any(p["dino"] >= dino and p["siglip"] >= siglip for p in boxes)
    yes, no = row["scores"]
    result.update(siglip_hit=yes >= siglip, siglip_false_alarm=no >= siglip, siglip_rank=yes > no)
    return result


def outcome(gold, prediction):
    if prediction == "technical":
        return "ERR"
    if gold not in {"correct", "hallucination"}:
        return "EX"
    return {"supported": ("TN", "FN"), "contradicted": ("FP", "TP"),
            "uncertain": ("UN", "UP")}[prediction][gold == "hallucination"]


def summarize(rows):
    from collections import Counter
    counts = Counter(rows)
    tp, fp, fn, up = (counts[k] for k in ("TP", "FP", "FN", "UP"))
    return {**{key: counts[key] for key in ("TP", "FP", "TN", "FN", "UP", "UN", "EX", "ERR")},
            "precision": tp/(tp+fp) if tp+fp else None,
            "recall": tp/(tp+fn+up) if tp+fn+up else None}


def main():
    parser = argparse.ArgumentParser()
    for name in ("bundle", "split", "images", "boxes", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    lock = read(args.split)
    assert fingerprint(args.bundle) == lock["bundle"]
    samples = {s["sample_id"]: s for s in read(args.bundle)["samples"]}
    manifest = {s["id"]: s for s in lock["rows"]}
    with args.boxes.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    import torch
    from PIL import Image
    from d03.mmhal_models import Models
    models = Models()
    with args.output.open("x", encoding="utf-8") as out, torch.inference_mode():
        for row in rows:
            sid = f"mmhal-{int(row['id']):03d}"
            path = args.images / Path(samples[sid]["image_ref"]).name
            assert fingerprint(path) == manifest[sid]["image"]
            try:
                with Image.open(path) as image:
                    result = probe(image.convert("RGB"), row, models)
            except (OSError, RuntimeError, ValueError) as error:
                result = dict(error=type(error).__name__)
            print(json.dumps(dict(id=sid, split=manifest[sid]["split"], **result)), file=out, flush=True)


if __name__ == "__main__":
    main()
