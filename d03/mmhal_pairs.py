"""Development-only paired visual test. No reference inputs in the production detector."""
import argparse
import csv
import json
from pathlib import Path

from d03.mmhal_audit import fingerprint, read


def views(image, boxes):
    yield "full", image
    for threshold in (.20, .35, .50):
        selected = [b for score, b in boxes if score >= threshold]
        if not selected:
            continue
        x = min(b[0] for b in selected)
        y = min(b[1] for b in selected)
        r = max(b[2] for b in selected)
        b = max(b[3] for b in selected)
        dx, dy = (r-x)*.15, (b-y)*.15
        if dx > 0 and dy > 0:
            yield f"{threshold:.2f}", image.crop((max(0,x-dx), max(0,y-dy),
                                                 min(image.width,r+dx), min(image.height,b+dy)))


def evaluate(image, row, boxes, scorer):
    prompts = [prefix + row[key] for prefix in ("", "a photo showing ", "in this picture: ")
               for key in ("yes", "no")]
    results = {}
    for name, crop in views(image, boxes):
        logits = scorer(crop, prompts)
        margins = [a-b for a,b in zip(logits[::2], logits[1::2])]
        results[name] = dict(margins=margins, correct=sum(margins)>0)
    return results


def main():
    parser = argparse.ArgumentParser()
    for key in ("bundle", "split", "images", "pairs", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    split = read(args.split)
    if fingerprint(args.bundle) != split["bundle"]:
        raise ValueError("Inputs changed")
    dev = {r["id"]: r["image"] for r in split["rows"] if r["split"] == "dev"}
    samples = {r["sample_id"]: r for r in read(args.bundle)["samples"]}
    with args.pairs.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [f"mmhal-{int(row['id']):03}" for row in rows]
    if len(ids) != len(set(ids)) or set(ids) - dev.keys():
        raise ValueError("Need unique development images")
    import torch
    from PIL import Image
    from d03.mmhal_models import Models
    model = Models()
    del model.lm

    def score(image, prompts):
        inputs = model.clip_processor(images=image, text=prompts, padding="max_length",
                                      truncation=True, return_tensors="pt").to(model.device)
        return model.clip(**inputs).logits_per_image[0].tolist()

    with args.output.open("x", encoding="utf-8") as f, torch.inference_mode():
        for sid, row in zip(ids, rows):
            path = args.images / Path(samples[sid]["image_ref"]).name
            if fingerprint(path) != dev[sid]:
                raise ValueError("Image mismatch")
            with Image.open(path) as src:
                image = src.convert("RGB")
                boxes = model.boxes(image, row["query"])
                record = dict(**row, boxes=boxes, results=evaluate(image, row, boxes, score))
                print(json.dumps(record), file=f, flush=True)


if __name__ == "__main__":
    main()
