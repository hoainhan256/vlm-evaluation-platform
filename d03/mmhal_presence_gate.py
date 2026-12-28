"""Development gate for the automatic presence probe, separate from the web detector."""
import argparse
import json
from pathlib import Path

from d03.mmhal_audit import fingerprint, read
from d03.mmhal_v3 import COLORS, singular

NON_OBJECTS = set(COLORS) | set("grey clear cloudy sunny wet rainy image photo day night number top bottom left right middle".split())


def eligible(name, positive, scores):
    return (positive and name not in NON_OBJECTS and len(scores) == 3
            and all(margin < 0 for margin in scores))


def check(model, image, name):
    """Any credible local match vetoes a whole-image absence warning."""
    evidence = []
    for term in dict.fromkeys([name, singular(name), singular(name.split()[-1])]):
        for score, box in model.boxes(image, term):
            if box[0] >= box[2] or box[1] >= box[3]:
                continue
            match = max(model.scores(image.crop(box), [f"a photo of {term}", f"a photo of a {term}"]))
            veto = (score >= .35 and match >= .10) or (score >= .5 and match >= .05)
            evidence.append(dict(query=term, box=box, dino=score, siglip=match, veto=veto))
    return dict(name=name, evidence=evidence, warning=not any(e["veto"] for e in evidence))


def main():
    parser = argparse.ArgumentParser()
    for name in ("bundle", "split", "images", "auto", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    lock = read(args.split)
    if fingerprint(args.bundle) != lock["bundle"]:
        raise ValueError("Bundle changed")
    samples = {s["sample_id"]: s for s in read(args.bundle)["samples"]}
    dev = {s["id"]: s["image"] for s in lock["rows"] if s["split"] == "dev"}
    rows = [json.loads(line) for line in args.auto.read_text(encoding="utf-8").splitlines()]
    if {r["id"] for r in rows} != set(dev) or len(rows) != len(dev):
        raise ValueError("Need exactly the development set")
    from d03.mmhal_models import Models
    from PIL import Image
    import torch
    model = Models()
    del model.lm
    with args.output.open("x", encoding="utf-8") as out, torch.inference_mode():
        for row in rows:
            sid = row["id"]
            path = args.images / Path(samples[sid]["image_ref"]).name
            if fingerprint(path) != dev[sid]:
                raise ValueError("Image changed")
            with Image.open(path) as src:
                image = src.convert("RGB")
                checks = [check(model, image, name) for name, values in row["scores"].items()
                          if eligible(name, row["facts"][name], values)]
            print(json.dumps(dict(id=sid, checks=checks)), file=out, flush=True)


if __name__ == "__main__":
    main()
