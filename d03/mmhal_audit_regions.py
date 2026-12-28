"""Run the v3 region filter with controlled names and compare to the independent boxes."""
import argparse
import json
from pathlib import Path

from d03.mmhal_audit import fingerprint, iou, read
from d03.mmhal_v3 import regions


def main():
    parser = argparse.ArgumentParser()
    for name in ("bundle", "split", "images", "probes", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    lock = read(args.split)
    assert fingerprint(args.bundle) == lock["bundle"]
    samples = {s["sample_id"]: s for s in read(args.bundle)["samples"]}
    manifest = {s["id"]: s for s in lock["rows"]}
    import torch
    from PIL import Image
    from d03.mmhal_models import Models
    models = Models()
    with args.output.open("x", encoding="utf-8") as out, torch.inference_mode():
        for line in args.probes.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            sid = row["id"]
            path = args.images / Path(samples[sid]["image_ref"]).name
            assert fingerprint(path) == manifest[sid]["image"]
            if row.get("error"):
                print(json.dumps(row), file=out, flush=True)
                continue
            try:
                with Image.open(path) as source:
                    image = source.convert("RGB")
                    boxes, _, evidence = regions(image, models, row["obj"])
                    negatives, _, other = regions(image, models, row["negative"])
                    row.update(v3_hit=any(iou(b, row["roi"]) >= .5 for b in boxes),
                               v3_false_alarm=bool(negatives), positive_details=evidence, negative_details=other)
            except (OSError, RuntimeError, ValueError) as error:
                row["error"] = type(error).__name__
            print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    main()
