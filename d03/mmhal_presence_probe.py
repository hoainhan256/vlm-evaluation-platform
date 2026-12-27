"""Offline check for bias when generating presence/absence alternatives automatically."""
import argparse
import csv
import json
import re
from pathlib import Path

from d03.mmhal_audit import fingerprint, read

PROMPT = """Extract visual objects only from the answer. The question is context only.
Return a JSON list of up to 6 short English nouns or noun phrases, quoted exactly from the answer.
Include explicitly absent objects. No adjectives, numbers, attributes, image, scene, photo, abstract concepts or extra text.
Q: What is on the table? A: There are two cups, a red apple and no forks.
["cups","apple","forks"]
Q: Which car? A: I cannot tell.
[]"""


def extract(model, question, answer):
    messages = [dict(role="system", content=PROMPT),
                dict(role="user", content=f"Q: {question}\nA: {answer}")]
    inputs = model.tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                                return_dict=True, return_tensors="pt").to(model.device)
    output = model.lm.generate(**inputs, do_sample=False, max_new_tokens=96)
    raw = model.tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return parse(raw, answer)


def parse(raw, answer):
    try:
        terms, _ = json.JSONDecoder().raw_decode(raw[raw.index("["):])
    except ValueError:
        return {}
    facts = {}
    for term in terms:
        if not isinstance(term, str):
            continue
        term = term.strip().lower()
        if not re.fullmatch(r"[a-z]+(?:[ -][a-z]+){0,2}", term) or term in {"image","scene","photo","picture"}:
            continue
        matches = list(re.finditer(r"\b"+re.escape(term)+r"\b", answer.lower()))
        if not matches:
            continue
        polarity = set()
        for match in matches:
            left = re.split(r"[.!?,;\n]|\bbut\b", answer[:match.start()].lower())[-1]
            right = answer[match.end():].lower().strip()
            if re.search(r"\b(cannot|not|maybe|possibly|likely|might|could|unsure|whether|probably)\b", left):
                continue
            if re.search(r"\b(no|without|neither)\b", left):
                # 'No person sitting' denies an action, not every person.
                if not re.search(r"\b(?:no|without) (?:any |an? )?$", left) or re.match(r"(?:is |are )?\w+ing\b", right):
                    continue
                polarity.add(False)
            else:
                polarity.add(True)
        if len(polarity) == 1:
            facts[term] = polarity.pop()
    return dict(list(facts.items())[:6])


def contrasts(term):
    return [f"a photo with {term}", f"a photo without {term}", f"a photo showing {term}",
            f"a photo showing no {term}", f"{term} visible in the picture", f"no {term} visible in the picture"]


def score(model, image, terms):
    if not terms:
        return {}
    inputs = model.clip_processor(images=image, text=[p for term in terms for p in contrasts(term)],
                                  padding="max_length", truncation=True, return_tensors="pt").to(model.device)
    logits = model.clip(**inputs).logits_per_image[0].reshape(-1, 3, 2)
    return {name: row for name, row in zip(terms, (logits[:,:,0]-logits[:,:,1]).tolist())}


def main():
    parser = argparse.ArgumentParser()
    for key in ("bundle","split","images","controls","output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    lock = read(args.split)
    if fingerprint(args.bundle) != lock["bundle"]:
        raise ValueError("Bundle mismatch")
    samples = {s["sample_id"]: s for s in read(args.bundle)["samples"]}
    with args.controls.open(encoding="utf-8-sig", newline="") as f:
        controls = {r["id"]: [r["obj"], r["negative"]] for r in csv.DictReader(f) if r["split"] == "dev"}
    import torch
    from PIL import Image
    from d03.mmhal_models import Models
    model = Models()
    del model.dino
    with args.output.open("x", encoding="utf-8") as out, torch.inference_mode():
        for row in lock["rows"]:
            if row["split"] != "dev":
                continue
            sid = row["id"]
            s = samples[sid]
            path = args.images / Path(s["image_ref"]).name
            if fingerprint(path) != row["image"]:
                raise ValueError("Image mismatch")
            facts = extract(model, s["question"], s["response"])
            with Image.open(path) as src:
                image = src.convert("RGB")
                values = score(model, image, list(facts))
                control = score(model, image, controls.get(sid, []))
            print(json.dumps(dict(id=sid, facts=facts, scores=values, controls=control)), file=out, flush=True)


if __name__ == "__main__":
    main()
