"""Targeted visual counterexamples for MMHal. No references, scores or labels."""
import re

from d03 import mmhal_v6 as v6
from d03.mmhal_v5 import crop, inspect

METHOD = "mmhal-visual-v8"
Models = v6.Models
MODELS = v6.MODELS

# Each rule selects an assertion and poses a neutral question WITHOUT its text.
# A second view must give the same opposing observation.
RULES = [
    (r"\b(?:all|both|each|every)\b.{0,48}\bwear\w*\b.{0,18}\b(?:hats?|caps?|helmets?)\b", "person", "attribute",
     "Inspect the central person's head. Is there headwear or uncovered hair/bare scalp?", "bare", "covered"),
    (r"\b(?:all|both|every)\b.{0,32}traffic lights?.{0,36}\bred\b", "traffic light", "color",
     "Is the signal showing a red lamp, a different lit color, or the back of its casing?", "back", "red", "other"),
    (r"\bwearing\b.{0,28}\b(?:gear|vest|jacket|shirt|wetsuit)\b", "", "attribute",
     "Inspect the main person's torso. Is the chest bare or covered by clothes or worn gear? If multiple people use unknown.", "bare", "covered"),
    (r"\bgloves?\b.{0,26}\b(?:worn|on hands)\b", "", "present",
     "Are these detached product items with empty cuffs, or worn on a visible body?", "detached", "worn"),
    (r"(?<!-)\b(?:ceiling|roof)\b", "", "present",
     "Does the frame end at floor or ground level throughout, or include a ceiling/roof? If uncertain choose unknown.", "ground", "roof"),
    (r"\b(?:sunlight|sunny|sunshine|daylight)\b", "", "weather",
     "Examine the exterior through windows or the sky. Is it night or daylight? Do not infer from indoor brightness.", "night", "day"),
    (r"\b(?:the|a) chair\b", "", "present",
     "Is the only seating a multi-seat sofa or is a separate chair present? If neither, unknown.", "sofa", "chair"),
    (r"\b(?:other|another) hand\b", "", "count",
     "How many distinct hands are visible in total? Count wrists and thumb positions.", "two", "three", "four"),
]


def probes(answer):
    for pattern, target, kind, prompt, *choices in RULES:
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", answer.strip()):
            if not re.search(pattern, sentence, re.I):
                continue
            if re.search(r"\b(?:never|not|no|without|neither|maybe|perhaps|might|could|possibly|if|cannot)\b", sentence, re.I):
                continue
            if kind == "count" and not (
                    re.search(r"\b(?:his|her) other hand\b", answer, re.I) and
                    re.search(r"\b(?:his|man's) hand\b", answer, re.I) and
                    re.search(r"\b(?:her|woman's) hand\b", answer, re.I)):
                continue
            if target == "person" and not re.search(r"\b(?:men|women|people|players|person|boys|girls|children)\b", sentence, re.I):
                continue
            yield sentence, target, kind, prompt, choices
            break


def evidence(image, models, target, prompt, choices):
    if target:
        boxes = [b for s,b in models.regions.boxes(image, target) if s >= .42 and min(b[2]-b[0], b[3]-b[1]) >= 28]
        if len(boxes) < 2:
            return
        boxes = sorted(boxes, key=lambda b:b[0], reverse=True)[:8]
    else:
        boxes = [[0, 0, *image.size]]
    for box in boxes:
        if target == "person":
            box = [*box[:3], box[1] + (box[3]-box[1])//3]
        observations = []
        for pad in (.04, .28):
            view, _ = crop(image, box, pad)
            if pad > .1 and not target:
                from PIL import ImageOps
                view = ImageOps.mirror(view)
            label, description = inspect(models, view, target or "whole scene", prompt, choices)
            observations.append(description)
            if label != choices[0]:
                break
        else:
            return box, observations


def refine(question, answer, image, models, audit, findings):
    rows = [dict(f, detector_id=METHOD) for f in findings]
    a = dict(audit, regions=list(audit["regions"]))
    if any(f["verdict"] == "contradicted" for f in rows):
        return a, rows
    for sentence, target, kind, prompt, choices in probes(answer):
        result = evidence(image, models, target, prompt, choices)
        if result:
            box, observations = result
            claim = f"[{kind}] {sentence}"
            reason = " / ".join(observations)
            rows = [f for f in rows if f["claim"].partition("] ")[2] != sentence]
            rows.insert(0, dict(detector_id=METHOD, claim=claim, verdict="contradicted", evidence=reason))
            a["regions"].append(dict(claim=claim, boxes=[box], conflict=True, evidence=reason))
            a.update(outcome="regional")
            if a.get("direct") == sentence:
                a.update(main="wrong", reason=reason)
    return a, rows


def verify(question, answer, image, models):
    return refine(question, answer, image, models, *v6.verify(question, answer, image, models))

