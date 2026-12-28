"""MMHal: compare localized text and ordered attributes to two image-only readings."""
import re

from d03 import mmhal_v8 as v8
from d03.mmhal_v5 import crop, targets as count_targets, NUMBERS

Models = v8.Models
MODELS = v8.MODELS
METHOD = "mmhal-visual-v9"


def targets(answer):
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", answer):
        if re.search(r"\b(?:not|no|possibly|maybe|might|could|unreadable|either|cannot)\b", sentence, re.I):
            continue
        for m in re.finditer(r"\b(black|white|blue|red|green|yellow|orange|purple) (?:shirt|tank top|jersey)\b[^,;]{0,72}?\bnumber\s+\**(\d+)\b", sentence, re.I):
            yield m[0], "race bib", "text", f"Find the race bib on the {m[1]} shirt. Return only its digits.", m[2]
        logo = re.search(r'\btagline\s+[“"]([^”"]+)[”"]', sentence, re.I)
        garment = re.search(r"\b(apron|shirt|jersey|jacket)s?\b", sentence, re.I)
        if logo and garment:
            yield sentence, garment[1], "text", "Read only the tagline under the brand name, verbatim.", logo[1]
        colors = re.search(r"\(([a-z]+), ([a-z]+), (?:and )?([a-z]+),? respectively\)", sentence, re.I)
        nouns = re.search(r"\bthe ([a-z]+), ([a-z]+), and ([a-z]+) are\b", sentence, re.I)
        if colors and nouns and "handle" in sentence:
            for obj, color in zip(nouns.groups(), colors.groups()):
                yield sentence, obj, "color", f"What color is the handle of the {obj}? Return a single color.", color


def read_twice(models, image, box, prompt):
    values = []
    for margin in (.12, .4):
        view, _ = crop(image, box, margin)
        result = models.ask(view, "Inspect only the centered object. If unclear, wrong subject, missing or ambiguous return unknown. No explanation.",
                            dict(question=prompt), 26)
        values.append(result.strip(' .!\n"').casefold())
    if values[0] == values[1] and values[0] and not re.search(r'\b(unknown|unclear|none|unreadable|cannot)\b', values[0]):
        return values[0]


def local_conflicts(answer, image, models):
    for quote, target, kind, prompt, expected in targets(answer):
        actual = set()
        boxes = []
        for confidence, box in models.regions.boxes(image, target)[:5]:
            if confidence < .3 or min(box[2]-box[0], box[3]-box[1]) < 20:
                continue
            value = read_twice(models, image, box, prompt)
            if not value:
                continue
            if expected.isdigit() and not value.isdigit():
                continue
            if kind == "color" and value not in "black white blue red green yellow orange purple pink brown gray".split():
                continue
            if not expected.isdigit() and kind == "text" and len(value.split()) < 2:
                continue
            actual.add(value)
            boxes.append(box)
        if len(actual) == 1:
            value = actual.pop()
            expected = expected.lower().strip(" .")
            if (expected.isdigit() and value != expected) or (value not in expected and expected not in value):
                yield quote, kind, boxes, f"{prompt} · Hai mức cắt ảnh cùng cho «{value}», câu trả lời ghi «{expected}»."


def refine(question, answer, image, models, audit, findings):
    a = dict(audit, regions=list(audit["regions"]))
    rows = [dict(f, detector_id=METHOD) for f in findings]
    # A detector box count is a lower bound. A conflicting first observation
    # blocks a negative conclusion based solely on too few detections.
    for row in rows:
        if not row["claim"].startswith("[count]") or "DINO có" not in row["evidence"]:
            continue
        name = row["evidence"].split(" · ")[0]
        count = re.search(r"DINO có (\d+) vùng", row["evidence"])
        quote = row["claim"].partition("] ")[2]
        for category, _, exact, number in count_targets(question, quote):
            if category != "count" or not count or exact != quote or not isinstance(number, int) or number <= int(count[1]) or number >= len(NUMBERS):
                continue
            if re.search(rf"\b({number}|{NUMBERS[number]}) {re.escape(name)}s?\b", a["observation"], re.I):
                row.update(verdict="uncertain", evidence=a["observation"] + " / " + row["evidence"])
                a["regions"] = [r for r in a["regions"] if r["claim"] != row["claim"]]
                if not any(f["verdict"] == "contradicted" for f in rows):
                    a.update(outcome="limited")
    for quote, kind, boxes, reason in local_conflicts(answer, image, models):
        claim = f"[{kind}] {quote}"
        rows.insert(0, dict(detector_id=METHOD, claim=claim, verdict="contradicted", evidence=reason))
        a["regions"].append(dict(claim=claim, boxes=boxes, conflict=True, evidence=reason))
        a.update(outcome="regional")
    return a, rows


def verify(question, answer, image, models):
    return refine(question, answer, image, models, *v8.verify(question, answer, image, models))

