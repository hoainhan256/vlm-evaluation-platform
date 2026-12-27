"""MMHal: verify ownership of body parts before judging an individual."""
import re

from d03 import mmhal_v9 as v9
from d03.mmhal_v5 import crop, inspect

Models = v9.Models
MODELS = v9.MODELS
METHOD = "mmhal-visual-v10"


def owner(part, people, head=False):
    """Reject clipped parts, ambiguous overlaps and heads outside the upper body."""
    x, y, u, v = part
    area = (u-x)*(v-y)
    if u-x < 22 or v-y < 22:
        return None
    candidates = []
    for left, top, right, bottom in people:
        overlap = max(0, min(u, right)-max(x, left))*max(0, min(v, bottom)-max(y, top))
        if overlap >= area*.3:
            candidates.append((overlap/area, [left, top, right, bottom]))
    if len(candidates) != 1 or candidates[0][0] < .85:
        return None
    person = candidates[0][1]
    if head and (y+v)/2 > person[1]+.35*(person[3]-person[1]):
        return None
    return person


def subject_checks(answer, image, models):
    for sentence, target, kind, _, _ in v9.v8.probes(answer):
        if target not in ("person", "traffic light"):
            continue
        if target == "person":
            if not re.search(r"\b(?:all|both|every)\s+(?:(?:\d+|two|three|four|five)\s+)?(?:men|women|people|children|boys|girls)\b", sentence, re.I):
                continue
            people = [b for s,b in models.regions.boxes(image, "person") if s >= .42]
            parts = [b for s,b in models.regions.boxes(image, "human head") if s >= .32 and owner(b, people, True)]
            label, opposite = "uncovered", "headwear"
            questions = ("Look at the top of this head. Is there bare hair/scalp or a hat? Describe texture.",
                         "Is the crown visibly uncovered, or covered by headwear? If clipped use unknown.")
        else:
            parts = [b for s,b in models.regions.boxes(image, target) if s >= .55]
            label, opposite = "rear", "front"
            questions = ("Is this the rear of a signal housing or its front with lenses? Give visible features.",
                         "Describe the center signal face. Are colored lenses visible or only a solid rear panel?")
        for box in parts[:8]:
            if min(box[:2]) <= 0 or box[2] >= image.width or box[3] >= image.height:
                continue
            readings = []
            for pad, prompt, choices in zip((.15, .32), questions, ([label, opposite], [opposite, label])):
                choice, reason = inspect(models, crop(image, box, pad)[0], target, prompt, choices)
                if choice != label or re.search(r"\b(maybe|unclear|possibly|obscured|cannot tell)\b", reason, re.I):
                    break
                readings.append(reason)
            else:
                yield kind, sentence, box, " / ".join(readings)
                break


def refine(question, answer, image, models, audit, findings):
    rows = [dict(f, detector_id=METHOD) for f in findings]
    a = dict(audit, regions=list(audit["regions"]))
    # Replace unbound universal checks and bib reads, even if they previously warned.
    claims = {f"[{k}] {s}" for s,t,k,_,_ in v9.v8.probes(answer) if t in ("person", "traffic light")}
    bibs = [t for t in v9.targets(answer) if t[1] == "race bib"]
    claims.update("[text] " + t[0] for t in bibs)
    replaced = [r for r in a["regions"] if r["claim"] in claims and r["conflict"]]
    for region in replaced:
        a["regions"].remove(region)
        rows = [f for f in rows if f["evidence"] != region["evidence"]]
    checks = list(subject_checks(answer, image, models))
    if bibs:
        people = [b for s,b in models.regions.boxes(image, "person") if s >= .4]
        for score, box in models.regions.boxes(image, "race bib")[:8]:
            person = owner(box, people)
            if score < .27 or not person:
                continue
            view = crop(image, person, .02)[0]
            colors = ["black","white","blue","red","green","yellow","orange","purple"]
            color, desc = inspect(models, view, "person", "What is the dominant shirt color of the central runner?", colors)
            matches = [t for t in bibs if t[0].lower().startswith(color+" ")]
            if len(matches) != 1:
                continue
            quote, _, kind, _, expected = matches[0]
            actual = v9.read_twice(models, image, box, "Transcribe the number on the central bib. Only digits.")
            if actual and actual.isdigit() and actual != expected:
                checks.append((kind, quote, box, f"{desc} / Hai vùng đọc số {actual}, câu trả lời ghi {expected}."))
    for kind, sentence, box, reason in checks:
        claim = f"[{kind}] {sentence}"
        rows = [f for f in rows if f["claim"] != claim]
        rows.insert(0, dict(claim=claim, detector_id=METHOD, verdict="contradicted", evidence=reason))
        a["regions"].append(dict(claim=claim, boxes=[box], conflict=True, evidence=reason))
        a.update(outcome="regional")
    if replaced and not checks:
        rows.append(dict(claim=replaced[0]["claim"], detector_id=METHOD, verdict="uncertain",
                         evidence="Không xác nhận được quan hệ giữa vùng ảnh và chủ thể."))
        if not any(f["verdict"] == "contradicted" for f in rows):
            a.update(outcome="limited")
    return a, rows


def verify(question, answer, image, models):
    return refine(question, answer, image, models, *v9.verify(question, answer, image, models))

