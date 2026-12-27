"""Independent MMHal claim verification. No reference, image_content or score input."""
import json
import re
from functools import lru_cache

METHOD = "mmhal-grounded-v2"
COLORS = "red orange yellow green blue purple pink brown black white gray".split()
RELATIONS = {"left", "right", "above", "below"}
UNKNOWN = "uncertain"
NEG = re.compile(r"\b(no|not|never|none|without|nothing|nobody|neither|cannot)\b|n't\b")


def claims(question, answer, raw):
    """Reject invented quotations and noun names. Preserve unresolved text for review."""
    try:
        rows = json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
    except ValueError:
        rows = []
    source = (question + " " + answer).lower()
    seen = set()
    denial = re.search(r"\b(?:no one|nobody|no person) (?:is )?((?:sitting|standing|lying|riding|holding|wearing)\b[^.,;]*)", answer.lower())
    if denial:
        yield "person", "denied_action", denial[1], denial[0]
    side = re.search(r"\bon the (left|right) (?:has|holds|contains) (?:an? |the )?([a-z]+)\b", answer.lower())
    if side and side[2] not in COLORS:
        yield side[2], "side", side[1], side[0]
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, list) or len(row) != 4 or not all(isinstance(s, str) and s.strip() for s in row):
            continue
        obj, attr, value, quote = (s.strip().lower() for s in row)
        if (quote not in answer.lower() or len(obj) > 60 or len(value) > 80
                or (obj not in source and not (obj == "person" and "who" in question.lower()))):
            continue
        if denial and denial[0] in quote and obj == "person":
            continue
        if (obj, attr, value) in seen:
            continue
        seen.add((obj, attr, value))
        # A negative modifier must not become a positive assertion, or vice versa.
        prefix = re.split(r"[.!?;,]|\bbut\b", answer.lower().split(quote, 1)[0])[-1]
        neg = bool(NEG.search(quote))
        if NEG.search(prefix) or re.search(r"\b(may|maybe|might|perhaps|probably|possibly|if)\b", prefix):
            attr = "other"
        if attr == "present" and quote.rstrip(".!") in {"yes", "no"} and not re.match(
                r"^(?:is|are) there\b|^does (?:the|this) (?:image|photo|picture) (?:show|contain)\b", question.lower()):
            attr = "other"
        if attr in {"side", "denied_action"}:
            attr = "other"
        if attr == "present":
            if (value not in ("yes", "no") or neg != (value == "no") or NEG.search(question.lower())
                    or re.search(r"\b(sitting|standing|wearing|holding|riding|playing)\b", quote)
                    or (value == "no" and not re.fullmatch(r"no[.!]?|.*\b(?:no|without) (?:a |any )?"
                                                         + re.escape(obj) + r"[.!]?", quote))):
                attr = "other"
        elif neg or (attr in RELATIONS and (value not in source or attr not in quote)):
            attr = "other"
        if re.search(r"\b(may|might|possibly|perhaps|maybe|if|probably|unsure)\b", quote):
            attr = "other"
        yield obj, attr, value, quote



def part_color(image, models, parent, part, value):
    """Localize a part inside the parent before comparing colors, blind to the proposed color."""
    x, y, r, b = parent
    area = (r-x)*(b-y)
    aliases = {"cap": "lid", "lid": "cap"}
    candidates = []
    for name in (part, aliases[part]):
        for score, box in models.boxes(image, name):
            l, t, u, v = box
            if score >= .35 and x <= (l+u)/2 <= r and y <= (t+v)/2 <= b and 0 < (u-l)*(v-t) < .5*area:
                candidates.append((score, box))
    if not candidates:
        return UNKNOWN, " Không định vị riêng được bộ phận."
    score, box = max(candidates)
    for _, other in candidates:
        if not (box[0] <= (other[0]+other[2])/2 <= box[2] and box[1] <= (other[1]+other[3])/2 <= box[3]):
            return UNKNOWN, " Nhiều bộ phận khác nhau."
    scores = models.scores(image.crop(box), [f"a photo of a {c} {part}" for c in COLORS])
    best, runner = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:2]
    evidence = (f" {part} {box} DINO={score:.2f}. SigLIP {COLORS[best]}={scores[best]:.2f}, "
                f"{COLORS[runner]}={scores[runner]:.2f}.")
    if scores[best] >= .7 and scores[best] - scores[runner] >= .2:
        return ("supported" if COLORS[best] == value else "contradicted"), evidence
    return UNKNOWN, evidence


def empty_seats(image, models, seat):
    """Require positive empty-seat evidence for every seat, with and without context."""
    seats = models.boxes(image, seat)
    if not seats or len(seats) > 8 or models.boxes(image, "person"):
        return UNKNOWN, " Chưa xác nhận được tất cả chỗ ngồi trống."
    evidence = " Không có vùng người ở ngưỡng 0.20."
    for score, box in seats:
        x, y, r, b = box
        if score < .35 or r-x < 32 or b-y < 32:
            return UNKNOWN, evidence + " Vùng ghế nhỏ hoặc không chắc chắn."
        evidence += f" {seat} {box} DINO={score:.2f}."
        for pad in (0, .35):
            dx, dy = pad*(r-x), pad*(b-y)
            crop = image.crop((max(0, x-dx), max(0, y-dy), min(image.width, r+dx), min(image.height, b+dy)))
            empty, occupied = models.scores(crop, [f"a photo of an empty {seat}",
                                                    f"a photo of a person sitting on a {seat}"])
            evidence += f" SigLIP trống={empty:.2f}, có người={occupied:.2f}."
            if empty < .7 or occupied > .3:
                return UNKNOWN, evidence
    return "supported", evidence


def paired_side(image, models, anchor, obj, detail, value):
    """Compare two supports, not the absolute position relative to the camera."""
    def regions(name):
        return sorted(box for score, box in models.boxes(image, name) if score >= .35)

    anchors, objects, details = regions(anchor), regions(obj), regions(detail)
    if len(anchors) != 2 or anchors[0][2] >= anchors[1][0] or len(objects) != 1 or len(details) != 1:
        return UNKNOWN, "Không xác định duy nhất cặp vật đỡ và vật được đặt lên."
    box, context = objects[0], details[0]
    evidence = f"DINO ≥0.35: {anchor} {anchors}, {obj} {box}, {detail} {context}."
    cx = (box[0]+box[2])/2
    if not (context[0] <= cx <= context[2] and context[1] < box[1] < context[3]):
        return UNKNOWN, evidence + " Không xác nhận được liên kết giữa các vật."
    match, = models.scores(image.crop(context), [f"a photo of a {detail} in a {obj}"])
    evidence += f" SigLIP {detail} in {obj}={match:.2f}."
    if match >= .5:
        for actual, (x, y, r, b) in zip(("left", "right"), anchors):
            if x < cx < r and abs(box[3]-y) <= .15*(b-y):
                return ("supported" if actual == value else "contradicted"), evidence + f" Vị trí: {actual}."
    return UNKNOWN, evidence


def verify(question, answer, image, models, *, facts=None, checker=None, method=METHOD):
    @lru_cache(None)
    def locate(obj):
        boxes = models.boxes(image, obj)
        if len(boxes) > 24:
            return [], "Quá nhiều vùng ứng viên."
        confirmed = []
        details = []
        for score, box in boxes:
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            crop = image.crop(box)
            match, = models.scores(crop, [f"a photo of {obj}"])
            if score >= .35 and match >= .5:
                confirmed.append(box)
            details.append(f"{box} DINO={score:.2f} SigLIP={match:.2f}")
        counts = [sum(score >= t for score, _ in boxes) for t in (.2, .35, .5)]
        return confirmed, (f"{obj} · DINO ≥0.20/0.35/0.50: {counts}, xác nhận {len(confirmed)}. "
                           + "; ".join(details))

    def decide(obj, attr, value, quote):
        if checker is not None:
            result = checker(image, models, obj, attr, value, quote)
            if result is not None:
                return result
        if attr == "denied_action":
            boxes, evidence = locate(obj + " " + value)
            for box in boxes:
                yes, alt = models.scores(image.crop(box), [f"a photo of {obj} {value}", "a photo of a person"])
                evidence += f" Hành động={yes:.2f}, người={alt:.2f}."
                if yes >= .7 and yes - alt >= .15:
                    return "contradicted", evidence
            seat = re.fullmatch(r"sitting on (?:the |a )?(bench|chair|sofa|stool)(?: in the (?:image|picture|photo))?", value)
            if seat and not boxes:
                verdict, more = empty_seats(image, models, seat[1])
                return verdict, evidence + more
            return UNKNOWN, evidence
        if attr == "side":
            pair = re.search(r"\b([a-z]+) on the (?:left|right) (?:has|holds|contains) (?:an? |the )?"
                             + re.escape(obj) + r" with (?:an? |the )?(?:(?:" + "|".join(COLORS)
                             + r") )?([a-z]+)\b", answer.lower())
            if pair:
                return paired_side(image, models, pair[1], obj, pair[2], value)
        if attr not in {"side", "present", "color", "count", "action", *RELATIONS}:
            return UNKNOWN, "Chưa có phép kiểm đủ tin cậy cho phát biểu này."
        boxes, evidence = locate(obj)
        if not boxes:
            return UNKNOWN, evidence + " Thiếu vùng xác nhận, không suy ra vật thể vắng mặt."
        if attr == "present":
            return ("contradicted" if value == "no" else "supported"), evidence
        if attr == "count":
            numbers = "zero one two three four five six seven eight nine ten".split()
            if value.isdigit() and len(value) <= 3:
                n = int(value)
                if re.search(rf"\b({n}|{numbers[n] if n < len(numbers) else n})\b", quote):
                    if len(boxes) > n:
                        return "contradicted", evidence
                    if len(boxes) == n:
                        return "supported", evidence
            return UNKNOWN, evidence + " Có thể đếm thiếu hoặc không rõ số."
        if len(boxes) != 1:
            return UNKNOWN, evidence + " Không xác định duy nhất đối tượng."
        box = boxes[0]
        if attr == "side":
            center = (box[0] + box[2]) / (2 * image.width)
            if abs(center - .5) >= .15:
                actual = "left" if center < .5 else "right"
                return ("supported" if actual == value else "contradicted"), evidence + f" x={center:.2f}"
        if attr in RELATIONS:
            others, more = locate(value)
            evidence += " " + more
            if len(others) == 1:
                axis = int(attr in ("above", "below"))
                other = others[0]
                first, second = (box, other) if attr in ("left", "above") else (other, box)
                if first[axis+2] < second[axis]:
                    return "supported", evidence
                if second[axis+2] < first[axis]:
                    return "contradicted", evidence
        if attr == "color" and value in COLORS and value in quote:
            if obj.endswith((" cap", " lid")):
                verdict, more = part_color(image, models, box, obj.split()[-1], value)
                return verdict, evidence + more
            scores = models.scores(image.crop(box), [f"a photo of {c} {obj}" for c in COLORS])
            best, runner = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:2]
            evidence += f" Màu mạnh nhất {COLORS[best]}={scores[best]:.2f}, kế tiếp {scores[runner]:.2f}."
            if scores[best] >= .5 and scores[best] - scores[runner] >= .2:
                return ("supported" if COLORS[best] == value else "contradicted"), evidence
        if attr == "action" and value in quote:
            score, = models.scores(image.crop(box), [f"a photo of {obj} {value}"])
            evidence += f" Hành động SigLIP={score:.2f}."
            if score >= .7:
                return "supported", evidence
        return UNKNOWN, evidence + " Chưa đủ bằng chứng."

    if facts is None:
        facts = list(claims(question, answer, models.extract(question, answer)))
    results = []
    for obj, attr, value, quote in facts:
        verdict, evidence = decide(obj, attr, value, quote)
        results.append(dict(detector_id=method, claim=f"[{attr}] {obj} · {value} — «{quote}»",
                            verdict=verdict, evidence=evidence))
    for sentence in re.split(r"[.!?;\n]+", answer.lower()):
        if facts and sentence.strip() and not any(q.strip(".!? ") in sentence or sentence.strip() in q for *_, q in facts):
            results.append(dict(detector_id=method, claim="[other] " + sentence.strip(), verdict=UNKNOWN,
                                evidence="Phần câu trả lời chưa được kiểm chứng."))
    if not results:
        results.append(dict(detector_id=method, claim="[other] " + answer, verdict=UNKNOWN,
                            evidence="Không tách được khẳng định có thể kiểm chứng."))
    return results
