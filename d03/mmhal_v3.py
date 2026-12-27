"""MMHal v3. All decisions use only the question, response and verified image."""
import json
import re

from d03 import mmhal as v2

METHOD = "mmhal-grounded-v3"
NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()
COLORS = [*v2.COLORS, "silver", "gold", "beige", "tan"]
GROUPS = {
    "weather": ["sunny", "cloudy", "rainy", "snowy", "foggy"],
    "time": ["daytime", "nighttime", "sunset", "sunrise"],
    "setting": ["indoors", "outdoors"],
    "material": ["wooden", "metal", "plastic", "glass", "ceramic", "leather"],
}
ALIASES = {"number": "count", "quantity": "count", "amount": "count", "colour": "color",
           "existence": "present", "exists": "present", "activity": "action"}
HEDGE = re.compile(r"\b(might|may|possibly|probably|maybe|unsure|approximately|at least|about|or|if)\b")


def clean_rows(raw):
    """Read only the first JSON value. Never consume another generated Q/A pair."""
    try:
        rows, _ = json.JSONDecoder().raw_decode(raw[raw.index("["):])
    except ValueError:
        return []
    if rows and isinstance(rows[0], str):
        rows = [rows]
    result = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 4 or not all(isinstance(x, str) for x in row):
            continue
        obj, kind, val, quote = (s.strip().lower() for s in row)
        if obj in {"image", "picture", "photo"} and quote.strip(". ") in {
                obj, "the " + obj, "in the " + obj, "in this " + obj}:
            continue
        kind = ALIASES.get(kind, kind)
        if kind == "count" and val.isdigit() and (len(val) > 2 or not val.isascii()):
            kind = "other"
        if kind == "count":
            if val in NUMBERS:
                val = str(NUMBERS.index(val))
            if val.isdigit() and len(val) < 3 and int(val) < len(NUMBERS):
                obj = re.sub(rf"^(?:{val}|{NUMBERS[int(val)]}) ", "", obj)
        if kind in {"position", "location", "relation"}:
            rel = re.fullmatch(r"(?:to the |on the )?(left|right|above|below) (?:of )?(?:the )?(.+)", val)
            if rel:
                kind, val = rel.groups()
        if kind in {"attribute", "property"} and val in COLORS:
            kind = "color"
        if kind not in {*v2.RELATIONS, "color", "count", "action", "present", "material"}:
            kind = "other"
        result.append([obj, kind, val, quote])
    return result


def direct(question, answer):
    """High precision short answers. Do not discard extra sentences or qualifiers."""
    q = question.lower().strip(" ?")
    a = answer.lower().strip(" .!\n")
    if v2.NEG.search(a) or HEDGE.search(a) or re.search(r"[.!?;\n]", a):
        return None
    count = re.fullmatch(r"how many (.+?) (?:are|can|do|is) .+", q)
    if count:
        obj = count[1].removeprefix("of the ")
        m = re.fullmatch(r"(?:there (?:are|is) |i (?:can )?see )?(\d{1,2}|" + "|".join(NUMBERS)
                         + r")(?:(?: " + re.escape(obj) + r")(?: in (?:the|this) (?:image|photo|picture))?)?", a)
        if m:
            return obj, "count", str(NUMBERS.index(m[1])) if m[1] in NUMBERS else m[1], a
    color = re.fullmatch(r"(?:what|which) colou?r (?:is|are) (?:the )?(.+?)(?: in (?:the|this) (?:image|picture|photo))?", q)
    size = re.fullmatch(r"which (?:of the two )?([a-z]+) (?:is|looks|appears) (larger|bigger|smaller|taller|shorter)", q)
    if size and re.fullmatch(r"(?:(?:the )?" + size[1] + r" on )?(?:the )?(left|right)(?: one)?", a):
        return size[1], size[2], "left" if "left" in a else "right", a
    if color:
        obj = color[1]
        value = re.fullmatch(r"(?:(?:the " + re.escape(obj) + r"|it|they) (?:is|are) (?:a )?)?("
                             + "|".join(COLORS) + r"|grey)(?: in colou?r)?", a)
        if value:
            return obj, "color", value[1].replace("grey", "gray"), a
    for kind, mapping in [
        ("time", {"day": "daytime", "night": "nighttime", **{t: t for t in GROUPS["time"]}}),
        ("setting", {t: t for t in GROUPS["setting"]}),
        ("weather", {t: t for t in GROUPS["weather"]}),
    ]:
        match = re.fullmatch(r"(?:(?:the |this )?(?:photo|image|picture|scene|weather|it) (?:is |was )?"
                             r"(?:taken )?(?:during the |at |in the )?)?(" + "|".join(mapping) + ")", a)
        if match and (kind != "time" or "time" in q or "night" in q or "day" in q):
            return "scene", kind, mapping[match[1]], a
    return None


def singular(name):
    if name in ("people", "men", "women", "children"):
        return {"people": "person", "men": "man", "women": "woman", "children": "child"}[name]
    if name.endswith(("ss", "us", "is", "glasses", "scissors")):
        return name
    if name.endswith("ies"):
        return name[:-3] + "y"
    if name.endswith(("ches", "shes", "xes", "sses")):
        return name[:-2]
    return name.removesuffix("s") or name


def contains(outer, inner):
    x, y, r, b = inner
    common = max(0, min(r, outer[2])-max(x, outer[0])) * max(0, min(b, outer[3])-max(y, outer[1]))
    return common >= .85 * (r-x)*(b-y)


def mirrored_pairs(boxes, others, width):
    """Require unique, reciprocal overlaps after undoing the horizontal flip."""
    if not boxes or len(boxes) != len(others):
        return False
    matched = set()
    for x, y, r, b in boxes:
        hits = []
        for index, (l, t, u, v) in enumerate(others):
            overlap = max(0, min(width-x, u)-max(width-r, l)) * max(0, min(b, v)-max(y, t))
            union = (r-x)*(b-y)+(u-l)*(v-t)-overlap
            if overlap > .5*union:
                hits.append(index)
        if len(hits) != 1 or hits[0] in matched:
            return False
        matched.add(hits[0])
    return True


def regions(image, models, obj):
    """Fuse singular and plural proposals before counting. Filter group proposals first."""
    name = singular(obj)
    proposals = []
    for term in dict.fromkeys([obj, name]):
        for d, box in models.boxes(image, term):
            if d >= .35 and box[2] > box[0] and box[3] > box[1]:
                proposals.append((d, box, term))
    if len(proposals) > 48:
        return [], False, "Quá nhiều vùng ứng viên."
    boxes, details = [], []
    for score, box, term in sorted(proposals, reverse=True):
        for item in boxes:
            if contains(item[1], box) and contains(box, item[1]):
                item[2].add(term)
                break
        else:
            boxes.append((score, box, {term}))
    confirmed = []
    unresolved = False
    for d, b, terms in boxes:
        if sum(contains(b, other) for _, other, _ in boxes if other != b) >= 2:
            details.append(f"Bỏ vùng nhóm {b}")
            continue
        score = max(models.scores(image.crop(b), [f"a photo of a {name}", f"a photo of {obj}"]))
        details.append(f"{b} DINO={d:.2f} SigLIP={score:.3f} truy vấn={len(terms)}")
        if score >= .5 or (len(terms) == 2 and d >= .5 and score >= .05):
            confirmed.append(b)
            if d < .5 and len(terms) < 2:
                unresolved = True
        else:
            unresolved = True
    stable = bool(confirmed) and not unresolved
    return confirmed, stable, "; ".join(details)


def contrast(crop, models, kind, obj, value):
    options = COLORS if kind == "color" else GROUPS[kind]
    if value not in options:
        return "uncertain", "Giá trị ngoài tập so sánh."
    prompts = {
        "weather": ("a {} day", "a photo in {} weather"),
        "time": ("a scene at {}", "a photo taken at {}"),
        "setting": ("a photo taken {}", "a scene {}"),
    }.get(kind, ("a photo of a {} " + obj, "a {} " + obj))
    winners, evidence = [], []
    for pattern in prompts:
        scores = models.scores(crop, [pattern.replace("{}", k) for k in options])
        first, second = sorted(range(len(options)), key=scores.__getitem__, reverse=True)[:2]
        evidence.append(f"{options[first]}={scores[first]:.2f}, {options[second]}={scores[second]:.2f}")
        if scores[first] >= .10 and scores[first] >= 2 * scores[second]:
            winners.append(options[first])
    verdict = "uncertain"
    if len(winners) == 2 and winners[0] == winners[1]:
        verdict = "supported" if winners[0] == value else "contradicted"
    return verdict, " SigLIP: " + "; ".join(evidence)


def check(image, models, obj, kind, value, quote):
    if kind in ("larger", "bigger", "smaller", "taller", "shorter"):
        pair = sorted(b for d, b in models.boxes(image, obj) if d >= .5)
        if len(pair) != 2 or pair[0][2] >= pair[1][0]:
            return "uncertain", "Không có hai vùng tách biệt."
        sizes = [(b-y) * (1 if kind in ("taller", "shorter") else r-x) for x,y,r,b in pair]
        evidence = f"DINO ≥0.50: {pair}, kích thước biểu kiến {sizes}."
        if min(sizes) <= 0 or max(sizes) < 1.35 * min(sizes):
            return "uncertain", evidence
        bigger_left = sizes[0] > sizes[1]
        actual = "left" if bigger_left != (kind in ("smaller", "shorter")) else "right"
        return ("supported" if actual == value else "contradicted"), evidence
    if kind in ("weather", "time", "setting"):
        return contrast(image, models, kind, obj, value)
    if kind not in ("color", "material", "count") or (kind == "color" and obj.endswith((" cap", " lid"))):
        return None
    if kind == "count":
        if not value.isascii() or not value.isdigit() or len(value) > 2:
            return "uncertain", "Số lượng không rõ."
        n = int(value)
        word = NUMBERS[n] if n < len(NUMBERS) else str(n)
        if not re.search(rf"\b({word}|{n})\b", quote):
            return "uncertain", "Không xác minh được số trong trích dẫn."
    elif value not in quote and not (value == "gray" and "grey" in quote):
        return "uncertain", "Không xác minh được thuộc tính trong trích dẫn."
    boxes, stable, evidence = regions(image, models, obj)
    if kind == "color" and not boxes:
        # Require agreement of the two attribute prompts on a strong, unique proposal.
        boxes = [b for d, b in models.boxes(image, obj) if d >= .65]
    if not boxes:
        return "uncertain", evidence + " Không đủ bằng chứng vùng ảnh."
    if kind == "count":
        evidence += f" Xác nhận {len(boxes)} vùng."
        if len(boxes) > n:
            return "contradicted", evidence
        if stable and 2 <= len(boxes) < n:
            # Check the same scene in a second orientation before flagging over-counting.
            from PIL import Image
            mirrored = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            repeat, reliable, _ = regions(mirrored, models, obj)
            evidence += f" Đối chiếu ảnh lật ngang: {len(repeat)} vùng."
            if reliable and mirrored_pairs(boxes, repeat, image.width):
                return "contradicted", evidence + " Hai lần đếm đều thấp hơn số nêu trong câu."
        if stable and len(boxes) == n:
            return "supported", evidence
        return "uncertain", evidence + " Có thể đếm thiếu hoặc số vùng thay đổi theo ngưỡng."
    if len(boxes) != 1:
        return "uncertain", evidence + " Nhiều đối tượng."
    verdict, more = contrast(image.crop(boxes[0]), models, kind, obj, value)
    return verdict, evidence + more


def verify(question, answer, image, models):
    fact = direct(question, answer)
    if fact:
        facts = [fact]
    else:
        rows = clean_rows(models.extract(question, answer))
        facts = list(v2.claims(question, answer, json.dumps(rows)))
        # A relation needs a second object. Don't mistake "on the left" for "left of".
        facts = [f for f in facts if not (f[1] in v2.RELATIONS and f[1] in f[2].split())]
    return v2.verify(question, answer, image, models, facts=facts, checker=check, method=METHOD)
