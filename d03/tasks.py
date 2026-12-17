"""Question-level visual checks. Never send the old answer or label to the reader."""
import re
from worker.model_adapters import GenerationRequest
from .claims import check_claims, colors
from .visual_v2 import _extract, _normalize, _scope, _PARTIAL_VISIBILITY
from .visual import _single_value

PROMPTS = {
    "count": "Count only the objects asked about. Respond with one integer.",
    "attribute": "Give only the requested visual attribute.",
    "spatial": "Give only the requested position or spatial relation.",
    "ocr": "Transcribe only the requested visible text exactly, preserving digits and punctuation.",
    "existence": "Is the requested object present? Answer yes or no.",
}
NAMES = {"count": "Số lượng", "attribute": "Thuộc tính", "spatial": "Vị trí",
         "ocr": "Chữ trên ảnh", "existence": "Sự tồn tại"}
SIMPLE = {
    "attribute": r"round|square|rectangular|triangular|wood|metal|plastic|glass|cotton|leather",
    "spatial": r"left|right|above|below|behind|in front of|under|inside|outside|bên trái|bên phải",
}
# Restricted templates keep subjects and values bound together.
ATOMS = [
    ("count", re.compile(r"there are (\d+|two|three|four|five|six|seven|eight|nine|ten) ([a-z]+)"),
     "How many {entity} are visible?"),
    ("spatial", re.compile(r"the ([a-z]+) is (above|below|behind|in front of|under) the ([a-z]+)"),
     "Where is the {entity} relative to the {other}?"),
    ("existence", re.compile(r"there is (a|an|no) ([a-z]+)"), "Is there a {entity} in this image?"),
]


def atoms(text):
    values = {}
    for part in re.split(r"[.!;\n]+", _normalize(text)):
        for task, pattern, prompt in ATOMS:
            match = pattern.fullmatch(part.strip())
            if not match:
                continue
            if task == "spatial":
                entity, value, other = match.groups()
            else:
                value, entity = match.groups()
                other = ""
                if task == "existence":
                    value = "no" if value == "no" else "yes"
            key = task, prompt.format(entity=entity, other=other)
            values.setdefault(key, set()).add(value)
    return {key: next(iter(items)) for key, items in values.items() if len(items) == 1}


def value(task, text, question):
    raw = " ".join(text.split()).casefold()
    if not raw or re.search(r"\b(unknown|unclear|unsure|maybe|probably|cannot|not sure)\b", raw):
        return None
    if task == "ocr":
        return raw.strip('"“”') if len(raw) <= 120 else None
    if task == "count":
        if re.search(r"\d[.,]\d|\d\s*[-/]\s*\d|\b(at least|about|more than|less than)\b", raw):
            return None
        return _single_value("số lượng", raw)
    if task == "existence":
        return _single_value("có hay không", raw)
    if task == "attribute" and re.search(r"colou?r|màu", question):
        return _single_value("màu sắc", raw)
    if task in SIMPLE and re.fullmatch(SIMPLE[task], raw.rstrip(".")):
        return raw.rstrip(".")
    scope = _scope(question)
    if scope and scope not in {"số lượng", "màu sắc", "có hay không"}:
        return _extract(scope, raw, question)
    return None


def check_tasks(sample, path, observe, tasks, detector_id):
    results = []
    question = sample["question"]
    answer, reference = sample["response"], sample.get("reference") or ""

    def verify(task, query, candidate, target):
        prompt = PROMPTS[task] + " Say unknown if unclear. Question: " + query
        raw = observe(GenerationRequest(sample["sample_id"], prompt, path, 40))
        actual, expected, seen = [value(task, t, _normalize(query)) for t in (candidate, target, raw)]
        verdict = "uncertain"
        reason = "Chưa tách được giá trị rõ ràng hoặc lần đọc ảnh khác tham chiếu."
        if not target:
            reason = "Thiếu tham chiếu độc lập."
        elif task == "count" and _PARTIAL_VISIBILITY.search(_normalize(candidate + " " + target)):
            reason = "Cần xem lại quy ước đếm vật bị khuất."
        elif actual and seen and seen == expected:
            verdict = "supported" if actual == seen else "contradicted"
            reason = f"Giá trị đối chiếu «{actual}» và «{seen}»."
            if task == "existence" and actual == "no" and seen == "yes":
                verdict, reason = "uncertain", "Bỏ sót vật, chưa đủ căn cứ kết luận thêm vật."
        results.append(dict(detector_id=detector_id, claim=f"{NAMES[task]} · {query} — {candidate}",
                            verdict=verdict, evidence=f"Đọc ảnh «{raw}». Tham chiếu «{target}». {reason}"))

    for task in tasks:
        if task == "claims":
            expected = atoms(reference)
            for key, candidate in list(atoms(answer).items())[:4]:
                verify(*key, candidate, expected.get(key, ""))
            if not results or _scope(_normalize(question)) or colors(answer):
                results.extend(check_claims(sample, path, observe, detector_id=detector_id))
        elif task in PROMPTS:
            if task == "attribute" and len(tasks) == 1 and _scope(_normalize(question)) in {
                "màu sắc", "thứ tự màu theo hướng trong câu hỏi", "thời điểm ngày hay đêm",
                "không gian trong nhà hay ngoài trời", "bên có đối tượng được hỏi",
            }:
                results.extend(check_claims(sample, path, observe, detector_id=detector_id))
            else:
                verify(task, question, answer, reference)
        else:
            raise ValueError("Unknown visual task")
    return results
