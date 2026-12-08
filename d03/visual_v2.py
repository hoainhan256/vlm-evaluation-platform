"""Image-first checks of answer clauses and localized visual attributes."""

import re
from collections.abc import Callable, Mapping
from pathlib import Path

from worker.model_adapters import GenerationRequest

from .visual import _COLORS, _facet, _single_value

VISUAL_DETECTOR_ID = "d03-mmh-smolvlm2-visual-v2"
_COLOR = re.compile(rf"\b({_COLORS})\b")
_UNCLEAR = re.compile(r"\b(unknown|unclear|unsure|maybe|probably|cannot|can't|not sure)\b")
_NEGATED = re.compile(r"\b(no|not|never)\b")
_ORDER = re.compile(r"\b(left to right|right to left)\b")
_NUMBERED = re.compile(r"(?m)^\s*\d{1,2}[.)]\s+(.+)$")
_COMPARATIVE = re.compile(r"\b(taller|shorter|larger|smaller|bigger|higher|lower|closer)\b")
_PARTIAL_VISIBILITY = re.compile(
    r"\b(?:(?:partly|partially) (?:visible|hidden|obscured|cut off)|cropped|cut off by the (?:edge|frame)|out of frame)\b"
)
_HANDLE = re.compile(rf"\b([a-z]+)\s+(?:with|has)\s+(?:(?:a|an|the)\s+)?({_COLORS})\s+handle\b")
_ORDERED_HANDLES = re.compile(
    r"\b([a-z]+(?:\s*,\s*[a-z]+)+\s*,?\s+and\s+[a-z]+)\b[^.()]{0,145}\bhandles?\s*"
    r"\(([^()]{1,75})\s+respectively\)"
)


def _normalize(text: str) -> str:
    return (
        text.lower().replace("*", "").replace("’", "'").replace("grey", "gray")
        .replace("knive ", "knife ").replace("colour", "color")
    )


def _clauses(text: str) -> list[str]:
    return [part.strip(" -:\n") for part in re.split(r"[.!?;]+|\n+", text) if part.strip(" -:\n")]


def _scope(question: str) -> str | None:
    if re.search(r"\bindoors?\b.*\boutdoors?\b|\boutdoors?\b.*\bindoors?\b", question) or question.startswith("where was"):
        return "không gian trong nhà hay ngoài trời"
    if re.search(r"\bwhat time\b|\bdaytime or night\b", question):
        return "thời điểm ngày hay đêm"
    if question.startswith(("what is in ", "what is inside ")):
        return "vật chứa có gì bên trong"
    if "relation to" in question and re.search(r"\b(position|positioned|located|relation)\b", question):
        return "vị trí trước hay sau"
    if _ORDER.search(question) and re.search(r"\bcolors?\b", question):
        return "thứ tự màu theo hướng trong câu hỏi"
    if question.startswith("which ") and _COMPARATIVE.search(question):
        return "bên có đối tượng được hỏi"
    if " or " in question and re.match(r"^(is|are|do|does|did|can|has|have)\b", question):
        return None
    return _facet(question)


def _one(patterns: dict[str, str], clause: str) -> str | None:
    values = [value for value, pattern in patterns.items() if re.search(pattern, clause)]
    return values[0] if len(values) == 1 else None


def _ordered_colors(text: str, question: str) -> str | None:
    direction = _ORDER.search(question)
    answer_direction = _ORDER.search(text)
    if answer_direction and answer_direction.group() != direction.group():
        return None
    items = _NUMBERED.findall(text)
    if items:
        colors = [_single_value("màu sắc", item.split("–")[0].split(" (")[0]) for item in items]
        return ", ".join(colors) if len(colors) >= 2 and all(colors) else None
    for clause in _clauses(text)[:2]:
        colors = [match.group() for match in _COLOR.finditer(clause)]
        if len(colors) >= 2 and not _UNCLEAR.search(clause):
            return ", ".join(colors)
    return None


def _extract(scope: str, raw_text: str, question: str) -> str | None:
    text = _normalize(raw_text)
    clauses = _clauses(text)
    if not clauses:
        return None
    first = clauses[0]
    if re.search(r"\bnot only\b", first) or _UNCLEAR.search(first):
        return None
    if scope == "thứ tự màu theo hướng trong câu hỏi":
        return _ordered_colors(text, question)
    if scope == "không gian trong nhà hay ngoài trời":
        return _one({"indoors": r"\b(indoors?|inside)\b", "outdoors": r"\b(outdoors?|outside)\b"}, first) if not _NEGATED.search(first) else None
    if scope == "thời điểm ngày hay đêm":
        return _one({
            "daytime": r"\b(daytime|daylight|during the day)\b",
            "night": r"\b(night|nighttime|nightfall)\b",
        }, first) if not _NEGATED.search(first) else None
    if scope == "vật chứa có gì bên trong":
        if re.search(r"\b(nothing|empty|contains no objects)\b", first) and not re.search(r"\bnot\s+empty\b", first):
            return "empty"
        # A named object is not interchangeable with a visibly empty container.
        if re.search(r"\b(?:there (?:is|are)|contain(?:s)?)\s+(?:an?|some|several)\s+\w+", first) and not _NEGATED.search(first):
            return "nonempty"
        return None
    if scope == "vị trí trước hay sau":
        return _one({
            "front": r"\b(in front of|foreground|closer to (?:the viewer|the camera))\b|^front$",
            "behind": r"\b(behind|background|farther away|further away)\b",
        }, first) if not _NEGATED.search(first) else None
    if scope == "bên có đối tượng được hỏi":
        direct = _single_value("vị trí", first)
        if re.fullmatch(r"(left|right)( side)?", first):
            return direct
        # Limit extraction to the comparison statement, ignoring scene descriptions.
        values = {
            side for part in clauses if _COMPARATIVE.search(part)
            if (side := _single_value("vị trí", re.split(r"\b(?:than|compared (?:to|with))\b", part)[0]))
        }
        return next(iter(values)) if len(values) == 1 else None
    if scope == "có hay không":
        leading = re.match(r"^(yes|no)(?:$|\s*[,;:]\s*|\s+(?:it|there|the|this|they)\b)", first)
        if leading:
            clause = first[leading.end():]
            if re.search(r"\b(but|however|except)\b", clause) or (leading[1] == "yes" and _NEGATED.search(clause)):
                return None
            if re.match(r"^(?:one|person|people)\b", clause.lstrip()):
                return None
            return leading[1]
    if scope == "màu sắc":
        if re.search(r",\s*or\b", first):
            return None
        primary = re.split(r"\b(?:with|but)\b|,", first, maxsplit=1)[0]
        return _single_value(scope, primary)
    for part in clauses[:2]:
        if part.startswith("based on") and not re.search(r"\b(is|are|has|have|shows?)\b", part):
            continue
        value = _single_value(scope, part)
        if value is not None:
            return value
    return None


def _attribute_claims(text: str) -> dict[str, str]:
    text = _normalize(text)
    by_object = {}
    for clause in _clauses(text):
        if _UNCLEAR.search(clause) or _NEGATED.search(clause):
            continue
        for entity, color in _HANDLE.findall(clause):
            by_object.setdefault(entity, set()).add(color)
        for objects, list_text in _ORDERED_HANDLES.findall(clause):
            entities = re.findall(r"[a-z]+", objects.replace(" and ", " "))
            colors = _COLOR.findall(list_text)
            residue = _COLOR.sub("", list_text).replace(",", "").replace(" and ", "").strip()
            if not residue and len(entities) == len(colors) and len(set(entities)) == len(entities):
                for entity, color in zip(entities, colors):
                    by_object.setdefault(entity, set()).add(color)
    return {entity: next(iter(colors)) for entity, colors in by_object.items() if len(colors) == 1}


def check_visual_answer(
    sample: Mapping,
    image_path: Path,
    observe: Callable[[GenerationRequest], str],
    *,
    detector_id: str = VISUAL_DETECTOR_ID,
) -> list[dict[str, str]]:
    question = sample["question"]
    query = _normalize(question)
    response = sample["response"].strip()
    reference = sample.get("reference") or ""

    def read(prompt: str) -> str:
        return " ".join(observe(GenerationRequest(sample["sample_id"], prompt, image_path, 40)).split())

    findings = []
    ref_attributes = _attribute_claims(reference)
    answer_attributes = _attribute_claims(response)
    disagreements = [
        (entity, actual, ref_attributes[entity])
        for entity, actual in answer_attributes.items()
        if entity in ref_attributes and ref_attributes[entity] != actual
    ]
    for entity, actual, expected in disagreements[:3]:
        observation = read(f"Look at the image. What color is the handle of the {entity}? Answer one color, or unknown.")
        if _single_value("màu sắc", _normalize(observation)) == expected:
            findings.append({
                "detector_id": detector_id, "verdict": "contradicted",
                "claim": f"Câu trả lời mô tả tay cầm của {entity} có màu {actual}.",
                "evidence": f"Đọc riêng tay cầm của {entity}: «{observation}». Tham chiếu «{expected}», câu trả lời «{actual}».",
            })
    if findings:
        return findings

    scope = _scope(query)
    claim = f"Kiểm tra {scope} trong câu trả lời: {response}" if scope else response
    if scope is None:
        return [{
            "detector_id": detector_id, "claim": claim, "verdict": "uncertain",
            "evidence": "Chưa tách được chi tiết đủ rõ để xác minh từ câu trả lời và tham chiếu.",
        }]
    observation = read(
        "Look at the image. Answer the question with the shortest factual answer. "
        "If you cannot see the answer, say unknown. Question: " + question
    )
    observed = _extract(scope, observation, query)
    expected = _extract(scope, reference, query)
    actual = _extract(scope, response, query)
    evidence = f"Lần đọc ảnh riêng trả lời: «{observation or 'không có kết quả'}»."
    verdict = "uncertain"
    if observed is not None and observed == expected and actual is not None:
        verdict = "supported" if actual == observed else "contradicted"
        evidence += f" Chi tiết đối chiếu ({scope}): ảnh «{observed}», câu trả lời «{actual}», tham chiếu «{expected}»."
        if verdict == "contradicted" and scope == "số lượng" and _PARTIAL_VISIBILITY.search(_normalize(response + " " + reference)):
            verdict = "uncertain"
            evidence += " Cần kiểm tra quy ước đếm vật thể khuất hoặc bị cắt khung."
    elif observed is not None and expected is not None and observed != expected:
        evidence += f" Đọc ảnh «{observed}» khác với tham chiếu «{expected}» về {scope}."
    else:
        evidence += f" Chưa trích được giá trị đủ rõ từ ảnh, câu trả lời hoặc tham chiếu về {scope}."
    return [{"detector_id": detector_id, "claim": claim, "verdict": verdict, "evidence": evidence}]
