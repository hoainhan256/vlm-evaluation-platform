"""Conservative MMHal checks based on a fresh, answer-blind reading of the image."""

import re
from collections.abc import Callable, Mapping
from pathlib import Path

from worker.model_adapters import GenerationRequest

VISUAL_DETECTOR_ID = "d03-mmh-smolvlm2-visual-v1"
_COLORS = r"black|white|yellow|orange|red|blue|green|brown|purple|pink|gray|silver|gold"
_COUNT_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_NEGATION = re.compile(r"\b(no|not|never|without|cannot|can't|unknown|unclear|unsure|maybe|probably)\b")
_EMPTY_PERSON = re.compile(r"\b(no one|no (?:person|people|human)|nobody|not (?:a|any) (?:person|people))\b")
_PERSON = re.compile(r"\b(?:someone|somebody|a (?:person|man|woman|child|boy|girl)|people)\b")


def _facet(question: str) -> str | None:
    text = question.strip().lower()
    if re.search(r"\bcolou?r\b", text):
        return "màu sắc"
    if text.startswith("who "):
        return "người xuất hiện"
    if text.startswith("how many "):
        return "số lượng"
    if text.startswith(("which ", "where ")):
        return "vị trí"
    if re.match(r"^(is|are|do|does|did|can|has|have)\b", text):
        return "có hay không"
    return None


def _single_value(facet: str, answer: str) -> str | None:
    text = " ".join(answer.strip().lower().split()).replace("grey", "gray")
    if re.search(r"\b(unknown|unclear|unsure|maybe|probably|cannot|can't|not sure)\b", text):
        return None
    if facet == "người xuất hiện":
        if _EMPTY_PERSON.search(text) and not re.search(r"\b(but|however|except)\b", text):
            return "không có người"
        if not _NEGATION.search(text) and _PERSON.search(text):
            return "có người"
        return None
    if facet == "có hay không":
        # Do not mistake a negated or qualified explanation for its first word.
        if re.fullmatch(r"(yes|no)[.!]?", text):
            return text.rstrip(".!")
        return None
    if _NEGATION.search(text):
        return None
    if facet == "màu sắc":
        # Color is a facet of the requested object, not any incidental detail in the answer.
        values = set(re.findall(rf"\b({_COLORS})\b", text))
    elif facet == "vị trí":
        values = set(re.findall(r"\b(left|right)\b", text))
    else:
        pattern = "|".join(_COUNT_WORDS)
        tokens = re.findall(rf"\b(\d{{1,3}}|{pattern})\b", text)
        values = {str(int(token)) if token.isdigit() else str(_COUNT_WORDS[token]) for token in tokens}
    return next(iter(values)) if len(values) == 1 else None


def check_visual_answer(
    sample: Mapping,
    image_path: Path,
    observe: Callable[[GenerationRequest], str],
    *,
    detector_id: str = VISUAL_DETECTOR_ID,
) -> list[dict[str, str]]:
    """Check a simple answer facet. A decisive verdict needs agreement with the reference."""
    question = sample["question"]
    response = sample["response"].strip()
    reference = sample.get("reference") or ""
    prompt = (
        "Look at the image. Answer the question with the shortest factual answer. "
        "If you cannot see the answer, say unknown. Question: " + question
    )
    observation = " ".join(observe(GenerationRequest(sample["sample_id"], prompt, image_path, 40)).split())
    facet = _facet(question)
    claim = f"Kiểm tra {facet} trong câu trả lời: {response}" if facet else response
    verdict = "uncertain"
    evidence = f"Lần đọc ảnh riêng trả lời: «{observation or 'không có kết quả'}»."
    if facet:
        observed = _single_value(facet, observation)
        expected = _single_value(facet, reference)
        actual = _single_value(facet, response)
        if observed is not None and observed == expected and actual is not None:
            verdict = "supported" if actual == observed else "contradicted"
            evidence += f" Chi tiết đối chiếu ({facet}): ảnh «{observed}», câu trả lời «{actual}», tham chiếu «{expected}»."
        else:
            evidence += " Kết quả đọc ảnh, câu trả lời và tham chiếu chưa đủ rõ để đối chiếu cùng một chi tiết."
    else:
        evidence += " Câu hỏi nằm ngoài các dạng chi tiết mà pilot có thể đối chiếu chắc chắn."
    return [{"detector_id": detector_id, "claim": claim, "verdict": verdict, "evidence": evidence}]
