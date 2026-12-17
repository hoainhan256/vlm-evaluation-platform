"""Limited English claim verification, inspired by FaithScore. Preserve D03 v2 for D05."""
import re

from worker.model_adapters import GenerationRequest
from .visual import _COLORS, _single_value
from .visual_v2 import _extract, _normalize, _scope, check_visual_answer

_COLOR_SENTENCE = re.compile(
    rf"(?:the |a |an )?([a-z]{{2,30}}) (?:is|are) ({_COLORS})"
)
_SKIP = {"it", "they", "this", "that", "one", "there", "these", "those", "what"}


def colors(text):
    """Keep only simple, unambiguous, affirmative color sentences."""
    by_entity = {}
    for clause in re.split(r"[.;!\n]+", _normalize(text)):
        match = _COLOR_SENTENCE.fullmatch(clause.strip())
        if match and match[1] not in _SKIP:
            by_entity.setdefault(match[1], set()).add(match[2])
    return {k: next(iter(v)) for k, v in by_entity.items() if len(v) == 1}


def check_claims(sample, path, observe, *, detector_id):
    def read(prompt):
        return " ".join(observe(GenerationRequest(sample["sample_id"], prompt, path, 40)).split())

    def finding(claim, verdict, evidence):
        return dict(detector_id=detector_id, claim=claim, verdict=verdict, evidence=evidence)

    reference = sample.get("reference") or ""
    expected = colors(reference)
    results = []
    for entity, answer in list(colors(sample["response"]).items())[:3]:
        raw = read(f"What color is the {entity} in the image? Answer one color or unknown.")
        observed = _single_value("màu sắc", raw)
        target = expected.get(entity)
        verdict = "uncertain"
        if observed and target == observed:
            verdict = "supported" if answer == observed else "contradicted"
        results.append(finding(f"{entity} — {answer}", verdict,
                               f"Đọc ảnh riêng «{raw}». Màu trong tham chiếu «{target or 'chưa tách được'}»."))
    if reference:
        scope = _scope(_normalize(sample["question"]))
        if not results or (scope and scope != "màu sắc"):
            results.extend(check_visual_answer(sample, path, observe, detector_id=detector_id))
    elif not results:
        query = _normalize(sample["question"])
        scope = _scope(query)
        evidence = "Thiếu tham chiếu độc lập."
        if scope:
            raw = read("Answer briefly using the image, or say unknown. " + sample["question"])
            actual = _extract(scope, sample["response"], query)
            observed = _extract(scope, raw, query)
            signal = "Chưa tách được giá trị."
            if actual and observed:
                signal = "Hai lần đọc khác nhau." if actual != observed else "Hai lần đọc trùng nhau."
            evidence += f" Đọc ảnh riêng «{raw}». {signal}"
        results.append(finding(sample["response"].strip(), "uncertain", evidence))
    return results
