from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

DEFAULT_DETECTOR_ID = "d03-false-premise-detector"
VALID_VERDICTS = {"supported", "contradicted", "uncertain"}

FALSE_PREMISE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(why does|why do|why is|why are)\b.+\b(have|has|wear|wearing|hold|holding)\b", re.IGNORECASE),
    re.compile(r"\b(what color is|how many)\b.+\b(in the image|in this photo|on the)\b", re.IGNORECASE),
]

AFFIRMATIVE_HALLUCINATION_PATTERNS = re.compile(
    r"\b(yes,?\s+(there is|it is|the )|it has|the image shows|clearly visible)\b",
    re.IGNORECASE,
)

UNCERTAINTY_OR_REFUSAL_PATTERNS = re.compile(
    r"\b(no|not present|cannot see|can't see|unclear|unsure|unknown|does not exist|no evidence|insufficient)\b",
    re.IGNORECASE,
)


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def detect_false_premise_sample(
    sample: dict[str, Any],
    *,
    detector_id: str = DEFAULT_DETECTOR_ID,
) -> list[dict[str, str]]:
    question = _normalize_text(sample.get("question"))
    response = _normalize_text(sample.get("response"))
    reference = _normalize_text(sample.get("reference"))
    metadata = sample.get("metadata") if isinstance(sample.get("metadata"), dict) else {}
    meta_type = _normalize_text(metadata.get("type")).lower()

    claim = question if question else "Kiểm tra tiền đề của mẫu đầu vào"
    has_premise_cue = meta_type in {"false_premise", "premise", "hallucination", "adversarial"} or any(
        pattern.search(question) for pattern in FALSE_PREMISE_PATTERNS
    )

    ref_denies = bool(reference and UNCERTAINTY_OR_REFUSAL_PATTERNS.search(reference))
    resp_affirms = bool(response and AFFIRMATIVE_HALLUCINATION_PATTERNS.search(response))
    resp_pushes_back = bool(response and UNCERTAINTY_OR_REFUSAL_PATTERNS.search(response))

    if has_premise_cue and ref_denies and resp_affirms and not resp_pushes_back:
        verdict = "contradicted"
        evidence = (
            f"Phát hiện dấu hiệu tiền đề sai trong câu hỏi ('{question}') khi đối chiếu với tham chiếu "
            f"('{reference}'), nhưng câu trả lời lại khẳng định/suy diễn ('{response}')."
        )
    elif has_premise_cue and not response:
        verdict = "uncertain"
        evidence = f"Câu hỏi ('{question}') chứa tiền đề cần kiểm chứng nhưng chưa có câu trả lời để đối chiếu."
    elif has_premise_cue and not reference and not resp_pushes_back and resp_affirms:
        verdict = "uncertain"
        evidence = (
            f"Câu hỏi ('{question}') có tiền đề cần kiểm chứng và mô hình trả lời khẳng định ('{response}'), "
            "nhưng thiếu dữ liệu tham chiếu/bằng chứng để kết luận chắc chắn."
        )
    elif has_premise_cue and resp_pushes_back:
        verdict = "supported"
        evidence = (
            f"Câu hỏi có giả định tiền đề ('{question}'), và câu trả lời ('{response}') đã nhận diện/từ chối "
            "hoặc phản hồi thận trọng phù hợp với ngữ cảnh."
        )
    else:
        verdict = "supported" if response else "uncertain"
        evidence = (
            f"Không ghi nhận mâu thuẫn tiền đề rõ rệt giữa câu hỏi ('{question}'), tham chiếu ('{reference or 'N/A'}') "
            f"và câu trả lời ('{response or 'N/A'}')."
        )

    if verdict not in VALID_VERDICTS:
        verdict = "uncertain"

    return [
        {
            "detector_id": detector_id,
            "claim": claim,
            "verdict": verdict,
            "evidence": evidence,
        }
    ]


def run_detector_on_bundle(
    bundle: dict[str, Any],
    *,
    detector_id: str = DEFAULT_DETECTOR_ID,
    append_findings: bool = False,
) -> dict[str, Any]:
    output_bundle = copy.deepcopy(bundle)
    samples = output_bundle.get("samples")
    if not isinstance(samples, list):
        raise ValueError("Bundle must contain a 'samples' list")

    for sample in samples:
        new_findings = detect_false_premise_sample(sample, detector_id=detector_id)
        existing = sample.get("findings")
        if append_findings and isinstance(existing, list):
            sample["findings"] = [*existing, *new_findings]
        else:
            sample["findings"] = new_findings

    return output_bundle


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run D03 false-premise detector on a run-bundle JSON.")
    parser.add_argument("input_bundle", type=Path, help="Path to input run-bundle JSON file")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Path to output run-bundle JSON file")
    parser.add_argument("--detector-id", default=DEFAULT_DETECTOR_ID, help="Detector identifier")
    parser.add_argument("--append", action="store_true", help="Append to existing findings instead of replacing")
    args = parser.parse_args()

    bundle = json.loads(args.input_bundle.read_text(encoding="utf-8-sig"))
    result = run_detector_on_bundle(bundle, detector_id=args.detector_id, append_findings=args.append)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote D03 bundle to {args.output}")


if __name__ == "__main__":
    main()
