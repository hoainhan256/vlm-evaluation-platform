"""Tier 3 OCR evidence for HallusionBench text/number subsets using independent CPU OCR."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import argparse
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
from importlib import metadata as importlib_metadata
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
from typing import Any, Protocol

from .schemas import (
    HallusionSchemaError,
    atomic_write_json,
    guard_distinct_paths,
    read_jsonl,
    validate_contract_a_record,
    write_jsonl,
)
from .tier1 import analyze_record

OCR_CACHE_SCHEMA_VERSION = "1.0"
OCR_DETECTOR_ID = "hb-ocr-evidence"
MIN_OCR_CONFIDENCE = 0.65
MIN_SHORT_SIDE = 400
ALLOWED_SUBCATEGORIES = frozenset({"ocr", "table"})

_SUPERSCRIPT_TRANSLATION = str.maketrans({"²": "2", "³": "3"})
_THOUSANDS_SEPARATOR_RE = re.compile(r"(?<=\d),(?=\d)")
_QUOTED_PATTERNS = (
    re.compile(r'"([^"\r\n]{1,200})"'),
    re.compile(r"“([^”\r\n]{1,200})”"),
    re.compile(r"(?<!\w)'([^'\r\n]{1,200})'(?!\w)"),
    re.compile(r"(?<!\w)‘([^’\r\n]{1,200})’(?!\w)"),
)
_NUMBER_PATTERN = r"[-+]?\d[\d,]*(?:\.\d+)?"
_NUMBER_TOKEN = rf"(?<![A-Za-z0-9_.^]){_NUMBER_PATTERN}(?![A-Za-z0-9_])"
_NUMBER_RE = re.compile(_NUMBER_TOKEN)
_DIRECT_NUMBER_RE = re.compile(
    r"\b(?:read|say|says|show|shows|display|displays|contain|contains|equal|equals)\b"
    rf"[^?]{{0,40}}?({_NUMBER_TOKEN})",
    re.IGNORECASE,
)
_DESCRIPTOR_NUMBER_RE = re.compile(
    r"\b(?:is|are|equals?)\s+(?:the\s+)?(?:number|value|price|total|amount)\s*"
    rf"({_NUMBER_TOKEN})",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|without|missing|absent|different|neither|nor)\b|n't\b",
    re.IGNORECASE,
)
_COMPARISON_PATTERNS = (
    (
        re.compile(
            rf"\bis\s+({_NUMBER_TOKEN})\s+"
            r"(larger|greater|bigger|higher|smaller|less|lower)\s+than\s+"
            rf"({_NUMBER_TOKEN})",
            re.IGNORECASE,
        ),
        {
            "larger": ">",
            "greater": ">",
            "bigger": ">",
            "higher": ">",
            "smaller": "<",
            "less": "<",
            "lower": "<",
        },
    ),
    (
        re.compile(
            rf"\bare\s+({_NUMBER_TOKEN})\s+and\s+({_NUMBER_TOKEN})\s+equal\b",
            re.IGNORECASE,
        ),
        {},
    ),
)


class OcrDependencyError(RuntimeError):
    """Raised when a real OCR or image-preprocessing dependency is unavailable."""


@dataclass(frozen=True, slots=True)
class OcrLine:
    text: str
    confidence: float
    bbox: Any


class OcrBackend(Protocol):
    name: str
    version: str

    def extract(self, image_path: Path) -> list[OcrLine]:
        """Extract OCR lines from one image path."""


class RapidOcrBackend:
    """Lazy rapidocr-onnxruntime adapter; construction never imports the engine."""

    name = "rapidocr-onnxruntime"

    def __init__(self, engine_factory: Callable[[], Any] | None = None) -> None:
        self._engine_factory = engine_factory
        self._engine: Any | None = None

    @property
    def version(self) -> str:
        try:
            return importlib_metadata.version("rapidocr-onnxruntime")
        except importlib_metadata.PackageNotFoundError:
            return "unknown"

    def _get_engine(self) -> Any:
        if self._engine is None:
            if self._engine_factory is not None:
                self._engine = self._engine_factory()
            else:
                try:
                    from rapidocr_onnxruntime import RapidOCR
                except ImportError as exc:
                    raise OcrDependencyError(
                        "rapidocr-onnxruntime is required for real OCR; "
                        "install it with `pip install rapidocr-onnxruntime`"
                    ) from exc
                self._engine = RapidOCR()
        return self._engine

    def extract(self, image_path: Path) -> list[OcrLine]:
        result, _elapsed = self._get_engine()(str(image_path))
        if result is None:
            return []
        lines: list[OcrLine] = []
        for item in result:
            if not isinstance(item, Sequence) or len(item) < 3:
                raise ValueError(f"Unexpected RapidOCR result item: {item!r}")
            box, text, confidence = item[0], item[1], item[2]
            score = float(confidence)
            if not math.isfinite(score):
                raise ValueError("RapidOCR returned a non-finite confidence")
            lines.append(OcrLine(str(text), score, box))
        return lines


def normalize_ocr_text(text: Any) -> str:
    """Normalize text for direct equality/substring evidence checks."""
    normalized = str(text).casefold().translate(_SUPERSCRIPT_TRANSLATION)
    normalized = re.sub(r"\^\s*([23])", r"\1", normalized)
    normalized = _THOUSANDS_SEPARATOR_RE.sub("", normalized)
    return re.sub(r"\s+", "", normalized)


def _normalize_for_numbers(text: Any) -> str:
    """Normalize exponents and thousands separators while keeping whitespace."""
    normalized = str(text).casefold().translate(_SUPERSCRIPT_TRANSLATION)
    normalized = re.sub(r"\^\s*([23])", r"\1", normalized)
    return _THOUSANDS_SEPARATOR_RE.sub("", normalized)


def _numbers_in_text(text: Any, *, collapse_whitespace: bool) -> set[Decimal]:
    normalized = _normalize_for_numbers(text)
    if collapse_whitespace:
        normalized = re.sub(r"\s+", "", normalized)
    values: set[Decimal] = set()
    for token in _NUMBER_RE.findall(normalized):
        parsed = _decimal(token)
        if parsed is not None:
            values.add(parsed)
    return values


def _strict_numbers(text: Any) -> set[Decimal]:
    """Numbers separated by whitespace stay separate, so '100  50' is never '10050'."""
    return _numbers_in_text(text, collapse_whitespace=False)


def _collapsed_numbers(text: Any) -> set[Decimal]:
    """Numbers after whitespace removal, used only to detect ambiguous matches."""
    return _numbers_in_text(text, collapse_whitespace=True)


def question_is_negated(question: str) -> bool:
    """Report whether a question uses negation or contrast wording."""
    return _NEGATION_RE.search(str(question)) is not None


def _comparison_claim(question: str) -> dict[str, str] | None:
    for pattern, operators in _COMPARISON_PATTERNS:
        match = pattern.search(str(question))
        if match is None:
            continue
        left = normalize_ocr_text(match.group(1))
        right = normalize_ocr_text(match.group(3 if operators else 2))
        operator = "==" if not operators else operators[match.group(2).casefold()]
        return {"kind": "comparison", "left": left, "operator": operator, "right": right}
    return None


def extract_question_targets(question: str) -> list[str]:
    """Extract only explicit quoted strings or direct equality/show numeric targets."""
    if _comparison_claim(question) is not None:
        return []
    targets: list[str] = []
    remaining = str(question)
    for pattern in _QUOTED_PATTERNS:
        for match in pattern.finditer(remaining):
            target = normalize_ocr_text(match.group(1))
            if target and target not in targets:
                targets.append(target)
        remaining = pattern.sub(" ", remaining)
    for number_pattern in (_DIRECT_NUMBER_RE, _DESCRIPTOR_NUMBER_RE):
        for match in number_pattern.finditer(remaining):
            target = normalize_ocr_text(match.group(1))
            if target and target not in targets:
                targets.append(target)
    return targets


def extract_question_claim(question: str) -> dict[str, Any] | None:
    """Return one conservative OCR-checkable claim, or None when evidence is too implicit."""
    if question_is_negated(question):
        return None
    comparison = _comparison_claim(question)
    if comparison is not None:
        return comparison
    targets = extract_question_targets(question)
    if not targets:
        return None
    if len(targets) > 1:
        return {"kind": "multiple", "targets": targets}
    return {"kind": "presence", "target": targets[0]}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


_IMAGE_REF_PREFIXES = (
    "datasets/hallusionbench/images/",
    "hallusionbench/images/",
    "images/",
)
_IMAGE_SUFFIX_FALLBACKS = (".png", ".PNG")


def _candidate_image_refs(image_ref: str) -> list[str]:
    """Return the reference as written plus versions without known dataset prefixes."""
    normalized = image_ref.replace("\\", "/").lstrip("/")
    candidates = [normalized]
    lowered = normalized.lower()
    for prefix in _IMAGE_REF_PREFIXES:
        if lowered.startswith(prefix):
            candidates.append(normalized[len(prefix) :])
    return candidates


def _resolve_image(image_ref: Any, image_root: Path) -> Path:
    """Resolve an image reference under root, tolerating prefixes and .png/.PNG case."""
    if not isinstance(image_ref, str) or not image_ref.strip():
        raise ValueError("image_missing")
    root = Path(image_root).resolve()
    for candidate_ref in _candidate_image_refs(image_ref):
        candidate = (root / candidate_ref).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError("image_path_escapes_root")
        if candidate.is_file():
            return candidate
        for suffix in _IMAGE_SUFFIX_FALLBACKS:
            alternative = candidate.with_suffix(suffix)
            if alternative == candidate:
                continue
            resolved_alternative = alternative.resolve()
            if not resolved_alternative.is_relative_to(root):
                raise ValueError("image_path_escapes_root")
            if resolved_alternative.is_file():
                return resolved_alternative
    raise ValueError("image_missing")


def _png_short_side(image_path: Path) -> int | None:
    """Read PNG dimensions from the IHDR chunk without any third-party library."""
    try:
        with Path(image_path).open("rb") as handle:
            header = handle.read(24)
    except OSError:
        return None
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        return None
    width, height = struct.unpack(">II", header[16:24])
    return min(width, height)


def _prepare_image(image_path: Path, cache_dir: Path, image_sha256: str) -> Path:
    """Upscale small images 2x with Lanczos without mutating the source image."""
    short_side = _png_short_side(image_path)
    if short_side is not None and short_side >= MIN_SHORT_SIDE:
        # Large PNGs need no preprocessing, so Pillow is never imported for them.
        return image_path
    try:
        from PIL import Image
    except ImportError as exc:
        raise OcrDependencyError("Pillow is required for OCR image preprocessing") from exc
    with Image.open(image_path) as image:
        if min(image.size) >= MIN_SHORT_SIDE:
            return image_path
        resized = image.resize(
            (image.width * 2, image.height * 2),
            resample=Image.Resampling.LANCZOS,
        )
    processed_dir = Path(cache_dir) / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    target = processed_dir / f"{image_sha256}_2x.png"
    if target.is_file():
        return target
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=processed_dir,
            prefix=f".{image_sha256[:16]}.",
            suffix=".png",
            delete=False,
        ) as handle:
            tmp_name = handle.name
        resized.save(tmp_name, format="PNG")
        os.replace(tmp_name, target)
        tmp_name = None
    finally:
        if tmp_name is not None and Path(tmp_name).exists():
            Path(tmp_name).unlink()
    return target


def _backend_metadata(backend: Any) -> dict[str, str]:
    return {
        "name": str(getattr(backend, "name", backend.__class__.__name__)),
        "version": str(getattr(backend, "version", "unknown")),
    }


def _cache_path(cache_dir: Path, image_sha256: str) -> Path:
    return Path(cache_dir) / f"{image_sha256}.json"


def _load_cache(
    path: Path,
    *,
    image_sha256: str,
    backend: Mapping[str, str],
) -> tuple[list[OcrLine] | None, str | None]:
    if not path.is_file():
        return None, None
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        valid = (
            isinstance(payload, Mapping)
            and payload.get("schema_version") == OCR_CACHE_SCHEMA_VERSION
            and payload.get("image_sha256") == image_sha256
            and payload.get("backend") == dict(backend)
            and isinstance(payload.get("lines"), list)
        )
        if not valid:
            return None, "refreshed"
        lines: list[OcrLine] = []
        for item in payload["lines"]:
            if not isinstance(item, Mapping):
                return None, "refreshed"
            confidence = item.get("confidence")
            if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
                return None, "refreshed"
            if not math.isfinite(float(confidence)):
                return None, "refreshed"
            lines.append(OcrLine(str(item.get("text", "")), float(confidence), item.get("bbox")))
        return lines, "hit"
    except (OSError, ValueError, TypeError):
        return None, "refreshed"


def _write_cache(
    path: Path,
    *,
    image_sha256: str,
    backend: Mapping[str, str],
    lines: Sequence[OcrLine],
) -> None:
    atomic_write_json(
        path,
        {
            "schema_version": OCR_CACHE_SCHEMA_VERSION,
            "image_sha256": image_sha256,
            "backend": dict(backend),
            "preprocessing": {
                "upscale": "2x-lanczos",
                "minimum_short_side": MIN_SHORT_SIDE,
            },
            "lines": [
                {"text": line.text, "confidence": line.confidence, "bbox": line.bbox}
                for line in lines
            ],
        },
    )


def _extract_lines(
    image_path: Path,
    *,
    image_sha256: str,
    backend: Any,
    cache_dir: Path,
) -> tuple[list[OcrLine], str]:
    backend_meta = _backend_metadata(backend)
    path = _cache_path(cache_dir, image_sha256)
    cached, status = _load_cache(path, image_sha256=image_sha256, backend=backend_meta)
    if cached is not None:
        return cached, str(status)
    prepared = _prepare_image(image_path, cache_dir, image_sha256)
    lines = list(backend.extract(prepared))
    _write_cache(path, image_sha256=image_sha256, backend=backend_meta, lines=lines)
    return lines, status or "miss"


def _base_result(record: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "run_id": record["run_id"],
        "sample_id": record["sample_id"],
        "subcategory": record["subcategory"],
        "visual_input": record["visual_input"],
        "status": "uncertain",
        "verdict": "uncertain",
        "ocr_conflict_signal": 0,
        "reasons": [],
        "skip_reason": None,
        "cache_status": None,
        "targets": [],
        "evidence_lines": [],
        "finding": None,
    }


def _evidence_text(lines: Sequence[OcrLine]) -> str:
    return " | ".join(
        "text={text}; confidence={confidence:.2f}; bbox={bbox}".format(
            text=json.dumps(line.text, ensure_ascii=False),
            confidence=line.confidence,
            bbox=json.dumps(line.bbox, ensure_ascii=False),
        )
        for line in lines
    )


def _decimal(value: str) -> Decimal | None:
    try:
        parsed = Decimal(value)
    except InvalidOperation:
        return None
    return parsed if parsed.is_finite() else None


def _evaluate_comparison(
    claim: Mapping[str, str],
    lines: Sequence[OcrLine],
) -> tuple[bool | None, list[OcrLine], str | None]:
    left = _decimal(claim["left"])
    right = _decimal(claim["right"])
    if left is None or right is None:
        return None, [], "invalid_comparison_operand"
    left_lines: list[OcrLine] = []
    right_lines: list[OcrLine] = []
    for line in lines:
        numbers = _strict_numbers(line.text)
        if left in numbers:
            left_lines.append(line)
        if right in numbers:
            right_lines.append(line)
    if not left_lines or not right_lines:
        return None, [], "comparison_operands_not_found"
    if claim["operator"] == ">":
        truth = left > right
    elif claim["operator"] == "<":
        truth = left < right
    else:
        truth = left == right
    evidence: list[OcrLine] = []
    for line in lines:
        if line in left_lines or line in right_lines:
            evidence.append(line)
    return truth, evidence, None


def detect_ocr(
    records_a: Sequence[Mapping[str, Any]],
    backend: Any,
    cache_dir: Path,
    *,
    image_root: Path,
) -> list[dict[str, Any]]:
    """Run conservative OCR evidence checks; ground truth is never accepted or read."""
    cache_dir = Path(cache_dir)
    results: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for record in records_a:
        validated = validate_contract_a_record(record)
        key = (validated["run_id"], validated["sample_id"])
        if key in seen:
            raise ValueError(f"Duplicate Contract A sample in OCR input: {key}")
        seen.add(key)
        result = _base_result(validated)

        if validated["visual_input"] not in {1, 2}:
            result.update(
                status="skipped",
                skip_reason="visual_input_out_of_scope",
                reasons=["visual_input_out_of_scope"],
            )
            results.append(result)
            continue
        if validated["subcategory"] not in ALLOWED_SUBCATEGORIES:
            result.update(
                status="skipped",
                skip_reason="subcategory_out_of_scope",
                reasons=["subcategory_out_of_scope"],
            )
            results.append(result)
            continue

        tier1 = analyze_record(validated)
        if not tier1["eligible"]:
            result.update(status="excluded", reasons=list(tier1["exclusion_reasons"]))
            results.append(result)
            continue

        if question_is_negated(validated["question"]):
            result["reasons"] = ["negated_question"]
            results.append(result)
            continue

        claim = extract_question_claim(validated["question"])
        if claim is None:
            result["reasons"] = ["no_explicit_target"]
            results.append(result)
            continue
        if claim["kind"] == "multiple":
            result["targets"] = list(claim["targets"])
            result["reasons"] = ["multiple_targets"]
            results.append(result)
            continue
        result["targets"] = (
            [claim["target"]]
            if claim["kind"] == "presence"
            else [claim["left"], claim["right"]]
        )

        try:
            image_path = _resolve_image(validated["image_ref"], Path(image_root))
        except ValueError as exc:
            result["reasons"] = [str(exc)]
            results.append(result)
            continue
        actual_sha256 = _sha256_file(image_path)
        if validated["image_sha256"] is None:
            result["reasons"] = ["missing_image_sha256"]
            results.append(result)
            continue
        if actual_sha256 != validated["image_sha256"]:
            result["reasons"] = ["image_sha256_mismatch"]
            results.append(result)
            continue

        try:
            lines, cache_status = _extract_lines(
                image_path,
                image_sha256=actual_sha256,
                backend=backend,
                cache_dir=cache_dir,
            )
        except OcrDependencyError:
            raise
        except Exception as exc:  # detector technical failures stay distinct from evidence
            result.update(
                status="technical_error",
                reasons=[f"ocr_backend_error:{type(exc).__name__}"],
            )
            results.append(result)
            continue
        result["cache_status"] = cache_status

        confident = [
            line
            for line in lines
            if line.confidence >= MIN_OCR_CONFIDENCE and normalize_ocr_text(line.text)
        ]
        if not confident:
            result["reasons"] = ["no_confident_ocr_evidence"]
            results.append(result)
            continue

        if claim["kind"] == "comparison":
            claim_truth, evidence_lines, comparison_reason = _evaluate_comparison(
                claim, confident
            )
            if comparison_reason is not None:
                result["reasons"] = [comparison_reason]
                results.append(result)
                continue
            claim_text = (
                f"{claim['left']} {claim['operator']} {claim['right']}"
            )
        else:
            target = claim["target"]
            target_value = _decimal(target)
            if target_value is not None:
                matched = [
                    line for line in confident if target_value in _strict_numbers(line.text)
                ]
                if not matched:
                    ambiguous = [
                        line
                        for line in confident
                        if target_value in _collapsed_numbers(line.text)
                    ]
                    if ambiguous:
                        result["reasons"] = ["numeric_match_ambiguous"]
                        results.append(result)
                        continue
                claim_text = f"explicit numeric target {target!r}"
            else:
                matched = [
                    line for line in confident if target in normalize_ocr_text(line.text)
                ]
                claim_text = f"explicit target {target!r}"
            evidence_lines = matched if matched else confident
            claim_truth = bool(matched)

        prediction = tier1["parsed_pred"]
        claim_supported = claim_truth == (prediction == "yes")
        verdict = "supported" if claim_supported else "contradicted"
        signal = -1 if verdict == "supported" else 1
        result.update(
            status="evaluated",
            verdict=verdict,
            ocr_conflict_signal=signal,
            evidence_lines=[
                {
                    "text": line.text,
                    "confidence": line.confidence,
                    "bbox": line.bbox,
                }
                for line in evidence_lines
            ],
            finding={
                "detector_id": OCR_DETECTOR_ID,
                "claim": f"OCR evidence for {claim_text} is {verdict}.",
                "verdict": verdict,
                "evidence": _evidence_text(evidence_lines),
            },
        )
        results.append(result)
    return results


def main(argv: Sequence[str] | None = None, *, backend: Any | None = None) -> None:
    """Run OCR evidence detection for a Contract A JSONL file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        guard_distinct_paths([args.baseline], [args.output])
        records_a = read_jsonl(args.baseline, validator=validate_contract_a_record)
        results = detect_ocr(
            records_a,
            backend if backend is not None else RapidOcrBackend(),
            args.cache_dir,
            image_root=args.image_root,
        )
        write_jsonl(args.output, results)
    except (HallusionSchemaError, OcrDependencyError, OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
