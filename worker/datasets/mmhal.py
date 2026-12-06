"""MMHal-Bench dataset adapter."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any, Sequence
from urllib.parse import urlparse

from .base import (
    BaseDatasetAdapter,
    DatasetDescriptor,
    DatasetInfo,
    DatasetSample,
    DatasetValidationError,
    LoadedDataset,
    apply_scope_filter,
    compute_source_revision,
    resolve_image_path,
    validate_relative_ref,
)
from .io import read_records_utf8

MMHAL_DESCRIPTOR = DatasetDescriptor(
    id="mmhal",
    label="MMHal-Bench",
    supports_text_only=False,
    strategies=(),
    default_subpath="datasets/mmhal/response_template.json",
)


def _parse_int_id(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _derive_mmhal_sample_ids(rows: list[dict[str, Any]]) -> list[str]:
    numeric_ids: set[int] = set()
    for row in rows:
        raw_sid = row.get("sample_id")
        if raw_sid is not None and str(raw_sid).strip():
            continue
        parsed = _parse_int_id(row.get("id"))
        if parsed is not None:
            numeric_ids.add(parsed)

    offset_zero = 1 if (0 in numeric_ids) else 0
    sample_ids: list[str] = []
    for idx, row in enumerate(rows):
        raw_sid = row.get("sample_id")
        if raw_sid is not None and str(raw_sid).strip():
            sample_ids.append(str(raw_sid).strip())
            continue
        raw_id = row.get("id")
        parsed = _parse_int_id(raw_id)
        if parsed is not None:
            one_based = parsed + offset_zero
            if one_based < 1:
                raise DatasetValidationError(f"Invalid MMHal numeric id {raw_id!r} at index {idx}")
            sample_ids.append(f"mmhal-{one_based:03d}")
            continue
        if isinstance(raw_id, str) and raw_id.strip():
            sample_ids.append(raw_id.strip())
            continue
        sample_ids.append(f"mmhal-{idx + 1:03d}")
    return sample_ids


def _extract_mmhal_image_rel(row: dict[str, Any], sample_id: str) -> str:
    candidates: list[str] = []
    for key in ("image_filename", "image_path", "image_ref"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            candidates.append(val.strip())

    image_src = row.get("image_src") or row.get("image_source")
    if isinstance(image_src, str) and image_src.strip():
        parsed_path = urlparse(image_src.strip()).path
        url_name = PurePosixPath(parsed_path).name
        if url_name:
            candidates.append(url_name)

    raw_image = row.get("image")
    if isinstance(raw_image, str) and raw_image.strip():
        token = raw_image.strip()
        if not (token.startswith("sample_") and "." not in token):
            candidates.append(token)

    for candidate in candidates:
        if candidate.lower().startswith(("http://", "https://")):
            continue
        clean = validate_relative_ref(candidate)
        for prefix in ("datasets/mmhal/images/", "mmhal/images/", "images/"):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
                break
        if clean:
            return clean

    raise DatasetValidationError(f"Cannot determine image filename for MMHal sample {sample_id}")


def _extract_reference(row: dict[str, Any], sample_id: str) -> str | None:
    for key in ("gt_answer", "ground_truth", "ground_truth_answer", "reference"):
        val = row.get(key)
        if isinstance(val, bool):
            raise DatasetValidationError(
                f"Boolean {key} is invalid in MMHal sample {sample_id}"
            )
        if val is not None:
            text = str(val).strip()
            if text:
                return text
    return None


class MMHalDatasetAdapter(BaseDatasetAdapter):
    """Dataset adapter for MMHal-Bench (96-question VLM hallucination benchmark)."""

    descriptor = MMHAL_DESCRIPTOR

    def load_dataset(
        self,
        source_path: Path,
        *,
        artifact_root: Path | None = None,
        image_dir: Path | None = None,
        sample_ids: Sequence[str] | None = None,
        offset: int = 0,
        limit: int | None = None,
        require_images: bool = False,
        revision: str | None = None,
        strategies: Sequence[str] | None = None,
        **_: Any,
    ) -> LoadedDataset:
        if strategies is not None:
            raise DatasetValidationError("MMHal-Bench does not support strategies filter")
        src = Path(source_path)
        rows = read_records_utf8(src)
        derived_ids = _derive_mmhal_sample_ids(rows)
        indexed = list(zip(range(len(rows)), derived_ids, rows))

        selected = apply_scope_filter(
            indexed,
            key_fn=lambda entry: entry[1],
            sample_ids=sample_ids,
            offset=offset,
            limit=limit,
        )

        if require_images and image_dir is None and artifact_root is None:
            raise DatasetValidationError(
                "require_images=True requires either artifact_root or image_dir"
            )

        resolved_img_root: Path | None = None
        if require_images:
            resolved_img_root = (
                Path(image_dir).resolve()
                if image_dir is not None
                else Path(artifact_root).resolve()  # type: ignore[union-attr]
            )

        samples: list[DatasetSample] = []
        for idx, sid, row in selected:
            question = row.get("question")
            if not isinstance(question, str) or not question.strip():
                raise DatasetValidationError(f"Missing question in MMHal sample {sid}")

            rel_img = _extract_mmhal_image_rel(row, sid)
            image_ref = f"datasets/mmhal/images/{rel_img}"

            if image_dir is not None:
                image_path: Path | None = resolve_image_path(
                    rel_img,
                    root_dir=Path(image_dir),
                    resolved_root=resolved_img_root,
                    require_exists=require_images,
                )
            elif artifact_root is not None:
                image_path = resolve_image_path(
                    image_ref,
                    root_dir=Path(artifact_root),
                    resolved_root=resolved_img_root,
                    require_exists=require_images,
                )
            else:
                image_path = None

            metadata: dict[str, Any] = {"source_index": idx}
            for key in ("question_type", "question_topic", "image_id"):
                val = row.get(key)
                if val is not None and str(val).strip():
                    metadata[key] = str(val).strip()

            img_content = row.get("image_content")
            if img_content is not None:
                if not isinstance(img_content, list) or not all(
                    isinstance(x, str) for x in img_content
                ):
                    raise DatasetValidationError(
                        f"MMHal image_content must be a list of strings in {sid}"
                    )
                metadata["image_content"] = list(img_content)

            img_src = row.get("image_src") or row.get("image_source")
            if isinstance(img_src, str) and img_src.strip():
                metadata["image_src"] = img_src.strip()

            samples.append(
                DatasetSample(
                    sample_id=sid,
                    question=question.strip(),
                    image_ref=image_ref,
                    image_path=image_path,
                    reference=_extract_reference(row, sid),
                    metadata=metadata,
                )
            )

        resolved_revision = revision if revision is not None else compute_source_revision([src])
        info = DatasetInfo(
            id=self.descriptor.id,
            label=self.descriptor.label,
            revision=resolved_revision,
        )
        return LoadedDataset(info=info, samples=samples)
