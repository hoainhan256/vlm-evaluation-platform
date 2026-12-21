from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator, Sequence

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
from .io import iter_records_utf8

HALLUSIONBENCH_DESCRIPTOR = DatasetDescriptor(
    id="hallusionbench",
    label="HallusionBench",
    supports_text_only=True,
    strategies=(),
    default_subpath="datasets/hallusionbench/HallusionBench.json",
)

KUROSHIO_CONFLICT_FLAG = "source_label_conflict"


def is_kuroshio_conflict(
    category: str,
    subcategory: str,
    set_id: str,
    figure_id: str,
    question_id: str,
) -> bool:
    """Identify the known source-label conflict sample (VS/map/set 10/figure 2/question 1)."""
    return (
        category.strip().upper() == "VS"
        and subcategory.strip().lower() == "map"
        and str(set_id).strip() == "10"
        and str(figure_id).strip() == "2"
        and str(question_id).strip() == "1"
    )


def derive_structural_difficulty(category: str, visual_input: int) -> str | None:
    """Derive canonical HallusionBench structural difficulty when absent from source JSON."""
    cat = category.strip().upper()
    if cat == "VD":
        if visual_input == 1:
            return "easy"
        if visual_input == 2:
            return "hard"
    elif cat == "VS":
        if visual_input == 0:
            return "easy"
        if visual_input in {1, 2}:
            return "hard"
    return None


def _resolve_hb_image_path(
    relative_ref: str,
    *,
    root_dir: Path,
    resolved_root: Path | None = None,
    require_exists: bool = False,
    _dir_cache: dict[Path, tuple[dict[tuple[str, str], list[Path]], dict[str, list[Path]]]] | None = None,
) -> Path:
    """Resolve image path with case-insensitive extension/name fallback for .png/.PNG files."""
    base = Path(root_dir)
    candidate = resolve_image_path(
        relative_ref,
        root_dir=base,
        resolved_root=resolved_root,
        require_exists=False,
    )
    root_real = resolved_root if resolved_root is not None else base.resolve()

    if candidate.is_file():
        if not candidate.resolve().is_relative_to(root_real):
            raise DatasetValidationError(f"Image path escapes root directory: {relative_ref!r}")
        return candidate

    parent = candidate.parent
    if _dir_cache is not None and parent in _dir_cache:
        ext_map, name_map = _dir_cache[parent]
        matches = ext_map.get((candidate.stem, candidate.suffix.lower())) or name_map.get(candidate.name.lower()) or []
    elif parent.is_dir():
        if not parent.resolve().is_relative_to(root_real):
            raise DatasetValidationError(f"Image path escapes root directory: {relative_ref!r}")
        if _dir_cache is not None:
            ext_map: dict[tuple[str, str], list[Path]] = {}
            name_map: dict[str, list[Path]] = {}
            for entry in parent.iterdir():
                if not entry.is_file():
                    continue
                ext_map.setdefault((entry.stem, entry.suffix.lower()), []).append(entry)
                name_map.setdefault(entry.name.lower(), []).append(entry)
            _dir_cache[parent] = (ext_map, name_map)
            matches = ext_map.get((candidate.stem, candidate.suffix.lower())) or name_map.get(candidate.name.lower()) or []
        else:
            target_stem = candidate.stem
            target_suffix_lower = candidate.suffix.lower()
            target_name_lower = candidate.name.lower()
            ext_matches: list[Path] = []
            name_matches: list[Path] = []
            for entry in parent.iterdir():
                if entry.stem == target_stem and entry.suffix.lower() == target_suffix_lower:
                    if entry.is_file():
                        ext_matches.append(entry)
                elif entry.name.lower() == target_name_lower:
                    if entry.is_file():
                        name_matches.append(entry)
            matches = ext_matches if ext_matches else name_matches
    else:
        matches = []

    if len(matches) == 1:
        matched = matches[0]
        if not matched.resolve().is_relative_to(root_real):
            raise DatasetValidationError(f"Image path escapes root directory: {relative_ref!r}")
        return matched
    if len(matches) > 1:
        raise DatasetValidationError(
            f"Ambiguous case-insensitive image matches for {relative_ref!r}: "
            f"{sorted(m.name for m in matches)}"
        )

    if require_exists:
        raise DatasetValidationError(f"Required image file does not exist: {candidate}")
    return candidate


def _require_token(row: dict[str, Any], key: str, ctx: str) -> str:
    val = row.get(key)
    if val is None or isinstance(val, bool) or not str(val).strip():
        raise DatasetValidationError(f"Missing {key} in HallusionBench record at {ctx}")
    return str(val).strip()


def _parse_visual_input(raw_val: Any, ctx: str) -> int:
    if isinstance(raw_val, bool) or raw_val is None:
        raise DatasetValidationError(f"Invalid visual_input {raw_val!r} in HallusionBench at {ctx}")
    if isinstance(raw_val, int):
        parsed = raw_val
    elif isinstance(raw_val, str) and raw_val.strip().isdigit():
        parsed = int(raw_val.strip())
    else:
        raise DatasetValidationError(f"Invalid visual_input {raw_val!r} in HallusionBench at {ctx}")
    if parsed < 0:
        raise DatasetValidationError(f"visual_input must be >= 0 in HallusionBench at {ctx}")
    return parsed


def _normalize_hb_reference(row: dict[str, Any], sample_id: str) -> str | None:
    for key in ("gt_answer", "reference", "ground_truth", "label"):
        val = row.get(key)
        if val is None or isinstance(val, bool):
            if isinstance(val, bool):
                raise DatasetValidationError(
                    f"Boolean gt_answer/reference is invalid in HallusionBench sample {sample_id}"
                )
            continue
        text = str(val).strip().lower()
        if not text:
            continue
        if text in {"0", "no"}:
            return "0"
        if text in {"1", "yes"}:
            return "1"
        raise DatasetValidationError(
            f"Invalid HallusionBench gt_answer/reference {val!r} in {sample_id}; expected '0' or '1'"
        )
    return None


def _extract_hb_image_rel(row: dict[str, Any], sample_id: str) -> str:
    for key in ("filename", "image_ref", "image_path", "image"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            clean = validate_relative_ref(val.strip())
            for prefix in (
                "datasets/hallusionbench/images/",
                "hallusionbench/images/",
                "images/",
            ):
                if clean.startswith(prefix):
                    clean = clean[len(prefix) :]
                    break
            if clean:
                return clean
    raise DatasetValidationError(
        f"Missing image filename for visual HallusionBench sample {sample_id}"
    )


def try_derive_hb_sample_id(row: dict[str, Any]) -> str:
    raw_sid = row.get("sample_id")
    if raw_sid is not None and str(raw_sid).strip():
        return str(raw_sid).strip()
    for req in ("category", "set_id", "figure_id", "question_id"):
        val = row.get(req)
        if val is None or isinstance(val, bool) or not str(val).strip():
            return ""
    raw_vis = row.get("visual_input")
    if isinstance(raw_vis, bool) or raw_vis is None:
        return ""
    if isinstance(raw_vis, int):
        vis = raw_vis
    elif isinstance(raw_vis, str) and raw_vis.strip().isdigit():
        vis = int(raw_vis.strip())
    else:
        return ""
    if vis < 0:
        return ""
    cat = str(row["category"]).strip()
    raw_sub = row.get("subcategory")
    sub = str(raw_sub).strip() if raw_sub is not None and not isinstance(raw_sub, bool) else ""
    s_id = str(row["set_id"]).strip()
    f_id = str(row["figure_id"]).strip()
    q_id = str(row["question_id"]).strip()
    if sub:
        return f"hb-{cat}-{sub}-{s_id}-{f_id}-{q_id}-v{vis}"
    return f"hb-{cat}-{s_id}-{f_id}-{q_id}-v{vis}"


class HallusionBenchDatasetAdapter(BaseDatasetAdapter):
    descriptor = HALLUSIONBENCH_DESCRIPTOR

    def _stream_raw_entries(
        self, src: Path
    ) -> Iterator[tuple[str, str, str, int, str, str, str, dict[str, Any]]]:
        for idx, row in enumerate(iter_records_utf8(src)):
            ctx = f"{src}:{idx}"
            category = _require_token(row, "category", ctx)
            raw_sub = row.get("subcategory")
            subcategory = str(raw_sub).strip() if raw_sub is not None and not isinstance(raw_sub, bool) else ""
            visual_input = _parse_visual_input(row.get("visual_input"), ctx)
            set_id = _require_token(row, "set_id", ctx)
            figure_id = _require_token(row, "figure_id", ctx)
            question_id = _require_token(row, "question_id", ctx)

            raw_sid = row.get("sample_id")
            if raw_sid is not None and str(raw_sid).strip():
                sid = str(raw_sid).strip()
            elif subcategory:
                sid = f"hb-{category}-{subcategory}-{set_id}-{figure_id}-{question_id}-v{visual_input}"
            else:
                sid = f"hb-{category}-{set_id}-{figure_id}-{question_id}-v{visual_input}"

            yield (sid, category, subcategory, visual_input, set_id, figure_id, question_id, row)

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
            raise DatasetValidationError("HallusionBench does not support strategies filter")
        src = Path(source_path)
        selected = apply_scope_filter(
            self._stream_raw_entries(src),
            key_fn=lambda entry: entry[0],
            sample_ids=sample_ids,
            offset=offset,
            limit=limit,
        )

        has_visual = any(entry[3] > 0 for entry in selected)
        resolved_img_root: Path | None = None
        img_root = image_dir if image_dir is not None else artifact_root
        if require_images and has_visual and img_root is None:
            raise DatasetValidationError(
                "require_images=True requires either artifact_root or image_dir for visual samples"
            )
        if img_root is not None:
            resolved_img_root = Path(img_root).resolve()

        samples: list[DatasetSample] = []
        dir_cache: dict[Path, tuple[dict[tuple[str, str], list[Path]], dict[str, list[Path]]]] = {}
        for sid, category, subcategory, visual_input, set_id, figure_id, question_id, row in selected:
            question = row.get("question")
            if not isinstance(question, str) or not question.strip():
                raise DatasetValidationError(f"Missing question in HallusionBench sample {sid}")

            raw_group = row.get("group_id")
            if raw_group is not None and str(raw_group).strip():
                group_id = str(raw_group).strip()
            elif subcategory:
                group_id = f"{category}-{subcategory}-{set_id}"
            else:
                group_id = f"{category}-{set_id}"

            question_group_id = (
                f"{category}-{subcategory}-{set_id}-{question_id}"
                if subcategory
                else f"{category}-{set_id}-{question_id}"
            )
            figure_group_id = (
                f"{category}-{subcategory}-{set_id}-{figure_id}"
                if subcategory
                else f"{category}-{set_id}-{figure_id}"
            )

            if visual_input == 0:
                image_ref: str | None = None
                image_path: Path | None = None
                modality = "text_only"
            else:
                rel_img = _extract_hb_image_rel(row, sid)
                image_ref = f"datasets/hallusionbench/images/{rel_img}"
                modality = "image_text"
                if image_dir is not None:
                    image_path = _resolve_hb_image_path(
                        rel_img,
                        root_dir=Path(image_dir),
                        resolved_root=resolved_img_root,
                        require_exists=require_images,
                        _dir_cache=dir_cache,
                    )
                elif artifact_root is not None:
                    image_path = _resolve_hb_image_path(
                        image_ref,
                        root_dir=Path(artifact_root),
                        resolved_root=resolved_img_root,
                        require_exists=require_images,
                        _dir_cache=dir_cache,
                    )
                else:
                    image_path = None

            raw_pair_key = row.get("pair_key")
            pair_key = (
                str(raw_pair_key).strip()
                if raw_pair_key is not None and not isinstance(raw_pair_key, bool) and str(raw_pair_key).strip()
                else question_group_id
            )

            raw_figure_key = row.get("figure_key")
            if (
                raw_figure_key is not None
                and not isinstance(raw_figure_key, bool)
                and str(raw_figure_key).strip()
            ):
                figure_key: str | None = str(raw_figure_key).strip()
            elif visual_input > 0:
                figure_key = figure_group_id
            else:
                figure_key = None

            raw_difficulty = row.get("difficulty")
            if raw_difficulty is not None and not isinstance(raw_difficulty, bool) and str(raw_difficulty).strip():
                difficulty: str | None = str(raw_difficulty).strip().lower()
            else:
                difficulty = derive_structural_difficulty(category, visual_input)

            raw_dq = row.get("data_quality_flag")
            if raw_dq is not None and not isinstance(raw_dq, bool) and str(raw_dq).strip():
                data_quality_flag: str | None = str(raw_dq).strip()
            elif is_kuroshio_conflict(category, subcategory, set_id, figure_id, question_id):
                data_quality_flag = KUROSHIO_CONFLICT_FLAG
            else:
                data_quality_flag = None

            metadata: dict[str, Any] = {
                "group_id": group_id,
                "question_group_id": question_group_id,
                "figure_group_id": figure_group_id,
                "pair_key": pair_key,
                "category": category,
                "visual_input": visual_input,
                "set_id": set_id,
                "figure_id": figure_id,
                "question_id": question_id,
                "modality": modality,
            }
            if figure_key is not None:
                metadata["figure_key"] = figure_key
            if subcategory:
                metadata["subcategory"] = subcategory
                if subcategory.lower() == "video":
                    metadata["media_kind"] = "video_montage"
            if difficulty is not None:
                metadata["difficulty"] = difficulty
            if data_quality_flag is not None:
                metadata["data_quality_flag"] = data_quality_flag

            raw_details = row.get("gt_answer_details")
            reference_details = (
                str(raw_details).strip()
                if raw_details is not None and str(raw_details).strip()
                else None
            )

            samples.append(
                DatasetSample(
                    sample_id=sid,
                    question=question.strip(),
                    image_ref=image_ref,
                    image_path=image_path,
                    reference=_normalize_hb_reference(row, sid),
                    metadata=metadata,
                    reference_details=reference_details,
                )
            )

        resolved_revision = revision if revision is not None else compute_source_revision([src])
        info = DatasetInfo(
            id=self.descriptor.id,
            label=self.descriptor.label,
            revision=resolved_revision,
        )
        return LoadedDataset(info=info, samples=samples)
