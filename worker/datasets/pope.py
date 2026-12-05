"""POPE (Polling-based Object Probing Evaluation) dataset adapter."""

from __future__ import annotations

from pathlib import Path
import re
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

POPE_STRATEGIES: tuple[str, ...] = ("random", "popular", "adversarial")
_STRATEGY_ORDER = {name: idx for idx, name in enumerate(POPE_STRATEGIES)}
_FILENAME_STRATEGY_RE = re.compile(r"(?:^|[^a-z0-9])(random|popular|adversarial)(?:$|[^a-z0-9])")

POPE_DESCRIPTOR = DatasetDescriptor(
    id="pope",
    label="POPE",
    supports_text_only=False,
    strategies=POPE_STRATEGIES,
    default_subpath="datasets/pope",
)


def _detect_filename_strategy(path: Path) -> str | None:
    matches = _FILENAME_STRATEGY_RE.findall(path.stem.lower())
    unique = list(dict.fromkeys(matches))
    return unique[0] if len(unique) == 1 else None


def _normalize_strategies(strategies: Sequence[str] | None) -> set[str] | None:
    if strategies is None:
        return None
    items = [str(s).strip().lower() for s in strategies]
    if not items:
        raise DatasetValidationError("POPE strategies filter must not be empty when provided")
    invalid = [s for s in items if s not in _STRATEGY_ORDER]
    if invalid:
        raise DatasetValidationError(
            f"Invalid POPE strategy {invalid!r}. Expected one of {POPE_STRATEGIES}"
        )
    return set(items)


def _infer_strategies_from_sample_ids(sample_ids: Sequence[str] | None) -> set[str] | None:
    if not sample_ids:
        return None
    inferred: set[str] = set()
    for raw_sid in sample_ids:
        sid = str(raw_sid).strip()
        matched = False
        for strat in POPE_STRATEGIES:
            if sid.startswith(f"pope-{strat}-"):
                inferred.add(strat)
                matched = True
                break
        if not matched:
            return None
    return inferred or None


def _discover_pope_files(source_path: Path, active_strategies: set[str] | None) -> list[Path]:
    if source_path.is_file():
        return [source_path]
    if not source_path.is_dir():
        raise DatasetValidationError(f"POPE source path does not exist: {source_path}")

    candidates = [
        child
        for child in source_path.iterdir()
        if child.is_file() and child.suffix.lower() in {".json", ".jsonl"}
    ]
    if not candidates:
        raise DatasetValidationError(f"No POPE .json/.jsonl files found in {source_path}")

    candidates.sort(
        key=lambda p: (_STRATEGY_ORDER.get(_detect_filename_strategy(p) or "", 99), p.name)
    )
    if active_strategies is None:
        return candidates

    pruned = [
        p
        for p in candidates
        if (_detect_filename_strategy(p) is None or _detect_filename_strategy(p) in active_strategies)
    ]
    if not pruned:
        raise DatasetValidationError(
            f"No POPE files matching strategies {sorted(active_strategies)} in {source_path}"
        )
    return pruned


def _normalize_pope_reference(row: dict[str, Any], sample_id: str) -> str | None:
    for key in ("label", "answer", "reference", "gt_answer", "ground_truth"):
        val = row.get(key)
        if val is not None and str(val).strip() != "":
            norm = str(val).strip().lower()
            if norm not in {"yes", "no"}:
                raise DatasetValidationError(
                    f"Invalid POPE binary label/reference {val!r} in {sample_id}; expected 'yes' or 'no'"
                )
            return norm
    return None


def _extract_pope_image_name(row: dict[str, Any], sample_id: str) -> str:
    for key in ("image", "image_name", "image_filename", "image_ref", "image_path"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            clean = validate_relative_ref(val.strip())
            for prefix in ("datasets/pope/images/", "pope/images/", "images/"):
                if clean.startswith(prefix):
                    clean = clean[len(prefix) :]
                    break
            if clean:
                return clean
    raise DatasetValidationError(f"Missing image filename in POPE sample {sample_id}")


def normalize_pope_qid(raw_qid: Any) -> int | str | None:
    """Normalize POPE question_id consistently (e.g. '007' -> 7) across dataset & response loaders."""
    if raw_qid is None or isinstance(raw_qid, bool) or str(raw_qid).strip() == "":
        return None
    if isinstance(raw_qid, int):
        return raw_qid
    text = str(raw_qid).strip()
    return int(text) if text.isdigit() else text


def try_derive_pope_sample_id(
    row: dict[str, Any],
    *,
    file_strategy: str | None = None,
    default_strategy: str | None = None,
) -> tuple[str, str | None]:
    """Return (derived_or_explicit_sample_id, normalized_strategy) or ('', strategy)."""
    raw_strat = (
        row.get("strategy")
        or row.get("category")
        or row.get("pope_strategy")
        or file_strategy
        or default_strategy
    )
    strat = str(raw_strat).strip().lower() if raw_strat is not None and str(raw_strat).strip() else None
    raw_sid = row.get("sample_id")
    if raw_sid is not None and str(raw_sid).strip():
        sid = str(raw_sid).strip()
        if strat is None:
            for known in POPE_STRATEGIES:
                if sid.startswith(f"pope-{known}-"):
                    strat = known
                    break
        return sid, strat
    raw_qid = row.get("question_id") if row.get("question_id") is not None else row.get("id")
    qid = normalize_pope_qid(raw_qid)
    if strat in _STRATEGY_ORDER and qid is not None:
        return f"pope-{strat}-{qid}", strat
    return "", strat


class POPEDatasetAdapter(BaseDatasetAdapter):
    """Streaming dataset adapter for POPE (random, popular, adversarial splits)."""

    descriptor = POPE_DESCRIPTOR

    def _stream_raw_entries(
        self,
        files: list[Path],
        *,
        active_strategies: set[str] | None,
        default_strategy: str | None,
    ) -> Iterator[tuple[str, str, int | str, dict[str, Any]]]:
        for file_path in files:
            file_strategy = _detect_filename_strategy(file_path)
            for idx, row in enumerate(iter_records_utf8(file_path)):
                raw_strat = (
                    row.get("strategy")
                    or row.get("category")
                    or row.get("pope_strategy")
                    or file_strategy
                    or default_strategy
                )
                if raw_strat is None or not str(raw_strat).strip():
                    raise DatasetValidationError(
                        f"Cannot determine POPE strategy at {file_path}:{idx} "
                        "(provide strategy field, coco_pope_<strategy> filename, or default_strategy)"
                    )
                strategy = str(raw_strat).strip().lower()
                if strategy not in _STRATEGY_ORDER:
                    raise DatasetValidationError(
                        f"Unsupported POPE strategy {raw_strat!r} at {file_path}:{idx}"
                    )
                if active_strategies is not None and strategy not in active_strategies:
                    continue

                raw_qid = row.get("question_id")
                if raw_qid is None:
                    raw_qid = row.get("id")
                if raw_qid is None or isinstance(raw_qid, bool) or str(raw_qid).strip() == "":
                    raise DatasetValidationError(
                        f"Missing question_id in POPE record at {file_path}:{idx}"
                    )
                qid_val: int | str = (
                    raw_qid
                    if isinstance(raw_qid, int)
                    else (int(raw_qid.strip()) if isinstance(raw_qid, str) and raw_qid.strip().isdigit() else str(raw_qid).strip())
                )

                raw_sid = row.get("sample_id")
                sid = (
                    str(raw_sid).strip()
                    if raw_sid is not None and str(raw_sid).strip()
                    else f"pope-{strategy}-{qid_val}"
                )
                yield (sid, strategy, qid_val, row)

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
        default_strategy: str | None = None,
        **_: Any,
    ) -> LoadedDataset:
        src = Path(source_path)
        explicit_strategies = _normalize_strategies(strategies)
        inferred_strategies = (
            explicit_strategies
            if explicit_strategies is not None
            else _infer_strategies_from_sample_ids(sample_ids)
        )
        files = _discover_pope_files(src, inferred_strategies)

        selected = apply_scope_filter(
            self._stream_raw_entries(
                files,
                active_strategies=explicit_strategies,
                default_strategy=default_strategy,
            ),
            key_fn=lambda entry: entry[0],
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
        for sid, strategy, qid_val, row in selected:
            question = row.get("question")
            if question is None:
                question = row.get("text")
            if not isinstance(question, str) or not question.strip():
                raise DatasetValidationError(f"Missing question/text in POPE sample {sid}")

            image_name = _extract_pope_image_name(row, sid)
            image_ref = f"datasets/pope/images/{image_name}"

            if image_dir is not None:
                image_path: Path | None = resolve_image_path(
                    image_name,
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

            samples.append(
                DatasetSample(
                    sample_id=sid,
                    question=question.strip(),
                    image_ref=image_ref,
                    image_path=image_path,
                    reference=_normalize_pope_reference(row, sid),
                    metadata={
                        "strategy": strategy,
                        "question_id": qid_val,
                        "image_name": image_name,
                    },
                )
            )

        resolved_revision = revision if revision is not None else compute_source_revision(files)
        info = DatasetInfo(
            id=self.descriptor.id,
            label=self.descriptor.label,
            revision=resolved_revision,
        )
        return LoadedDataset(info=info, samples=samples)
