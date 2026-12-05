"""Core dataset contracts, anti-leakage views, scope filtering, and safe path utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Protocol, Sequence, TypeVar

T = TypeVar("T")

FORBIDDEN_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "reference",
        "gt_answer",
        "gt_answer_details",
        "ground_truth",
        "ground_truth_answer",
        "label",
        "answer",
    }
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")


class DatasetAdapterError(RuntimeError):
    """Base error raised by dataset adapters and historical run importers."""


class DatasetValidationError(DatasetAdapterError):
    """Raised when dataset files, records, paths, or run bundles violate contracts."""


def _require_nonempty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DatasetValidationError(f"{field_name} must be a non-empty string")
    return value


def _require_strict_int(value: Any, field_name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise DatasetValidationError(f"{field_name} must be an integer >= {minimum}")
    return value


@dataclass(frozen=True, slots=True)
class DatasetInfo:
    """Dataset component identity matching contracts/run-bundle.schema.json."""

    id: str
    label: str
    revision: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.id, "DatasetInfo.id")
        _require_nonempty_str(self.label, "DatasetInfo.label")
        if self.revision is not None:
            _require_nonempty_str(self.revision, "DatasetInfo.revision")

    def to_component(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "revision": self.revision,
        }


@dataclass(frozen=True, slots=True)
class DatasetDescriptor:
    """Static registry metadata exposed for B01 UI, B02 API, and B03 Runner discovery."""

    id: str
    label: str
    supports_text_only: bool
    strategies: tuple[str, ...] = ()
    default_subpath: str = ""


@dataclass(frozen=True, slots=True)
class ModelInput:
    """Reference-free sample view passed to B03 Runner and B04 ModelAdapter."""

    sample_id: str
    question: str
    image_ref: str | None = None
    image_path: Path | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.sample_id, "sample_id")
        _require_nonempty_str(self.question, "question")
        if self.image_ref is not None:
            _require_nonempty_str(self.image_ref, "image_ref")

    def to_generation_kwargs(self, max_new_tokens: int = 256) -> dict[str, Any]:
        _require_strict_int(max_new_tokens, "max_new_tokens", minimum=1)
        return {
            "sample_id": self.sample_id,
            "question": self.question,
            "image_path": self.image_path,
            "max_new_tokens": max_new_tokens,
        }

    def to_generation_request(self, max_new_tokens: int = 256) -> Any:
        kwargs = self.to_generation_kwargs(max_new_tokens=max_new_tokens)
        from worker.model_adapters import GenerationRequest  # type: ignore[import-not-found]

        return GenerationRequest(**kwargs)


@dataclass(frozen=True, slots=True)
class EvaluationInput:
    """Reference-bearing sample view passed exclusively to B06 Evaluator."""

    sample_id: str
    question: str
    reference: str | None
    metadata: dict[str, Any]
    reference_details: str | None = None


@dataclass(frozen=True, slots=True)
class DatasetSample:
    """Normalized dataset sample with strict separation between model input and evaluation."""

    sample_id: str
    question: str
    image_ref: str | None
    image_path: Path | None
    reference: str | None
    metadata: dict[str, Any]
    reference_details: str | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.sample_id, "sample_id")
        _require_nonempty_str(self.question, "question")
        if self.image_ref is not None:
            _require_nonempty_str(self.image_ref, "image_ref")
        if not isinstance(self.metadata, dict):
            raise DatasetValidationError("metadata must be a dict")
        leaked = sorted(
            key for key in self.metadata if str(key).strip().lower() in FORBIDDEN_METADATA_KEYS
        )
        if leaked:
            raise DatasetValidationError(
                f"Ground-truth key(s) forbidden in DatasetSample.metadata: {leaked}"
            )

    def to_model_input(self) -> ModelInput:
        return ModelInput(
            sample_id=self.sample_id,
            question=self.question,
            image_ref=self.image_ref,
            image_path=self.image_path,
        )

    def to_evaluation_input(self) -> EvaluationInput:
        return EvaluationInput(
            sample_id=self.sample_id,
            question=self.question,
            reference=self.reference,
            metadata=dict(self.metadata),
            reference_details=self.reference_details,
        )

    def to_bundle_sample(self, *, include_reference: bool = True) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "question": self.question,
            "image_ref": self.image_ref,
            "reference": self.reference if include_reference else None,
            "metadata": dict(self.metadata),
            "status": "queued",
            "response": None,
            "evaluation": None,
            "findings": [],
        }


@dataclass(frozen=True, slots=True)
class LoadedDataset:
    """Dataset samples paired with resolved DatasetInfo (including deterministic revision)."""

    info: DatasetInfo
    samples: list[DatasetSample]


class DatasetAdapter(Protocol):
    """Protocol implemented by all benchmark dataset adapters."""

    @property
    def descriptor(self) -> DatasetDescriptor: ...

    @property
    def info(self) -> DatasetInfo: ...

    def load(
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
    ) -> list[DatasetSample]: ...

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
    ) -> LoadedDataset: ...


class BaseDatasetAdapter(ABC):
    """Shared base class providing load_dataset and load_evaluation_map helpers."""

    descriptor: DatasetDescriptor

    @property
    def info(self) -> DatasetInfo:
        return DatasetInfo(id=self.descriptor.id, label=self.descriptor.label, revision=None)

    @abstractmethod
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
        **kwargs: Any,
    ) -> LoadedDataset:
        """Load dataset samples alongside resolved DatasetInfo."""

    def load(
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
        **kwargs: Any,
    ) -> list[DatasetSample]:
        return self.load_dataset(
            source_path,
            artifact_root=artifact_root,
            image_dir=image_dir,
            sample_ids=sample_ids,
            offset=offset,
            limit=limit,
            require_images=require_images,
            revision=revision,
            **kwargs,
        ).samples

    def load_evaluation_map(
        self,
        source_path: Path,
        *,
        sample_ids: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, EvaluationInput]:
        samples = self.load(source_path, sample_ids=sample_ids, require_images=False, **kwargs)
        return {sample.sample_id: sample.to_evaluation_input() for sample in samples}


def validate_relative_ref(relative_ref: str) -> str:
    """Validate and normalize a relative POSIX path in O(1) memory without filesystem syscalls."""
    if not isinstance(relative_ref, str):
        raise DatasetValidationError("Relative image reference must be a string")
    cleaned = relative_ref.strip()
    if not cleaned:
        raise DatasetValidationError("Relative image reference must not be empty")
    if "\x00" in cleaned:
        raise DatasetValidationError("Relative image reference must not contain null bytes")
    lower = cleaned.lower()
    if "://" in cleaned or lower.startswith(("http:", "https:", "file:", "data:")):
        raise DatasetValidationError(f"URL is not allowed as a local relative path: {relative_ref!r}")

    normalized = cleaned.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]

    if (
        not normalized
        or normalized.startswith("/")
        or normalized.endswith("/")
        or _WINDOWS_DRIVE_RE.match(normalized)
    ):
        raise DatasetValidationError(f"Unsafe or absolute image path rejected: {relative_ref!r}")

    parts = normalized.split("/")
    for part in parts:
        if not part or part in {".", ".."} or ":" in part:
            raise DatasetValidationError(f"Unsafe path segment {part!r} in {relative_ref!r}")
    return "/".join(parts)


def resolve_image_path(
    relative_ref: str,
    *,
    root_dir: Path,
    resolved_root: Path | None = None,
    require_exists: bool = False,
) -> Path:
    """Join a validated relative path under root_dir; check existence & symlink escape on demand."""
    clean_ref = validate_relative_ref(relative_ref)
    base = Path(root_dir)
    candidate = base.joinpath(*clean_ref.split("/"))
    if require_exists:
        if not candidate.is_file():
            raise DatasetValidationError(f"Required image file does not exist: {candidate}")
        root_real = resolved_root if resolved_root is not None else base.resolve()
        cand_real = candidate.resolve()
        if not cand_real.is_relative_to(root_real):
            raise DatasetValidationError(f"Image path escapes root directory: {relative_ref!r}")
    return candidate


def compute_source_revision(paths: Sequence[Path]) -> str:
    """Compute a fast order-independent sha256:<12hex> content fingerprint across source files."""
    if not paths:
        raise DatasetValidationError("Cannot compute revision of an empty file list")
    per_file: list[tuple[str, str]] = []
    for raw_path in paths:
        path = Path(raw_path)
        try:
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
        except OSError as exc:
            raise DatasetValidationError(f"Cannot read dataset source {path}: {exc}") from exc
        per_file.append((path.name, digest))

    if len(per_file) == 1:
        return f"sha256:{per_file[0][1][:12]}"

    per_file.sort()
    combined = hashlib.sha256()
    for name, digest in per_file:
        combined.update(name.encode("utf-8"))
        combined.update(b"\0")
        combined.update(digest.encode("ascii"))
        combined.update(b"\n")
    return f"sha256:{combined.hexdigest()[:12]}"


def apply_scope_filter(
    items: Iterable[T],
    *,
    key_fn: Callable[[T], str],
    sample_ids: Sequence[str] | None = None,
    offset: int = 0,
    limit: int | None = None,
) -> list[T]:
    """Enforce unique sample IDs, filter in O(1) preserving requested sample_ids order, and slice."""
    _require_strict_int(offset, "offset", minimum=0)
    if limit is not None:
        _require_strict_int(limit, "limit", minimum=1)

    if sample_ids is not None:
        if isinstance(sample_ids, (str, bytes)):
            raise DatasetValidationError(
                "sample_ids must be a sequence of strings, not a single string"
            )
        requested = list(sample_ids)
        if not requested:
            raise DatasetValidationError("sample_ids must not be empty when provided")
        wanted: set[str] = set()
        for sid in requested:
            _require_nonempty_str(sid, "sample_ids entry")
            if sid in wanted:
                raise DatasetValidationError(f"Duplicate sample_id in requested sample_ids: {sid}")
            wanted.add(sid)

        seen_all: set[str] = set()
        found: dict[str, T] = {}
        for item in items:
            sid = key_fn(item)
            if sid in seen_all:
                raise DatasetValidationError(f"Duplicate sample_id in dataset source: {sid}")
            seen_all.add(sid)
            if sid in wanted:
                found[sid] = item

        missing = [sid for sid in requested if sid not in found]
        if missing:
            raise DatasetValidationError(f"Unknown sample_id(s) requested: {missing}")

        ordered = [found[sid] for sid in requested]
        end = None if limit is None else offset + limit
        return ordered[offset:end]

    seen: set[str] = set()
    selected: list[T] = []
    end_idx = None if limit is None else offset + limit
    for idx, item in enumerate(items):
        sid = key_fn(item)
        if sid in seen:
            raise DatasetValidationError(f"Duplicate sample_id in dataset source: {sid}")
        seen.add(sid)
        if idx < offset:
            continue
        if end_idx is None or idx < end_idx:
            selected.append(item)
    return selected
