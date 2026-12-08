"""Worker-only dataset location configuration; paths never come from a job."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

from worker.datasets import LoadedDataset, get_dataset_adapter


class WorkerConfigError(ValueError):
    """Worker configuration is missing or invalid."""


@dataclass(frozen=True, slots=True)
class DatasetLocation:
    source: Path
    artifact_root: Path | None = None
    image_dir: Path | None = None
    revision: str | None = None


class DatasetResolver:
    def __init__(self, datasets: dict[str, DatasetLocation], artifact_root: Path | None = None) -> None:
        self._datasets = {key.strip().lower(): value for key, value in datasets.items()}
        self.artifact_root = artifact_root

    @classmethod
    def from_file(cls, path: Path) -> "DatasetResolver":
        config_path = Path(path).resolve()
        try:
            raw: Any = json.loads(config_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            raise WorkerConfigError(f"Cannot read worker config {config_path}: {exc}") from exc
        if not isinstance(raw, dict) or set(raw) - {"datasets", "artifact_root"}:
            raise WorkerConfigError("Worker config must be an object with datasets and optional artifact_root")
        sources = raw.get("datasets")
        if not isinstance(sources, dict):
            raise WorkerConfigError("Worker config datasets must be an object")

        def local_path(value: Any, field: str) -> Path | None:
            if value is None:
                return None
            if not isinstance(value, str) or not value.strip():
                raise WorkerConfigError(f"{field} must be a non-empty path string")
            candidate = Path(value).expanduser()
            return candidate if candidate.is_absolute() else (config_path.parent / candidate).resolve()

        datasets: dict[str, DatasetLocation] = {}
        for dataset_id, entry in sources.items():
            if not isinstance(dataset_id, str) or not dataset_id.strip() or not isinstance(entry, dict):
                raise WorkerConfigError("Each datasets entry must map a dataset ID to an object")
            if set(entry) - {"source", "artifact_root", "image_dir", "revision"}:
                raise WorkerConfigError(f"Unsupported dataset config field for {dataset_id}")
            source = local_path(entry.get("source"), f"datasets.{dataset_id}.source")
            if source is None:
                raise WorkerConfigError(f"datasets.{dataset_id}.source is required")
            revision = entry.get("revision")
            if revision is not None and (not isinstance(revision, str) or not revision.strip()):
                raise WorkerConfigError(f"datasets.{dataset_id}.revision must be a non-empty string")
            datasets[dataset_id] = DatasetLocation(
                source=source,
                artifact_root=local_path(entry.get("artifact_root"), f"datasets.{dataset_id}.artifact_root"),
                image_dir=local_path(entry.get("image_dir"), f"datasets.{dataset_id}.image_dir"),
                revision=revision,
            )
        artifact_root = local_path(raw.get("artifact_root"), "artifact_root")
        return cls(datasets, artifact_root=artifact_root)

    @classmethod
    def from_environment(cls) -> "DatasetResolver":
        configured = os.environ.get("VLM_WORKER_CONFIG")
        if not configured:
            raise WorkerConfigError("Set VLM_WORKER_CONFIG or pass --config for create/resume jobs")
        return cls.from_file(Path(configured))

    @property
    def dataset_ids(self) -> tuple[str, ...]:
        return tuple(self._datasets)

    def load(self, dataset_id: str, sample_ids: tuple[str, ...] | None = None) -> LoadedDataset:
        location = self._datasets.get(dataset_id.strip().lower())
        if location is None:
            raise WorkerConfigError(f"Dataset {dataset_id!r} is not configured on this worker")
        adapter = get_dataset_adapter(dataset_id)
        try:
            return adapter.load_dataset(
                location.source,
                artifact_root=location.artifact_root,
                image_dir=location.image_dir,
                sample_ids=list(sample_ids) if sample_ids is not None else None,
                require_images=False,
                revision=location.revision,
            )
        except Exception as exc:
            # Avoid copying local filesystem paths into a public run bundle or sidecar.
            raise WorkerConfigError(f"Cannot load requested samples from dataset {dataset_id!r}: {type(exc).__name__}") from exc
