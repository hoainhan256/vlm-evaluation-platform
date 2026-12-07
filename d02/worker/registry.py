"""Source registry for managing multi-dataset, multi-model, and multi-run inputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import read_json, utc_now_iso, write_json


@dataclass
class SourceEntry:
    """Metadata describing one independent dataset or inference run source."""

    source_id: str
    adapter: str
    source_path: str
    file_type: str
    dataset_id: str = "unknown"
    dataset_name: str = "unknown"
    dataset_version: str = "unknown"
    benchmark_name: str = "unknown"
    model_id: str = "unknown"
    model_name: str = "unknown"
    model_revision: str = "unknown"
    run_id: str = "unknown"
    dataset_source_path: str | None = None
    config_source_path: str | None = None
    image_root: str | None = None
    field_mapping: dict[str, str] = field(default_factory=dict)
    notes: str | None = None
    import_timestamp: str = field(default_factory=utc_now_iso)
    processing_status: str = "registered"
    record_count: int = 0
    error_count: int = 0
    last_error: str | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any], base_dir: Path | None = None) -> "SourceEntry":
        """Build a SourceEntry from a dictionary or manifest item without guessing missing versions."""
        source_path_raw = str(payload.get("source_path", "")).strip()
        if not source_path_raw:
            raise ValueError("Source entry requires 'source_path'")
        source_id = str(payload.get("source_id", "")).strip()
        if not source_id:
            raise ValueError("Source entry requires 'source_id'")
        adapter = str(payload.get("adapter", "")).strip()
        if not adapter:
            raise ValueError(f"Source '{source_id}' requires 'adapter'")

        def _resolve_optional(raw_val: Any) -> str | None:
            if raw_val is None or str(raw_val).strip() == "":
                return None
            return _resolve_path_str(str(raw_val).strip(), base_dir)

        resolved_source = _resolve_path_str(source_path_raw, base_dir)
        file_type = str(payload.get("file_type") or _detect_file_type(Path(resolved_source)))

        return cls(
            source_id=source_id,
            adapter=adapter,
            source_path=resolved_source,
            file_type=file_type,
            dataset_id=_clean_or_unknown(payload.get("dataset_id")),
            dataset_name=_clean_or_unknown(payload.get("dataset_name") or payload.get("dataset_id")),
            dataset_version=_clean_or_unknown(payload.get("dataset_version")),
            benchmark_name=_clean_or_unknown(payload.get("benchmark_name")),
            model_id=_clean_or_unknown(payload.get("model_id")),
            model_name=_clean_or_unknown(payload.get("model_name") or payload.get("model_id")),
            model_revision=_clean_or_unknown(payload.get("model_revision")),
            run_id=_clean_or_unknown(payload.get("run_id")),
            dataset_source_path=_resolve_optional(payload.get("dataset_source_path")),
            config_source_path=_resolve_optional(payload.get("config_source_path")),
            image_root=_resolve_optional(payload.get("image_root")),
            field_mapping=dict(payload.get("field_mapping") or {}),
            notes=payload.get("notes"),
            import_timestamp=str(payload.get("import_timestamp") or utc_now_iso()),
            processing_status=str(payload.get("processing_status") or "registered"),
            record_count=int(payload.get("record_count", 0)),
            error_count=int(payload.get("error_count", 0)),
            last_error=payload.get("last_error"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize source entry to JSON-friendly dictionary."""
        return asdict(self)


def _clean_or_unknown(value: Any) -> str:
    if value is None:
        return "unknown"
    text = str(value).strip()
    return text if text else "unknown"


def _resolve_path_str(path_str: str, base_dir: Path | None) -> str:
    candidate = Path(path_str)
    if candidate.is_absolute() or base_dir is None:
        return str(candidate)
    # Keep relative paths anchored to manifest directory only if it exists there,
    # otherwise leave relative to working directory for portability.
    anchored = base_dir / candidate
    if anchored.exists():
        return str(anchored)
    return str(candidate)


def _detect_file_type(path: Path) -> str:
    if path.is_dir():
        return "directory"
    suffix = path.suffix.lower().lstrip(".")
    return suffix or "unknown"


class SourceRegistry:
    """In-memory and JSON-persisted registry of all D02 input sources."""

    def __init__(self, entries: list[SourceEntry] | None = None) -> None:
        self._entries: dict[str, SourceEntry] = {}
        for entry in entries or []:
            self.register(entry)

    def register(self, entry: SourceEntry, overwrite: bool = False) -> SourceEntry:
        """Add a source entry; rejects duplicate source_id unless overwrite=True."""
        if entry.source_id in self._entries and not overwrite:
            raise ValueError(f"Duplicate source_id in registry: {entry.source_id}")
        self._entries[entry.source_id] = entry
        return entry

    def get(self, source_id: str) -> SourceEntry | None:
        """Retrieve a source entry by ID."""
        return self._entries.get(source_id)

    def list_entries(self) -> list[SourceEntry]:
        """Return all source entries ordered by source_id."""
        return [self._entries[key] for key in sorted(self._entries)]

    def save(self, path: Path) -> Path:
        """Persist registry to JSON file."""
        payload = {
            "schema_version": "1.0",
            "updated_at": utc_now_iso(),
            "sources": [entry.to_dict() for entry in self.list_entries()],
        }
        return write_json(path, payload)

    @classmethod
    def load(cls, path: Path) -> "SourceRegistry":
        """Load registry or source manifest JSON from disk."""
        target = Path(path)
        payload = read_json(target)
        if isinstance(payload, dict) and "sources" in payload:
            raw_sources = payload["sources"]
        elif isinstance(payload, list):
            raw_sources = payload
        else:
            raise ValueError(f"Manifest/registry at {target} must contain a 'sources' list")
        entries = [SourceEntry.from_dict(item, base_dir=target.parent) for item in raw_sources]
        return cls(entries)
