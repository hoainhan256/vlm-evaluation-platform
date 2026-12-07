"""Multi-source ingestion with per-source fault isolation and provenance tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .adapters import RawRecord, get_adapter
from .registry import SourceEntry, SourceRegistry


@dataclass
class SourceIngestionResult:
    """Result summary for one ingested source."""

    source_id: str
    adapter: str
    status: str
    record_count: int = 0
    error: str | None = None


@dataclass
class IngestionBatch:
    """Aggregated raw records and per-source ingestion outcomes."""

    records: list[RawRecord] = field(default_factory=list)
    source_results: list[SourceIngestionResult] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)


def ingest_sources(registry: SourceRegistry) -> IngestionBatch:
    """Load all sources in registry; isolate failures per source without losing valid sources."""
    batch = IngestionBatch()
    for entry in registry.list_entries():
        result = _ingest_one(entry)
        if result[1] is not None:
            batch.records.extend(result[1])
        batch.source_results.append(result[0])
        if result[0].error:
            batch.errors.append(
                {
                    "source_id": entry.source_id,
                    "source_path": entry.source_path,
                    "adapter": entry.adapter,
                    "error": result[0].error,
                }
            )
    return batch


def _ingest_one(entry: SourceEntry) -> tuple[SourceIngestionResult, list[RawRecord] | None]:
    try:
        adapter = get_adapter(entry.adapter)
        records = adapter.load(entry)
    except Exception as exc:  # noqa: BLE001 - isolate source-level parsing/I/O failures
        entry.processing_status = "failed"
        entry.error_count += 1
        entry.last_error = f"{type(exc).__name__}: {exc}"
        return (
            SourceIngestionResult(
                source_id=entry.source_id,
                adapter=entry.adapter,
                status="failed",
                record_count=0,
                error=entry.last_error,
            ),
            None,
        )

    entry.processing_status = "ingested"
    entry.record_count = len(records)
    entry.last_error = None
    return (
        SourceIngestionResult(
            source_id=entry.source_id,
            adapter=entry.adapter,
            status="ingested",
            record_count=len(records),
        ),
        records,
    )
