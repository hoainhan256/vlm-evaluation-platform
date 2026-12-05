"""Registry of supported benchmark dataset adapters."""

from __future__ import annotations

from typing import Type

from .base import BaseDatasetAdapter, DatasetDescriptor, DatasetValidationError
from .hallusionbench import HallusionBenchDatasetAdapter
from .mmhal import MMHalDatasetAdapter
from .pope import POPEDatasetAdapter

_REGISTRY: dict[str, Type[BaseDatasetAdapter]] = {}


def register_dataset_adapter(dataset_id: str, adapter_cls: Type[BaseDatasetAdapter]) -> None:
    """Register a BaseDatasetAdapter subclass under a canonical dataset_id."""
    key = dataset_id.strip().lower()
    if not key:
        raise DatasetValidationError("dataset_id must not be empty")
    _REGISTRY[key] = adapter_cls


def get_dataset_adapter(dataset_id: str) -> BaseDatasetAdapter:
    """Instantiate a registered dataset adapter by canonical dataset_id."""
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise DatasetValidationError("dataset_id must be a non-empty string")
    key = dataset_id.strip().lower()
    adapter_cls = _REGISTRY.get(key)
    if adapter_cls is None:
        available = ", ".join(sorted(_REGISTRY))
        raise DatasetValidationError(
            f"Unknown dataset adapter {dataset_id!r}. Available: {available}"
        )
    return adapter_cls()


def list_dataset_adapters() -> list[str]:
    """Return sorted canonical IDs of registered dataset adapters."""
    return sorted(_REGISTRY)


def list_dataset_descriptors() -> list[DatasetDescriptor]:
    """Return static descriptors for all registered datasets in deterministic ID order."""
    return [_REGISTRY[key].descriptor for key in sorted(_REGISTRY)]


register_dataset_adapter("hallusionbench", HallusionBenchDatasetAdapter)
register_dataset_adapter("mmhal", MMHalDatasetAdapter)
register_dataset_adapter("pope", POPEDatasetAdapter)
