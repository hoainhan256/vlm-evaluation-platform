"""Base adapter contract and adapter registry for D02."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Type

from ..registry import SourceEntry


@dataclass
class RawRecord:
    """Intermediate record produced by an adapter prior to validation and normalization."""

    source_id: str
    original_source_path: str
    run_id: str | None = None
    sample_id: Any = None
    image_id: Any = None
    image_ref: str | None = None
    question: str | None = None
    response: str | None = None
    reference: str | None = None
    inference_status: Any = None
    inference_error: str | None = None
    dataset_id: str | None = None
    dataset_name: str | None = None
    dataset_version: str | None = None
    benchmark_name: str | None = None
    model_id: str | None = None
    model_name: str | None = None
    model_revision: str | None = None
    group_id: str | None = None
    benchmark_evaluation: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseAdapter(ABC):
    """Abstract adapter converting a source format into RawRecord objects."""

    name: str = ""

    @abstractmethod
    def load(self, source: SourceEntry) -> list[RawRecord]:
        """Read records from the source without modifying any original file."""


_ADAPTER_REGISTRY: dict[str, Type[BaseAdapter]] = {}


def register_adapter(name: str):
    """Class decorator registering an adapter by name."""

    def _decorator(cls: Type[BaseAdapter]) -> Type[BaseAdapter]:
        cls.name = name
        _ADAPTER_REGISTRY[name] = cls
        return cls

    return _decorator


def get_adapter(name: str) -> BaseAdapter:
    """Instantiate a registered adapter by name."""
    if name not in _ADAPTER_REGISTRY:
        available = ", ".join(sorted(_ADAPTER_REGISTRY))
        raise ValueError(f"Unknown adapter '{name}'. Available adapters: {available}")
    return _ADAPTER_REGISTRY[name]()


def list_adapters() -> list[str]:
    """Return sorted list of registered adapter names."""
    return sorted(_ADAPTER_REGISTRY)
