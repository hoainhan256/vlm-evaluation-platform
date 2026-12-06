"""Dataset and inference-run adapters for D02 multi-source ingestion."""

from .base import BaseAdapter, RawRecord, get_adapter, list_adapters, register_adapter
from .benchmarks import HallusionBenchAdapter, PopeAdapter, TabularAdapter
from .mmhal import MmhalEvalAdapter, MmhalInferenceAdapter
from .run_bundle import RunBundleAdapter

__all__ = [
    "BaseAdapter",
    "RawRecord",
    "get_adapter",
    "list_adapters",
    "register_adapter",
    "RunBundleAdapter",
    "MmhalInferenceAdapter",
    "MmhalEvalAdapter",
    "PopeAdapter",
    "HallusionBenchAdapter",
    "TabularAdapter",
]
