"""Public dataset adapter interface for VLM benchmark runner and evaluator."""

from .base import (
    BaseDatasetAdapter,
    DatasetAdapter,
    DatasetAdapterError,
    DatasetDescriptor,
    DatasetInfo,
    DatasetSample,
    DatasetValidationError,
    EvaluationInput,
    LoadedDataset,
    ModelInput,
    compute_source_revision,
    resolve_image_path,
    validate_relative_ref,
)
from .hallusionbench import HallusionBenchDatasetAdapter
from .importer import build_queued_bundle, import_historical_run
from .io import iter_records_utf8, read_json_utf8, read_records_utf8, validate_run_bundle
from .mmhal import MMHalDatasetAdapter
from .pope import POPEDatasetAdapter
from .registry import (
    get_dataset_adapter,
    list_dataset_adapters,
    list_dataset_descriptors,
    register_dataset_adapter,
)

__all__ = [
    "BaseDatasetAdapter",
    "DatasetAdapter",
    "DatasetAdapterError",
    "DatasetDescriptor",
    "DatasetInfo",
    "DatasetSample",
    "DatasetValidationError",
    "EvaluationInput",
    "HallusionBenchDatasetAdapter",
    "LoadedDataset",
    "MMHalDatasetAdapter",
    "ModelInput",
    "POPEDatasetAdapter",
    "build_queued_bundle",
    "compute_source_revision",
    "get_dataset_adapter",
    "import_historical_run",
    "iter_records_utf8",
    "list_dataset_adapters",
    "list_dataset_descriptors",
    "read_json_utf8",
    "read_records_utf8",
    "register_dataset_adapter",
    "resolve_image_path",
    "validate_relative_ref",
    "validate_run_bundle",
]
