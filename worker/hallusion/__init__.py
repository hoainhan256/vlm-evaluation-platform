"""HallusionBench core package for Group 2 (schemas, splits, decision tree, fixtures, VCD report, bundle export)."""

from .schemas import (
    DEFAULT_MODELS_PATH,
    FORBIDDEN_INFERENCE_KEYS,
    HallusionSchemaError,
    get_model_spec,
    load_models_config,
    read_jsonl,
    validate_contract_a_record,
    validate_contract_b_record,
    validate_contract_c_record,
    validate_contract_d_record,
    validate_contract_e_record,
    write_jsonl,
)

__all__ = [
    "DEFAULT_MODELS_PATH",
    "FORBIDDEN_INFERENCE_KEYS",
    "HallusionSchemaError",
    "get_model_spec",
    "load_models_config",
    "read_jsonl",
    "validate_contract_a_record",
    "validate_contract_b_record",
    "validate_contract_c_record",
    "validate_contract_d_record",
    "validate_contract_e_record",
    "write_jsonl",
]
