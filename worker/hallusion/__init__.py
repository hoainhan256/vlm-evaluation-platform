"""HallusionBench core package for Group 2 (T1-T4)."""

from .bundle_export import HB_DECISION_TREE_PROTOCOL, export_hallusion_run_bundle
from .decision_tree import (
    classify_contract_a,
    compute_decision_tree_summary,
    summarize_rows_diagnostic,
)
from .fixtures import (
    FIXTURE_RUN_ID,
    build_fixture_contract_a,
    build_fixture_contract_b,
    build_fixture_contract_c,
    build_fixture_contract_d,
    build_fixture_contract_e,
    build_fixture_dataset_rows,
    build_fixture_ground_truth_map,
    write_fixture_pack,
)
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
from .splits import (
    SplitAssignment,
    build_group_splits,
    canonical_group_id,
    load_splits_json,
    save_splits_json,
    verify_no_group_leakage,
)
from .vcd_report import build_vcd_comparison_report, format_vcd_report_markdown

__all__ = [
    "DEFAULT_MODELS_PATH",
    "FIXTURE_RUN_ID",
    "FORBIDDEN_INFERENCE_KEYS",
    "HB_DECISION_TREE_PROTOCOL",
    "HallusionSchemaError",
    "SplitAssignment",
    "build_fixture_contract_a",
    "build_fixture_contract_b",
    "build_fixture_contract_c",
    "build_fixture_contract_d",
    "build_fixture_contract_e",
    "build_fixture_dataset_rows",
    "build_fixture_ground_truth_map",
    "build_group_splits",
    "build_vcd_comparison_report",
    "canonical_group_id",
    "classify_contract_a",
    "compute_decision_tree_summary",
    "export_hallusion_run_bundle",
    "format_vcd_report_markdown",
    "get_model_spec",
    "load_models_config",
    "load_splits_json",
    "read_jsonl",
    "save_splits_json",
    "summarize_rows_diagnostic",
    "validate_contract_a_record",
    "validate_contract_b_record",
    "validate_contract_c_record",
    "validate_contract_d_record",
    "validate_contract_e_record",
    "verify_no_group_leakage",
    "write_fixture_pack",
    "write_jsonl",
]
