"""Tier 1 normalization and non-hallucination exclusions for HallusionBench."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import argparse
from pathlib import Path
from typing import Any

from .decision_tree import parse_yes_no
from .schemas import (
    HallusionSchemaError,
    guard_distinct_paths,
    read_jsonl,
    validate_contract_a_record,
    write_jsonl,
)

TECHNICAL_ERROR_REASON = "technical_error"
FORMAT_VIOLATION_REASON = "format_violation"
DATASET_ISSUE_REASON = "dataset_issue"


def analyze_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize one Contract A row without reading any ground-truth field."""
    validated = validate_contract_a_record(record)
    is_technical_error = validated["status"] != "completed"
    parsed_pred = None if is_technical_error else parse_yes_no(validated["raw_response"])
    is_format_violation = not is_technical_error and parsed_pred is None
    data_quality_flag = validated["data_quality_flag"]
    # Any data-quality flag marks a dataset issue so detection, fitting, and every
    # evaluator agree on the same eligible population.
    is_dataset_issue = data_quality_flag is not None

    exclusion_reasons: list[str] = []
    if is_technical_error:
        exclusion_reasons.append(TECHNICAL_ERROR_REASON)
    if is_format_violation:
        exclusion_reasons.append(FORMAT_VIOLATION_REASON)
    if is_dataset_issue:
        exclusion_reasons.append(DATASET_ISSUE_REASON)

    return {
        "run_id": validated["run_id"],
        "sample_id": validated["sample_id"],
        "parsed_pred": parsed_pred,
        "is_technical_error": is_technical_error,
        "is_format_violation": is_format_violation,
        "is_dataset_issue": is_dataset_issue,
        "data_quality_flag": data_quality_flag,
        "eligible": not exclusion_reasons,
        "exclusion_reasons": exclusion_reasons,
    }


def analyze_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize Contract A rows while preserving input order."""
    results = [analyze_record(record) for record in records]
    seen: set[tuple[str, str]] = set()
    for result in results:
        key = (result["run_id"], result["sample_id"])
        if key in seen:
            raise ValueError(f"Duplicate Contract A sample in Tier 1 input: {key}")
        seen.add(key)
    return results


def main(argv: Sequence[str] | None = None) -> None:
    """Normalize a Contract A JSONL file into Tier 1 records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        guard_distinct_paths([args.baseline], [args.output])
        records = read_jsonl(args.baseline, validator=validate_contract_a_record)
        write_jsonl(args.output, analyze_records(records))
    except (HallusionSchemaError, OSError, ValueError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
