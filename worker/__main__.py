"""Inspect a JSON result bundle without inference or a GPU."""

import argparse
import json
from pathlib import Path


def inspect_bundle(path: Path) -> dict:
    bundle = json.loads(path.read_text(encoding="utf-8-sig"))
    if bundle["schema_version"] != "1.0":
        raise ValueError("Unsupported run-bundle schema version")
    samples = bundle["samples"]
    sample_ids = [sample["sample_id"] for sample in samples]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Duplicate sample_id")
    outputs = sum(sample["status"] == "completed" for sample in samples)
    if outputs != bundle["progress"]["outputs"]:
        raise ValueError("Progress does not match the sample records")
    return {
        "run_id": bundle["run_id"],
        "source": bundle["source"],
        "samples": len(samples),
        "outputs": outputs,
        "findings": sum(len(sample["findings"]) for sample in samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    try:
        result = inspect_bundle(args.bundle)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Cannot read result bundle: {exc}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
