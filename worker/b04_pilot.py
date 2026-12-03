"""Run a small ModelAdapter acceptance pilot on an existing local manifest."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .model_adapters import GenerationRequest, ModelAdapter, ModelAdapterError, ModelInputError
from .model_adapters.smolvlm2 import SmolVLM2Adapter, SmolVLM2Config


def read_requests(manifest: Path, max_new_tokens: int) -> list[GenerationRequest]:
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not 3 <= len(rows) <= 8:
        raise ModelInputError("B04 pilot needs 3–8 manifest entries")
    requests = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"sample_id", "question", "image_path"}:
            raise ModelInputError("Each entry must have only sample_id, question and image_path")
        if any(not isinstance(value, str) or not value.strip() for value in row.values()):
            raise ModelInputError("Manifest entry fields must be nonempty strings")
        if row["sample_id"] in seen:
            raise ModelInputError(f"Duplicate sample_id: {row['sample_id']}")
        image_path = (manifest.parent / row["image_path"]).resolve()
        if not image_path.is_file():
            raise ModelInputError(f"No image for sample {row['sample_id']}")
        seen.add(row["sample_id"])
        requests.append(GenerationRequest(
            sample_id=row["sample_id"],
            question=row["question"],
            image_path=image_path,
            max_new_tokens=max_new_tokens,
        ))
    return requests


def run_pilot(adapter: ModelAdapter, requests: list[GenerationRequest]) -> list[dict]:
    rows = []
    try:
        for request in requests:
            try:
                result = adapter.generate(request)
                if result.sample_id != request.sample_id:
                    raise ModelAdapterError("Adapter returned a different sample_id")
                rows.append({"status": "completed", **asdict(result)})
            except ModelAdapterError as exc:
                rows.append({"status": "failed", "sample_id": request.sample_id, "error": str(exc)})
    finally:
        adapter.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", default=256, type=int)
    parser.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()

    try:
        requests = read_requests(args.samples, args.max_new_tokens)
        config = SmolVLM2Config(
            cache_dir=args.cache_dir,
            device=args.device,
            local_files_only=not args.allow_download,
        )
        adapter = SmolVLM2Adapter(config)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            try:
                adapter.load()
                rows = run_pilot(adapter, requests)
            except ModelAdapterError as exc:
                rows = [
                    {"status": "failed", "sample_id": request.sample_id, "error": str(exc)}
                    for request in requests
                ]
            completed = sum(row["status"] == "completed" for row in rows)
            result = {
                "model": asdict(adapter.identity),
                "generation": {
                    "device": config.device,
                    "dtype": "bfloat16",
                    "attention": "sdpa",
                    "do_sample": False,
                    "max_new_tokens": args.max_new_tokens,
                },
                "requested": len(rows),
                "completed": completed,
                "samples": rows,
            }
            json.dump(result, output, ensure_ascii=False, indent=2)
            output.write("\n")
    except (OSError, ValueError, ModelAdapterError) as exc:
        parser.exit(1, f"B04 pilot could not start: {exc}\n")
    print(f"Completed {completed}/{len(rows)} samples. Output: {args.output}")
    if completed != len(rows):
        parser.exit(1, "One or more samples failed. See the local output for details.\n")


if __name__ == "__main__":
    main()
