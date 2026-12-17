"""Run the visual D03 detector on saved benchmark answers and verified images."""

import argparse
import base64
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from d03.tasks import check_tasks
from worker.d04 import D04Error, process_bundle
from worker.datasets import validate_run_bundle
from worker.model_adapters import ModelAdapter, ModelAdapterError
from worker.runner.config import DatasetResolver
from worker.runner.engine import sample_input_fingerprint
from worker.runner.models import ModelRegistry


class ImageUnavailable(ValueError):
    """A sample's original image cannot be located or verified."""


def _resolve_sources(bundle: dict, meta: dict, resolver: DatasetResolver, sample_ids: list[str]) -> dict:
    if bundle.get("source") != "worker" or bundle["dataset"]["id"] != "mmhal":
        raise D04Error("Chỉ hỗ trợ lượt MMHal đã chạy bằng worker.")
    if meta.get("run_id") != bundle["run_id"] or meta.get("dataset") != bundle["dataset"]:
        raise D04Error("Thông tin nguồn của lượt suy luận không khớp.")
    if not sample_ids:
        return {}
    source = resolver.load("mmhal", tuple(sample_ids))
    if source.info.to_component() != bundle["dataset"]:
        raise D04Error("Phiên bản MMHal cấu hình hiện tại khác với lượt suy luận.")
    return {sample.sample_id: sample for sample in source.samples}


def _verified_image(sample: dict, source, meta: dict) -> Path:
    if source is None or source.image_path is None or not source.image_path.is_file():
        raise ImageUnavailable("Không tìm thấy ảnh gốc của mẫu trong snapshot đã cấu hình.")
    expected = meta.get("sample_fingerprints", {}).get(sample["sample_id"])
    if (sample["question"] != source.question or sample["image_ref"] != source.image_ref
            or not expected or sample_input_fingerprint(source) != expected):
        raise ImageUnavailable("Ảnh hoặc nội dung mẫu đã thay đổi so với lần suy luận gốc.")
    return source.image_path


def _verified_hub_image(sample: dict, root: Path) -> Path:
    sample_id = sample["sample_id"]
    if not re.fullmatch(r"hf-[0-9]{4,8}", sample_id) or sample["image_ref"] != f"hub-images/{sample_id}.png":
        raise ImageUnavailable("Mẫu không có ảnh từ lượt chạy Hub.")
    path = root / f"{sample_id}.png"
    if (not path.is_file() or path.stat().st_size > 12 * 1024 * 1024
            or hashlib.sha256(path.read_bytes()).hexdigest() != sample["metadata"].get("image_sha256")):
        raise ImageUnavailable("Ảnh đã lưu không khớp ảnh của lượt suy luận.")
    return path


def detect_mmhal(
    bundle: dict, meta: dict, sample_ids: list[str], resolver: DatasetResolver | None, adapter: ModelAdapter,
    hub_images: Path | None = None, tasks: dict | None = None,
) -> dict:
    method = "tasks-v1/visual"
    selected = set(sample_ids)
    completed = [
        sample["sample_id"] for sample in bundle["samples"]
        if sample["sample_id"] in selected and sample["status"] == "completed" and sample["response"].strip()
    ]
    sources = None if hub_images else _resolve_sources(bundle, meta, resolver, completed)
    errors = {}

    def detect(sample, *, detector_id):
        sid = sample["sample_id"]
        try:
            image_path = (_verified_hub_image(sample, hub_images) if hub_images
                          else _verified_image(sample, sources.get(sid), meta))
            return check_tasks(
                sample, image_path, lambda request: adapter.generate(request).raw_response,
                tasks=tasks[sid] if tasks is not None else ["claims"], detector_id=detector_id,
            )
        except ImageUnavailable as error:
            errors[sid] = str(error)
        except (ModelAdapterError, OSError):
            errors[sid] = "Không đọc được ảnh hoặc model kiểm tra gặp lỗi."
        return []

    try:
        result = process_bundle(bundle, sample_ids, detector_id=method, detector=detect)
    finally:
        adapter.close()

    processed = set(result.processed_sample_ids)
    rows = []
    for sample in result.bundle["samples"]:
        sid = sample["sample_id"]
        if sid in processed:
            rows.append({
                "sample_id": sid,
                "findings": [item for item in sample["findings"] if item["detector_id"] == method],
                "error": errors.get(sid),
            })
    return {
        "detector_id": method,
        "model_id": adapter.identity.model_id,
        "model_revision": adapter.identity.model_revision,
        "rows": rows,
        "missing_inference_sample_ids": result.missing_inference_sample_ids,
    }


def preview_image(bundle: dict, meta: dict, sample_id: str, resolver: DatasetResolver) -> dict:
    sample = next((item for item in bundle["samples"] if item["sample_id"] == sample_id), None)
    if sample is None:
        raise ImageUnavailable("Mẫu không thuộc lượt chạy.")
    source = _resolve_sources(bundle, meta, resolver, [sample_id]).get(sample_id)
    path = _verified_image(sample, source, meta)
    with path.open("rb") as file:
        data = file.read(12 * 1024 * 1024 + 1)
    if len(data) > 12 * 1024 * 1024:
        raise ImageUnavailable("Ảnh vượt dung lượng bản xem trước.")
    if data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        raise ImageUnavailable("Định dạng ảnh không hỗ trợ bản xem trước.")
    return {"content_type": mime, "data": base64.b64encode(data).decode("ascii")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--meta", type=Path)
    source.add_argument("--hub-images", type=Path)
    parser.add_argument("--tasks", type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--selection", type=Path)
    selection.add_argument("--image")
    args = parser.parse_args()
    try:
        bundle = validate_run_bundle(json.loads(args.bundle.read_bytes()))
        meta = json.loads(args.meta.read_bytes()) if args.meta else {}
        resolver = None if args.hub_images else DatasetResolver.from_environment()
        if args.image:
            result = preview_image(bundle, meta, args.image, resolver)
        else:
            ids = json.loads(args.selection.read_bytes())
            model_id = "smolvlm2-2.2b-instruct"
            if os.environ.get("VLM_ENABLE_FAKE_MODELS") == "1" and meta.get("requested_model_id", "").startswith("fake-"):
                model_id = "fake-ok"
            if args.hub_images:
                from worker.model_adapters.smolvlm2 import (
                    LIGHT_MODEL_ID, LIGHT_MODEL_REVISION, SmolVLM2Adapter, SmolVLM2Config,
                )
                import torch

                cache = os.environ.get("VLM_HF_CACHE_DIR")
                device = os.environ.get("VLM_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu")
                checkpoint = dict(model_id=LIGHT_MODEL_ID, revision=LIGHT_MODEL_REVISION,
                                  processor_revision=LIGHT_MODEL_REVISION) if device == "cpu" else {}
                adapter = SmolVLM2Adapter(SmolVLM2Config(
                    cache_dir=Path(cache) if cache else None, device=device, local_files_only=False,
                    portable=True, **checkpoint,
                ))
            else:
                adapter = ModelRegistry().create(model_id)
            result = detect_mmhal(bundle, meta, ids, resolver, adapter, args.hub_images,
                                  json.loads(args.tasks.read_bytes()) if args.tasks else None)
        print(json.dumps(result, ensure_ascii=True))
    except (OSError, ValueError, RuntimeError) as error:
        print(type(error).__name__, file=sys.stderr)
        raise SystemExit(3 if args.image else 2) from None


if __name__ == "__main__":
    main()
