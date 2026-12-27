"""Run the visual D03 detector on saved benchmark answers and verified images."""

import argparse
import base64
import contextlib
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from d03 import mmhal_api as api_det
from d03 import mmhal_gemma4 as g4_det
from d03.mmhal_jury import METHOD, MODELS, Models, verify, verify_batch, release_cuda_model
from d03.tasks import check_tasks
from worker.d04 import D04Error, process_bundle
from worker.datasets import validate_run_bundle
from worker.model_adapters import ModelAdapter, ModelAdapterError
from worker.runner.config import DatasetResolver
from worker.runner.engine import sample_input_fingerprint
from worker.runner.models import ModelRegistry


def is_mmhal(bundle):
    return bundle["dataset"]["id"].lower() in {"mmhal", "shengcao1006/mmhal-bench"}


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


def _contract_findings(findings: list[dict], detector_id: str) -> list[dict[str, str]]:
    """Project D03 findings onto the exact 4 run-bundle contract fields (boxes stay in audit['regions'])."""
    cleaned: list[dict[str, str]] = []
    for item in findings or []:
        verdict = str(item.get("verdict") or "uncertain").strip()
        if verdict not in ("supported", "contradicted", "uncertain"):
            verdict = "uncertain"
        claim = str(item.get("claim") or "[other] Chi tiết thị giác").strip() or "[other] Chi tiết thị giác"
        evidence = str(item.get("evidence") or "Đã đối chiếu bằng chứng thị giác.").strip() or "Đã đối chiếu bằng chứng thị giác."
        cleaned.append(
            {
                "detector_id": str(item.get("detector_id") or detector_id).strip() or detector_id,
                "claim": claim,
                "verdict": verdict,
                "evidence": evidence,
            }
        )
    return cleaned


def _resolve_mmhal_backend(mmhal_backend: str | None, api_config: dict | None) -> tuple[str, str, str, str]:
    backend = (mmhal_backend or "tri-jury").strip().lower()
    if backend == "gemma4-local":
        return (
            backend,
            g4_det.METHOD,
            " + ".join(g4_det.MODELS),
            "+".join(g4_det.MODELS.values()),
        )
    if backend == "api-judge":
        cfg = api_config or {}
        provider = (cfg.get("provider") or api_det.DEFAULT_PROVIDER).strip().lower()
        defaults = api_det.PROVIDER_DEFAULTS.get(provider, api_det.PROVIDER_DEFAULTS[api_det.DEFAULT_PROVIDER])
        model_name = (cfg.get("model") or os.getenv("MMHAL_API_MODEL") or os.getenv("BEEKNOEE_MODEL") or defaults["model"]).strip()
        return (
            backend,
            api_det.METHOD,
            f"{provider}:{model_name}",
            "api",
        )
    if backend != "tri-jury":
        raise D04Error(f"Chế độ MMHal không hợp lệ: {backend}")
    return (
        "tri-jury",
        METHOD,
        " + ".join(MODELS),
        "+".join(MODELS.values()),
    )


def detect_mmhal(
    bundle: dict, meta: dict, sample_ids: list[str], resolver: DatasetResolver | None, adapter: ModelAdapter | None,
    hub_images: Path | None = None, tasks: dict | None = None,
    mmhal_backend: str = "tri-jury", api_config: dict | None = None,
) -> dict:
    grounded = is_mmhal(bundle)
    if grounded:
        backend, method, model_id_str, model_rev_str = _resolve_mmhal_backend(mmhal_backend, api_config)
    else:
        backend, method, model_id_str, model_rev_str = "tasks", "tasks-v1/visual", "", ""
    models = None
    load_failed = False
    selected = set(sample_ids)
    completed = [
        sample["sample_id"] for sample in bundle["samples"]
        if sample["sample_id"] in selected and sample["status"] == "completed" and sample["response"].strip()
    ]
    sources = None if hub_images else _resolve_sources(bundle, meta, resolver, completed)
    errors = {}
    audits = {}
    precomputed: dict[str, list[dict]] = {}
    is_fake = meta.get("requested_model_id", "").startswith("fake-") and os.getenv("VLM_ENABLE_FAKE_MODELS") == "1"

    if grounded and not is_fake and completed:
        if adapter is not None:
            raise RuntimeError("Unexpected legacy adapter")
        from PIL import Image

        batch_items = []
        opened_images = []
        sample_by_id = {sample["sample_id"]: sample for sample in bundle["samples"]}
        for sid in completed:
            sample = sample_by_id[sid]
            try:
                image_path = (
                    _verified_hub_image(sample, hub_images)
                    if hub_images
                    else _verified_image(sample, sources.get(sid), meta)
                )
                with Image.open(image_path) as image:
                    rgb = image.convert("RGB")
                opened_images.append(rgb)
                batch_items.append((sid, sample["question"], sample["response"], rgb))
            except ImageUnavailable as error:
                errors[sid] = str(error)
            except (OSError, ValueError) as error:
                errors[sid] = (
                    f"MMHal ({type(error).__name__}): kiểm tra ảnh, bộ nhớ và cấu hình bộ kiểm chứng."
                )
                print(f"{sid}: {type(error).__name__}", file=sys.stderr)

        if batch_items:
            try:
                if backend == "api-judge":
                    cfg = api_config or {}
                    models = api_det.Models(
                        provider=cfg.get("provider") or api_det.DEFAULT_PROVIDER,
                        base_url=cfg.get("base_url") or None,
                        model=cfg.get("model") or None,
                        vision_mode=cfg.get("vision_mode") or "auto",
                        load_dino=True,
                    )
                    for sid, q, a, rgb in batch_items:
                        try:
                            aud, fnd = api_det.verify(q, a, rgb, models)
                            audits[sid] = aud
                            precomputed[sid] = _contract_findings(fnd, method)
                        except (api_det.APIRequestError, RuntimeError, ValueError, OSError) as err:
                            errors[sid] = str(err)
                            print(f"{sid}: {type(err).__name__}", file=sys.stderr)
                elif backend == "gemma4-local":
                    import torch

                    models = g4_det.Models(load_dino=True, dino_device="cpu")
                    with torch.inference_mode():
                        for sid, q, a, rgb in batch_items:
                            try:
                                aud, fnd = g4_det.verify(q, a, rgb, models, enable_small_count_probe=False)
                                audits[sid] = aud
                                precomputed[sid] = _contract_findings(fnd, method)
                            except (RuntimeError, ValueError, OSError) as err:
                                errors[sid] = f"MMHal Gemma-4 ({type(err).__name__}): kiểm tra VRAM 8GB, trọng số Gemma-4 và DINO."
                                print(f"{sid}: {type(err).__name__}", file=sys.stderr)
                else:
                    import torch

                    models = Models()
                    with torch.inference_mode():
                        if len(batch_items) == 1:
                            sid, q, a, rgb = batch_items[0]
                            aud, fnd = verify(q, a, rgb, models)
                            audits[sid] = aud
                            precomputed[sid] = _contract_findings(fnd, method)
                        else:
                            batch_out = verify_batch(batch_items, models)
                            for sid, (aud, fnd) in batch_out.items():
                                audits[sid] = aud
                                precomputed[sid] = _contract_findings(fnd, method)
            except (ImportError, RuntimeError, ValueError, OSError, api_det.APIRequestError) as error:
                load_failed = True
                if backend == "api-judge":
                    msg = str(error)
                else:
                    msg = (
                        f"MMHal ({type(error).__name__}): kiểm tra ảnh, bộ nhớ, Qwen3-VL, SmolVLM2, "
                        "InternVL3.5, Gemma-4, DINO, bitsandbytes và định dạng đầu ra."
                    )
                for sid, _, _, _ in batch_items:
                    if sid not in precomputed and sid not in errors:
                        errors[sid] = msg
                print(f"batch: {type(error).__name__}", file=sys.stderr)
            finally:
                if models is not None:
                    release_cuda_model(models)
                for rgb in opened_images:
                    rgb.close()

    def detect(sample, *, detector_id):
        nonlocal models, load_failed
        sid = sample["sample_id"]
        try:
            if grounded:
                if adapter is not None:
                    raise RuntimeError("Unexpected legacy adapter")
                if is_fake:
                    _ = (_verified_hub_image(sample, hub_images) if hub_images
                         else _verified_image(sample, sources.get(sid), meta))
                    return [dict(detector_id=method, claim="[other] fixture", verdict="uncertain", evidence="Fixture")]
                if sid in precomputed:
                    return precomputed[sid]
                if sid in errors:
                    return []
                if load_failed:
                    errors[sid] = "Không nạp được bộ kiểm chứng MMHal."
                    return []
                return []
            image_path = (_verified_hub_image(sample, hub_images) if hub_images
                          else _verified_image(sample, sources.get(sid), meta))
            return check_tasks(
                sample, image_path, lambda request: adapter.generate(request).raw_response,
                tasks=tasks[sid] if tasks is not None else ["claims"], detector_id=detector_id,
            )
        except ImageUnavailable as error:
            errors[sid] = str(error)
        except (ImportError, RuntimeError, ValueError, OSError, ModelAdapterError) as error:
            if grounded:
                errors[sid] = (
                    f"MMHal ({type(error).__name__}): kiểm tra ảnh, bộ nhớ, Qwen3-VL, SmolVLM2, "
                    "InternVL3.5, Gemma-4, DINO, bitsandbytes và định dạng đầu ra."
                )
                print(f"{sid}: {type(error).__name__}", file=sys.stderr)
                return []
            errors[sid] = "Không đọc được ảnh hoặc model kiểm tra gặp lỗi."
        return []

    try:
        result = process_bundle(bundle, sample_ids, detector_id=method, detector=detect)
    finally:
        if adapter is not None:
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
                **({"audit": audits[sid]} if sid in audits else {}),
            })
    return {
        "detector_id": method,
        "model_id": model_id_str if grounded else adapter.identity.model_id,
        "model_revision": model_rev_str if grounded else adapter.identity.model_revision,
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
    parser.add_argument("--mmhal-backend", default="tri-jury", choices=("tri-jury", "gemma4-local", "api-judge"))
    parser.add_argument("--api-provider", default=api_det.DEFAULT_PROVIDER)
    parser.add_argument("--api-base-url", default="")
    parser.add_argument("--api-model", default="")
    parser.add_argument("--api-vision-mode", default="auto", choices=("auto", "api_vision", "local_vision_bridge"))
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
            if is_mmhal(bundle):
                adapter = None
            elif args.hub_images:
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
            api_config = (
                {
                    "provider": args.api_provider,
                    "base_url": args.api_base_url,
                    "model": args.api_model,
                    "vision_mode": args.api_vision_mode,
                }
                if args.mmhal_backend == "api-judge"
                else None
            )
            result = detect_mmhal(
                bundle, meta, ids, resolver, adapter, args.hub_images,
                json.loads(args.tasks.read_bytes()) if args.tasks else None,
                mmhal_backend=args.mmhal_backend,
                api_config=api_config,
            )
        print(json.dumps(result, ensure_ascii=True))
    except (OSError, ValueError, RuntimeError) as error:
        print(type(error).__name__, file=sys.stderr)
        raise SystemExit(3 if args.image else 2) from None


if __name__ == "__main__":
    main()
