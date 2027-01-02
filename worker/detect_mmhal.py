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

try:
    from d03 import cloud_client
    from d03 import kaggle_client
    from d03 import mmhal_api as api_det
    from d03.mmhal_jury import (
        METHOD,
        METHOD_API,
        METHOD_CLOUD,
        MODELS,
        Models,
        can_reuse_stage1_row,
        release_cuda_model,
        verify,
        verify_batch,
        verify_tiebreak_reuse_batch,
    )
except ModuleNotFoundError:
    cloud_client = None
    kaggle_client = None
    api_det = None
    METHOD = "mmhal-tri-jury-v1"
    METHOD_API = "mmhal-tri-jury-api-v1"
    METHOD_CLOUD = "mmhal-tri-jury-cloud-v1"
    MODELS = {}
    Models = None
    can_reuse_stage1_row = lambda _row: False  # noqa: E731
    release_cuda_model = lambda _m: None  # noqa: E731
    verify = None
    verify_batch = None
    verify_tiebreak_reuse_batch = None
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


def _normalize_slot_modes(mmhal_backend: str | None, slot_modes: dict[str, str] | None) -> dict[str, str]:
    backend = (mmhal_backend or "tri-jury").strip().lower()
    defaults = (
        {"v10": "local", "internvl": "local", "gemma4": "api"}
        if backend == "tri-jury-api"
        else (
            {"v10": "cloud", "internvl": "cloud", "gemma4": "cloud"}
            if backend == "tri-jury-cloud"
            else {"v10": "local", "internvl": "local", "gemma4": "local"}
        )
    )
    out: dict[str, str] = {}
    for key in ("v10", "internvl", "gemma4"):
        raw = (slot_modes or {}).get(key) or defaults[key]
        val = str(raw).strip().lower()
        if val not in ("local", "cloud", "api"):
            raise D04Error(f"Chế độ thực thi không hợp lệ cho bước {key}: {raw}")
        out[key] = val
    return out


def _resolve_mmhal_backend(
    mmhal_backend: str | None,
    api_config: dict | None,
    slot_modes: dict[str, str] | None = None,
    cloud_config: dict | None = None,
    slot_api_models: dict[str, str] | None = None,
) -> tuple[str, str, str, str, dict[str, str]]:
    backend = (mmhal_backend or "tri-jury").strip().lower()
    if backend not in ("tri-jury", "tri-jury-api", "tri-jury-cloud"):
        raise D04Error(f"Chế độ MMHal Tri-Jury v1 không hợp lệ: {backend}")
    modes = _normalize_slot_modes(backend, slot_modes)
    mode_set = set(modes.values())
    if "cloud" in mode_set:
        effective_backend = "tri-jury-cloud"
        method = METHOD_CLOUD
    elif "api" in mode_set:
        effective_backend = "tri-jury-api"
        method = METHOD_API
    else:
        effective_backend = "tri-jury"
        method = METHOD

    cfg = api_config or {}
    default_provider = api_det.DEFAULT_PROVIDER if api_det is not None else "gemini"
    provider = (cfg.get("provider") or default_provider).strip().lower()
    defaults = (
        api_det.PROVIDER_DEFAULTS.get(provider, api_det.PROVIDER_DEFAULTS[api_det.DEFAULT_PROVIDER])
        if api_det is not None
        else {"model": "gemini-flash-latest"}
    )
    default_api_model = (cfg.get("model") or os.getenv("MMHAL_API_MODEL") or defaults["model"]).strip()
    cloud_plat = str((cloud_config or {}).get("platform") or "colab").strip().lower()
    cloud_tag = "kaggle" if cloud_plat.startswith("kaggle") else "colab"

    slot_default_models = {
        "v10": "Qwen/Qwen3-VL-4B-Instruct",
        "internvl": "OpenGVLab/InternVL3_5-8B-HF",
        "gemma4": "google/gemma-4-12b-it",
    }
    model_parts: list[str] = []
    rev_parts: list[str] = []
    for slot in ("v10", "internvl", "gemma4"):
        smode = modes[slot]
        if smode == "api":
            m_id = str((slot_api_models or {}).get(slot) or default_api_model).strip()
            model_parts.append(f"{slot}:{provider}:{m_id}")
            rev_parts.append("api")
        elif smode == "cloud":
            model_parts.append(f"{slot}:cloud-{cloud_tag}:{slot_default_models[slot]}")
            rev_parts.append(f"cloud-{cloud_tag}")
        else:
            model_parts.append(slot_default_models[slot])
            rev_parts.append(MODELS.get(slot_default_models[slot], "local"))
    if effective_backend == "tri-jury" and all(m == "local" for m in modes.values()):
        return ("tri-jury", METHOD, " + ".join(MODELS), "+".join(MODELS.values()), modes)
    return (effective_backend, method, " + ".join(model_parts), "+".join(rev_parts), modes)


def detect_mmhal(
    bundle: dict, meta: dict, sample_ids: list[str], resolver: DatasetResolver | None, adapter: ModelAdapter | None,
    hub_images: Path | None = None, tasks: dict | None = None,
    mmhal_backend: str = "tri-jury", api_config: dict | None = None,
    prior_rows: dict[str, dict] | None = None,
    slot_modes: dict[str, str] | None = None,
    slot_api_models: dict[str, str] | None = None,
    cloud_config: dict | None = None,
    visual_mode: str = "local",
    force_tri_jury: bool = False,
) -> dict:
    grounded = bool(force_tri_jury or is_mmhal(bundle))
    if grounded:
        backend, method, model_id_str, model_rev_str, resolved_slot_modes = _resolve_mmhal_backend(
            mmhal_backend, api_config, slot_modes, cloud_config, slot_api_models,
        )
    else:
        backend, method, model_id_str, model_rev_str = "tasks", "tasks-v1/visual", "", ""
        resolved_slot_modes = {}
        if visual_mode == "cloud":
            cloud_plat = str((cloud_config or {}).get("platform") or "colab").strip().lower()
            model_id_str = f"cloud-{cloud_plat}:SmolVLM2-2.2B-Instruct"
            model_rev_str = f"cloud-{cloud_plat}"
        elif visual_mode == "api":
            cfg = api_config or {}
            prov = (cfg.get("provider") or api_det.DEFAULT_PROVIDER).strip().lower()
            defaults = api_det.PROVIDER_DEFAULTS.get(prov, api_det.PROVIDER_DEFAULTS[api_det.DEFAULT_PROVIDER])
            mname = (cfg.get("model") or os.getenv("MMHAL_API_MODEL") or defaults["model"]).strip()
            model_id_str = f"{prov}:{mname}"
            model_rev_str = "api"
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
            extra_error_types = tuple(
                t for t in (
                    getattr(api_det, "APIRequestError", None),
                    getattr(cloud_client, "CloudWorkerError", None),
                    getattr(kaggle_client, "KaggleApiError", None),
                )
                if t is not None
            )
            try:
                if Models is None:
                    raise ModuleNotFoundError("d03.mmhal_jury unavailable without PIL")
                models = Models(
                    slot_modes=resolved_slot_modes,
                    api_config=api_config,
                    slot_api_models=slot_api_models,
                    cloud_config=cloud_config,
                )
                if models.uses_local_gpu():
                    import torch

                    infer_ctx = torch.inference_mode()
                else:
                    infer_ctx = contextlib.nullcontext()

                def _record_result(sid: str, aud: dict, fnd: list[dict]) -> None:
                    audits[sid] = aud
                    jury_route = (aud.get("jury") or {}).get("route")
                    if jury_route in ("tie_break_error", "stage1_error") or aud.get("outcome") == "error":
                        err_list = aud.get("errors") or []
                        errors[sid] = str(err_list[0] if err_list else "Giám khảo phân xử gặp lỗi kỹ thuật.")
                        precomputed[sid] = []
                    else:
                        precomputed[sid] = _contract_findings(fnd, method)

                reuse_items = []
                fresh_items = []
                if prior_rows:
                    for item in batch_items:
                        prior = prior_rows.get(item[0])
                        if can_reuse_stage1_row(prior):
                            reuse_items.append((*item, prior))
                        else:
                            fresh_items.append(item)
                else:
                    fresh_items = list(batch_items)

                with infer_ctx:
                    if reuse_items:
                        reuse_out = verify_tiebreak_reuse_batch(reuse_items, models)
                        for sid, (aud, fnd) in reuse_out.items():
                            _record_result(sid, aud, fnd)
                    if len(fresh_items) == 1:
                        sid, q, a, rgb = fresh_items[0]
                        aud, fnd = verify(q, a, rgb, models)
                        _record_result(sid, aud, fnd)
                    elif len(fresh_items) > 1:
                        batch_out = verify_batch(fresh_items, models)
                        for sid, (aud, fnd) in batch_out.items():
                            _record_result(sid, aud, fnd)
                active_api_model = getattr(models, "active_api_model", None)
                if active_api_model and resolved_slot_modes.get("gemma4") == "api":
                    cfg = dict(api_config or {})
                    cfg["model"] = active_api_model
                    _, _, model_id_str, model_rev_str, _ = _resolve_mmhal_backend(
                        mmhal_backend, cfg, resolved_slot_modes, cloud_config, slot_api_models,
                    )
            except (ImportError, RuntimeError, ValueError, OSError, *extra_error_types) as error:
                load_failed = True
                if extra_error_types and isinstance(error, extra_error_types):
                    msg = str(error)
                else:
                    msg = (
                        f"MMHal Tri-Jury ({type(error).__name__}): kiểm tra ảnh, bộ nhớ, Qwen3-VL, SmolVLM2, "
                        "InternVL3.5, Gemma-4/Cloud GPU/API key, DINO và định dạng đầu ra."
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
    elif (not grounded) and (not is_fake) and completed and visual_mode in ("cloud", "api"):
        from PIL import Image

        sample_by_id = {sample["sample_id"]: sample for sample in bundle["samples"]}
        vis_batch = []
        opened = []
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
                opened.append(rgb)
                vis_batch.append((sid, sample["question"], sample["response"], rgb))
            except ImageUnavailable as error:
                errors[sid] = str(error)
            except (OSError, ValueError):
                errors[sid] = "Không đọc được ảnh của mẫu."
        try:
            if vis_batch and visual_mode == "cloud":
                cplat = str((cloud_config or {}).get("platform") or "kaggle_api").strip().lower()
                if cplat == "kaggle_api":
                    remote = kaggle_client.run_detect_slot_on_kaggle(
                        "tasks_visual",
                        vis_batch,
                        gpu_type=str((cloud_config or {}).get("gpu") or kaggle_client.DEFAULT_GPU_SHAPE),
                        tasks=tasks,
                    )
                else:
                    remote = cloud_client.remote_detect_slot(
                        "tasks_visual",
                        vis_batch,
                        base_url=(cloud_config or {}).get("url") or None,
                        platform=cplat,
                        tasks=tasks,
                    )
                for sid, _, _, _ in vis_batch:
                    entry = remote.get(sid) or {}
                    if entry.get("error"):
                        errors[sid] = str(entry["error"])
                    else:
                        precomputed[sid] = _contract_findings(entry.get("findings") or [], method)
            elif vis_batch and visual_mode == "api":
                cfg = api_config or {}
                api_mdl = api_det.Models(
                    provider=cfg.get("provider") or api_det.DEFAULT_PROVIDER,
                    base_url=cfg.get("base_url") or None,
                    model=cfg.get("model") or None,
                    vision_mode=cfg.get("vision_mode") or "api_vision",
                    load_dino=False,
                )
                for sid, q, a, rgb in vis_batch:
                    try:
                        _aud, fnd = api_det.verify(q, a, rgb, api_mdl)
                        precomputed[sid] = _contract_findings(fnd, method)
                    except Exception as err:
                        errors[sid] = str(err)
        except (cloud_client.CloudWorkerError, kaggle_client.KaggleApiError, api_det.APIRequestError, RuntimeError, ValueError) as err:
            for sid, _, _, _ in vis_batch:
                if sid not in precomputed and sid not in errors:
                    errors[sid] = str(err)
        finally:
            for rgb in opened:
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
            if sid in precomputed:
                return precomputed[sid]
            if sid in errors:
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
        "model_id": model_id_str if (grounded or visual_mode != "local") else adapter.identity.model_id,
        "model_revision": model_rev_str if (grounded or visual_mode != "local") else adapter.identity.model_revision,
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
    parser.add_argument("--tri-jury", action="store_true", help="Force Tri-Jury v1 open-ended visual detector regardless of dataset ID.")
    parser.add_argument("--mmhal-backend", default="tri-jury", choices=("tri-jury", "tri-jury-api", "tri-jury-cloud"))
    parser.add_argument("--slot1-mode", default="", choices=("", "local", "cloud", "api"))
    parser.add_argument("--slot2-mode", default="", choices=("", "local", "cloud", "api"))
    parser.add_argument("--slot3-mode", default="", choices=("", "local", "cloud", "api"))
    parser.add_argument("--slot1-api-model", default="")
    parser.add_argument("--slot2-api-model", default="")
    parser.add_argument("--slot3-api-model", default="")
    parser.add_argument("--visual-mode", default="local", choices=("local", "cloud", "api"))
    parser.add_argument("--cloud-platform", default="kaggle_api", choices=("kaggle_api", "colab", "kaggle_live", "kaggle_cli"))
    parser.add_argument("--cloud-gpu", default="NvidiaTeslaT4", choices=("NvidiaTeslaT4", "NvidiaTeslaP100", "None"))
    parser.add_argument("--cloud-url", default="")
    parser.add_argument("--api-provider", default=(api_det.DEFAULT_PROVIDER if api_det is not None else "gemini"))
    parser.add_argument("--api-base-url", default="")
    parser.add_argument("--api-model", default="")
    parser.add_argument("--api-vision-mode", default="auto", choices=("auto", "api_vision", "local_vision_bridge"))
    parser.add_argument("--prior-sidecar", type=Path)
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
            if args.tri_jury or is_mmhal(bundle) or args.visual_mode != "local":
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
            slot_modes = {
                k: v
                for k, v in (
                    ("v10", args.slot1_mode),
                    ("internvl", args.slot2_mode),
                    ("gemma4", args.slot3_mode),
                )
                if v
            } or None
            slot_api_models = {
                k: v
                for k, v in (
                    ("v10", args.slot1_api_model),
                    ("internvl", args.slot2_api_model),
                    ("gemma4", args.slot3_api_model),
                )
                if v
            } or None
            uses_api = (
                args.mmhal_backend == "tri-jury-api"
                or args.visual_mode == "api"
                or (slot_modes is not None and "api" in slot_modes.values())
            )
            api_config = (
                {
                    "provider": args.api_provider,
                    "base_url": args.api_base_url,
                    "model": args.api_model,
                    "vision_mode": args.api_vision_mode,
                }
                if uses_api
                else None
            )
            uses_cloud = (
                args.mmhal_backend == "tri-jury-cloud"
                or args.visual_mode == "cloud"
                or (slot_modes is not None and "cloud" in slot_modes.values())
            )
            cloud_config = (
                {
                    "platform": args.cloud_platform,
                    "gpu": args.cloud_gpu,
                    "url": args.cloud_url or os.getenv("VLM_CLOUD_GPU_URL", ""),
                }
                if uses_cloud
                else None
            )
            prior_rows = None
            if args.prior_sidecar and args.prior_sidecar.is_file():
                try:
                    prior_data = json.loads(args.prior_sidecar.read_text(encoding="utf-8"))
                    prior_rows = {
                        row["sample_id"]: row
                        for row in (prior_data.get("rows") or [])
                        if isinstance(row, dict) and row.get("sample_id")
                    }
                except (OSError, ValueError):
                    prior_rows = None
            result = detect_mmhal(
                bundle, meta, ids, resolver, adapter, args.hub_images,
                json.loads(args.tasks.read_bytes()) if args.tasks else None,
                mmhal_backend=args.mmhal_backend,
                api_config=api_config,
                prior_rows=prior_rows,
                slot_modes=slot_modes,
                slot_api_models=slot_api_models,
                cloud_config=cloud_config,
                visual_mode=args.visual_mode,
                force_tri_jury=bool(args.tri_jury),
            )
        print(json.dumps(result, ensure_ascii=True))
    except (OSError, ValueError, RuntimeError) as error:
        print(type(error).__name__, file=sys.stderr)
        raise SystemExit(3 if args.image else 2) from None


if __name__ == "__main__":
    main()
