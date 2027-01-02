"""Run a pinned image/question benchmark locally or inside a Kaggle notebook."""

import ast
from contextlib import ExitStack
from io import BytesIO
from itertools import chain, islice
import hashlib
import json
import os
from pathlib import Path
import re
from string import ascii_uppercase
import sys
from urllib.parse import urlparse


def read_mmhal(spec):
    from huggingface_hub import hf_hub_download
    from PIL import Image

    source, columns = spec["dataset"], spec["columns"]
    options = {"repo_id": source["id"], "repo_type": "dataset", "revision": source["revision"], "token": False}
    template = json.loads(Path(hf_hub_download(filename="response_template.json", **options)).read_text(encoding="utf-8"))
    for sample_id, row in zip(spec["sample_ids"], template[spec.get("offset", 0):]):
        filename = urlparse(row["image_src"]).path.rsplit("/", 1)[-1]
        if not filename or filename in {".", ".."} or "\\" in filename:
            raise ValueError(f"{sample_id}: invalid image filename")
        with Image.open(hf_hub_download(filename=f"images/{filename}", **options)) as image:
            prepared = image.convert("RGB")
        question = row[columns["question"]]
        reference = row.get(columns.get("reference"))
        metadata = {"image_content": row[columns["imageContent"]]} if spec["protocol"] == "mmhal" else {}
        yield sample_id, question, reference, metadata, {1: prepared}


def decode_dataset_image(media, sample_id):
    from PIL import Image

    if not isinstance(media, dict) or not isinstance(media.get("bytes"), bytes):
        raise ValueError(f"{sample_id}: dataset must contain embedded image bytes")
    with Image.open(BytesIO(media["bytes"])) as image:
        return image.convert("RGB")


def read_mmmu_samples(dataset, spec):
    from datasets import Image as DatasetImage

    vision = spec["dataset"]["config"] == "vision"
    columns = spec["columns"]
    names = {1: columns["image"]} if vision else {
        index: f"image_{index}" for index in range(1, 8) if f"image_{index}" in dataset.features
    }
    for name in names.values():
        dataset = dataset.cast_column(name, DatasetImage(decode=False))
    offset = spec.get("offset", 0)
    for sample_id, row in zip(spec["sample_ids"], islice(dataset, offset, offset + len(spec["sample_ids"]))):
        raw_options = row[columns["options"]]
        if not isinstance(raw_options, str) or len(raw_options) > 32_768:
            raise ValueError(f"{sample_id}: invalid MMMU-Pro options")
        options = ast.literal_eval(raw_options)
        if not isinstance(options, list) or not 2 <= len(options) <= 10 or not all(
            isinstance(text, str) and text.strip() for text in options
        ):
            raise ValueError(f"{sample_id}: expected a list of MMMU-Pro choices")
        reference = row[columns["reference"]].strip().upper()
        if len(reference) != 1 or reference not in ascii_uppercase[:len(options)]:
            raise ValueError(f"{sample_id}: answer does not name an available option")
        question = "Read the question and multiple-choice options in the image." if vision else row[columns["question"]].strip()
        if not question:
            raise ValueError(f"{sample_id}: missing MMMU-Pro question")
        images = {index: decode_dataset_image(row[name], sample_id) for index, name in names.items() if row[name] is not None}
        if not images:
            raise ValueError(f"{sample_id}: no MMMU-Pro image")
        yield sample_id, question, reference, {"options": options, "image_count": len(images)}, images


def message_content(prompt, images, inline_images=False):
    def image_part(index):
        return {"type": "image", "image": images[index]}

    if not inline_images:
        return [*(image_part(index) for index in images), {"type": "text", "text": prompt}]
    pieces = re.split(r"<image\s+([1-7])>", prompt, flags=re.IGNORECASE)
    mentioned = {int(piece) for piece in pieces[1::2]}
    if not mentioned.issubset(images):
        raise ValueError("A question or option refers to an unavailable image")
    content = [image_part(index) for index in images if index not in mentioned]
    for position, piece in enumerate(pieces):
        if position % 2:
            content.append(image_part(int(piece)))
        elif piece.strip():
            content.append({"type": "text", "text": piece})
    return content


def save_image_preview(images, target):
    if len(images) == 1:
        next(iter(images.values())).save(target, format="PNG")
        return
    from PIL import Image, ImageDraw, ImageOps

    columns = 2
    rows = (len(images) + columns - 1) // columns
    with Image.new("RGB", (columns * 544, rows * 560), "white") as sheet:
        draw = ImageDraw.Draw(sheet)
        for position, (index, image) in enumerate(images.items()):
            x, y = (position % columns) * 544, (position // columns) * 560
            draw.text((x + 12, y + 8), f"Image {index}", fill="black")
            with ImageOps.contain(image, (520, 520)) as thumbnail:
                sheet.paste(thumbnail, (x + 12, y + 28))
        sheet.save(target, format="PNG")


def read_samples(spec):
    if spec["dataset"]["id"] == "Shengcao1006/MMHal-Bench":
        yield from read_mmhal(spec)
        return
    from datasets import ClassLabel, Image as DatasetImage, load_dataset

    source = spec["dataset"]
    columns = spec["columns"]
    dataset = load_dataset(
        source["id"], source["config"], split=source["split"],
        revision=source["revision"], streaming=True, token=False,
    )
    if spec["protocol"] == "mmmu-pro":
        yield from read_mmmu_samples(dataset, spec)
        return
    label_type = (dataset.features or {}).get(columns.get("reference"))
    if "image" in columns:
        dataset = dataset.cast_column(columns["image"], DatasetImage(decode=False))
    offset = spec.get("offset", 0)
    for sample_id, row in zip(spec["sample_ids"], islice(dataset, offset, offset + len(spec["sample_ids"]))):
        question = row.get(columns["question"])
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{sample_id}: missing question")
        reference = row.get(columns.get("reference"))
        metadata = {}
        if spec["protocol"] in {"yes-no", "pope"}:
            if isinstance(label_type, ClassLabel) and type(reference) is int:
                reference = label_type.int2str(reference)
            if not isinstance(reference, str) or reference.strip().lower() not in {"yes", "no"}:
                raise ValueError(f"{sample_id}: expected Yes/No reference")
            reference = reference.strip().lower()
        if spec["protocol"] == "yes-no" and columns.get("pairKey"):
            for field, key in (("pair_key", "pairKey"), ("figure_id", "figureId")):
                identifier = row.get(columns[key])
                if type(identifier) not in (str, int) or not str(identifier).strip():
                    raise ValueError(f"{sample_id}: invalid pairing metadata")
                metadata[field] = str(identifier).strip()
            metadata["visual_input"] = "1"
        if spec["protocol"] == "inference" and columns.get("options"):
            choices = row.get(columns["options"])
            if (not isinstance(choices, list) or not 2 <= len(choices) <= 10
                    or not all(isinstance(x, str) and x.strip() for x in choices)
                    or not isinstance(reference, str) or len(reference.strip()) != 1
                    or reference.strip().upper() not in ascii_uppercase[:len(choices)]):
                raise ValueError(f"{sample_id}: invalid multiple choice sample")
            metadata["options"] = choices
            reference = reference.strip().upper()
        if spec["protocol"] == "pope":
            metadata = {key: row[key] for key in ("question_id", "image_source", "category")}
            metadata["strategy"] = metadata["category"]
        if spec["protocol"] == "hallusionbench":
            keys = ("category", "subcategory", "set_id", "figure_id", "question_id", "visual_input")
            metadata = {key: str(row[key]) for key in keys}
            group = "-".join(metadata[key] for key in ("category", "subcategory", "set_id"))
            metadata["pair_key"] = f"{group}-{metadata['question_id']}"
            if metadata["visual_input"] == "1":
                metadata["figure_key"] = f"{group}-{metadata['figure_id']}"
        if spec["protocol"] == "mmhal":
            tags = row.get(columns["imageContent"])
            if not isinstance(reference, str) or not reference.strip() or not isinstance(tags, list) or not all(
                isinstance(tag, str) and tag.strip() for tag in tags
            ):
                raise ValueError(f"{sample_id}: missing MMHal reference or image labels")
            metadata["image_content"] = tags
        if "image" not in columns:
            yield sample_id, question.strip(), reference, metadata, {}
            continue
        prepared = decode_dataset_image(row.get(columns["image"]), sample_id)
        yield sample_id, question.strip(), reference if isinstance(reference, str) else None, metadata, {1: prepared}


def _write_progress_file(progress_path: Path | None, *, requested: int, completed_rows: list[dict], current_sample_id: str | None = None) -> None:
    if progress_path is None:
        return
    try:
        outputs = sum(1 for r in completed_rows if r.get("status") == "completed")
        failed = sum(1 for r in completed_rows if r.get("status") == "failed")
        done = outputs + failed
        payload = {
            "requested": requested,
            "outputs": outputs,
            "failed": failed,
            "running": 1 if done < requested else 0,
            "current_sample_id": current_sample_id,
        }
        tmp = progress_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(progress_path)
    except OSError:
        pass


def _load_checkpoint(checkpoint_path: Path | None, spec_sha: str) -> dict[str, dict]:
    if checkpoint_path is None or not checkpoint_path.is_file():
        return {}
    try:
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if saved.get("spec_sha256") != spec_sha:
            return {}
        return {
            row["sample_id"]: row
            for row in (saved.get("samples") or [])
            if isinstance(row, dict) and row.get("sample_id") and row.get("status") == "completed"
        }
    except (OSError, ValueError):
        return {}


def _save_checkpoint(checkpoint_path: Path | None, spec_sha: str, rows: list[dict]) -> None:
    if checkpoint_path is None:
        return
    try:
        tmp = checkpoint_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"spec_sha256": spec_sha, "samples": rows}, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(checkpoint_path)
    except OSError:
        pass


def run(spec, output_dir, *, spec_sha: str = ""):
    execution = str(spec.get("execution") or "local").strip().lower()
    progress_env = os.environ.get("VLM_HUB_PROGRESS_FILE", "").strip()
    progress_path = Path(progress_env) if progress_env else None
    checkpoint_env = os.environ.get("VLM_HUB_CHECKPOINT_FILE", "").strip()
    checkpoint_path = Path(checkpoint_env) if checkpoint_env else None
    total_requested = len(spec["sample_ids"])

    if execution in ("api", "cloud", "colab", "kaggle_live"):
        from d03 import cloud_client
        from worker.api_infer import infer_via_vision_api

        samples = iter(read_samples(spec))
        first = next(samples, None)
        if first is None:
            raise ValueError("The pinned split contains no samples")
        prior_by_id = _load_checkpoint(checkpoint_path, spec_sha) if spec_sha else {}
        completed = []
        api_cfg = spec.get("api_config") or {}
        cloud_cfg = spec.get("cloud_config") or {}
        api_state = {"active_model": api_cfg.get("model") or ""}
        cloud_hw = None
        cloud_batch_size = max(1, min(16, int(os.environ.get("VLM_CLOUD_INFER_BATCH_SIZE") or "8")))
        pending_cloud_batch = []
        consecutive_cloud_errors = 0

        def _flush_cloud_batch() -> None:
            nonlocal cloud_hw, consecutive_cloud_errors
            if not pending_cloud_batch:
                return
            batch_items = [entry["payload"] for entry in pending_cloud_batch]
            try:
                remote = cloud_client.remote_infer_batch(
                    model_id=spec["model"]["id"],
                    model_revision=spec["model"].get("revision"),
                    adapter=spec["model"].get("adapter"),
                    max_new_tokens=spec["max_new_tokens"],
                    platform=str(cloud_cfg.get("platform") or ("kaggle_live" if execution == "kaggle_live" else "colab")),
                    base_url=cloud_cfg.get("url") or None,
                    items=batch_items,
                )
                consecutive_cloud_errors = 0
                cloud_hw = remote.get("hardware") or cloud_hw
                out_by_id = {
                    str(item.get("sample_id")): item
                    for item in (remote.get("outputs") or [])
                    if isinstance(item, dict)
                }
                for entry in pending_cloud_batch:
                    row = entry["row"]
                    sid = row["sample_id"]
                    out_row = out_by_id.get(sid) or {}
                    answer = str(out_row.get("response") or "")
                    if out_row.get("status") == "completed" and answer.strip():
                        row["response"] = answer
                    else:
                        err_msg = out_row.get("error") or "empty cloud generation"
                        row.update(status="failed", error=f"Inference failed: {str(err_msg)[:160]}")
                        if entry["has_images"] and "image_sha256" not in row:
                            entry["target"].unlink(missing_ok=True)
                    completed.append(row)
                    print(f"{sid}: {row['status']}", flush=True)
            except cloud_client.CloudWorkerError as err:
                if err.status in (401, 403):
                    raise RuntimeError(str(err)) from None
                consecutive_cloud_errors += 1
                if consecutive_cloud_errors >= 3:
                    raise RuntimeError(f"GPU Cloud Worker lỗi liên tiếp 3 lô: {err}") from None
                for entry in pending_cloud_batch:
                    row = entry["row"]
                    row.update(status="failed", error=f"Inference failed: {type(err).__name__}: {str(err)[:160]}")
                    completed.append(row)
                    print(f"{row['sample_id']}: {row['status']}", flush=True)
            except Exception as err:
                for entry in pending_cloud_batch:
                    row = entry["row"]
                    row.update(status="failed", error=f"Inference failed: {type(err).__name__}: {str(err)[:160]}")
                    completed.append(row)
                    print(f"{row['sample_id']}: {row['status']}", flush=True)
            finally:
                pending_cloud_batch.clear()
                _write_progress_file(
                    progress_path,
                    requested=total_requested,
                    completed_rows=completed,
                    current_sample_id=completed[-1]["sample_id"] if completed else None,
                )
                if spec_sha:
                    _save_checkpoint(checkpoint_path, spec_sha, completed)

        _write_progress_file(progress_path, requested=total_requested, completed_rows=completed)

        for sample_id, question, reference, metadata, images in chain([first], samples):
            target = output_dir / f"{sample_id}.png"
            cached_row = prior_by_id.get(sample_id)
            if cached_row is not None:
                with ExitStack() as stack:
                    for image in images.values():
                        stack.enter_context(image)
                    if images and not target.is_file():
                        save_image_preview(images, target)
                completed.append(cached_row)
                if len(completed) % cloud_batch_size == 0:
                    _write_progress_file(
                        progress_path,
                        requested=total_requested,
                        completed_rows=completed,
                        current_sample_id=sample_id,
                    )
                continue

            row = {
                "sample_id": sample_id, "question": question,
                "reference": reference, "metadata": metadata, "status": "completed", "response": None,
            }
            with ExitStack() as stack:
                for image in images.values():
                    stack.enter_context(image)
                if images:
                    save_image_preview(images, target)
                    if target.stat().st_size <= 12 * 1024 * 1024:
                        row["image_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
                    else:
                        metadata["image_unavailable"] = "Ảnh vượt giới hạn xem trước 12 MiB."
                prompt = question
                if spec["protocol"] in {"yes-no", "pope", "hallusionbench"}:
                    prompt += "\nAnswer with Yes or No only."
                mmmu = spec["protocol"] == "mmmu-pro"
                standard = mmmu and spec["dataset"]["config"] != "vision"
                if standard or (not mmmu and "options" in metadata):
                    choices = "\n".join(f"{letter}. {answer}" for letter, answer in zip(ascii_uppercase, metadata["options"]))
                    prompt += f"\n\n{choices}"
                if mmmu or "options" in metadata:
                    prompt += "\nAnswer with only the option letter."
                img_list = [images[idx] for idx in sorted(images)]
                if execution == "api":
                    try:
                        answer, _active = infer_via_vision_api(
                            prompt=prompt,
                            images=img_list,
                            provider=api_cfg.get("provider") or "gemini",
                            base_url=api_cfg.get("base_url") or None,
                            model=api_cfg.get("model") or None,
                            max_new_tokens=spec["max_new_tokens"],
                            model_state=api_state,
                        )
                        if not answer.strip():
                            raise ValueError("empty generation")
                        row["response"] = answer
                    except Exception as error:
                        row.update(status="failed", error=f"Inference failed: {type(error).__name__}: {str(error)[:160]}")
                    finally:
                        if images and "image_sha256" not in row:
                            target.unlink(missing_ok=True)
                    completed.append(row)
                    print(f"{sample_id}: {row['status']}", flush=True)
                    _write_progress_file(progress_path, requested=total_requested, completed_rows=completed, current_sample_id=sample_id)
                    if spec_sha and len(completed) % 4 == 0:
                        _save_checkpoint(checkpoint_path, spec_sha, completed)
                else:
                    pending_cloud_batch.append({
                        "row": row,
                        "target": target,
                        "has_images": bool(images),
                        "payload": {
                            "sample_id": sample_id,
                            "question": prompt,
                            "images_b64": [cloud_client.encode_pil_image(im, max_side=1024) for im in img_list],
                        },
                    })
                    if len(pending_cloud_batch) >= cloud_batch_size:
                        _flush_cloud_batch()

        _flush_cloud_batch()
        if len(completed) != len(spec["sample_ids"]):
            raise ValueError("The pinned split contains fewer samples than requested")
        runtime = (
            {
                "device": "api",
                "dtype": "remote",
                "gpu": None,
                "provider": api_cfg.get("provider") or "gemini",
                "model": api_state.get("active_model") or api_cfg.get("model"),
            }
            if execution == "api"
            else {
                "device": f"cloud:{(cloud_hw or {}).get('platform', 'colab')}",
                "dtype": "remote-gpu",
                "gpu": (cloud_hw or {}).get("gpu"),
                "vram_gb": (cloud_hw or {}).get("vram_gb"),
            }
        )
        return completed, runtime

    import torch
    import transformers

    samples = iter(read_samples(spec))
    first = next(samples, None)
    if first is None:
        raise ValueError("The pinned split contains no samples")
    device = os.environ.get("VLM_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is not available in the selected runtime")
    if spec["execution"] == "kaggle" and not device.startswith("cuda"):
        raise ValueError("Kaggle did not provision a CUDA accelerator")
    dtype = torch.float32
    if device.startswith("cuda"):
        with torch.cuda.device(device):
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    model_spec = spec["model"]
    adapter = None
    if model_spec.get("adapter") == "phi4":
        from worker.model_adapters.base import GenerationRequest
        from worker.model_adapters.mmhal_models import MMHAL_MODELS, MMHalModelAdapter

        profile = MMHAL_MODELS["phi4-multimodal-instruct"]
        if (model_spec["id"], model_spec["revision"]) != (profile.repo, profile.revision):
            raise ValueError("Unsupported Phi-4 code revision")
        os.environ.update(VLM_ALLOW_DOWNLOAD="1", VLM_DEVICE=device)
        adapter = MMHalModelAdapter(profile)
        adapter.load()
    else:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        options = {"revision": model_spec["revision"], "trust_remote_code": False, "token": False}
        processor = AutoProcessor.from_pretrained(model_spec["id"], **options)
        model = AutoModelForImageTextToText.from_pretrained(
            model_spec["id"], dtype=dtype, device_map="auto" if device == "cuda:0" else device,
            use_safetensors=True, **options,
        ).eval()
        if spec["execution"] == "kaggle" and model.device.type != "cuda":
            raise ValueError("The model did not fit in the Kaggle CUDA runtime")
    completed = []
    for sample_id, question, reference, metadata, images in chain([first], samples):
        row = {
            "sample_id": sample_id, "question": question,
            "reference": reference, "metadata": metadata, "status": "completed", "response": None,
        }
        with ExitStack() as stack:
            for image in images.values():
                stack.enter_context(image)
            target = output_dir / f"{sample_id}.png"
            if images:
                save_image_preview(images, target)
                if target.stat().st_size <= 12 * 1024 * 1024:
                    row["image_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
                else:
                    metadata["image_unavailable"] = "Ảnh vượt giới hạn xem trước 12 MiB."
            prompt = question
            if spec["protocol"] in {"yes-no", "pope", "hallusionbench"}:
                prompt += "\nAnswer with Yes or No only."
            mmmu = spec["protocol"] == "mmmu-pro"
            standard = mmmu and spec["dataset"]["config"] != "vision"
            if standard or (not mmmu and "options" in metadata):
                choices = "\n".join(f"{letter}. {answer}" for letter, answer in zip(ascii_uppercase, metadata["options"]))
                prompt += f"\n\n{choices}"
            if mmmu or "options" in metadata:
                prompt += "\nAnswer with only the option letter."
            try:
                if adapter is None:
                    messages = [{"role": "user", "content": message_content(prompt, images, inline_images=standard)}]
                    inputs = processor.apply_chat_template(
                        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
                    ).to(model.device)
                    with torch.inference_mode():
                        tokens = model.generate(**inputs, do_sample=False, max_new_tokens=spec["max_new_tokens"])
                    if not model.config.is_encoder_decoder:
                        tokens = tokens[:, inputs["input_ids"].shape[-1]:]
                    answer = processor.batch_decode(tokens, skip_special_tokens=True)[0]
                else:
                    answer = adapter.generate(GenerationRequest(sample_id, prompt, target, spec["max_new_tokens"])).raw_response
                if not answer.strip():
                    raise ValueError("empty generation")
                row["response"] = answer
            except (AttributeError, OSError, TypeError, RuntimeError, ValueError) as error:
                row.update(status="failed", error=f"Inference failed: {type(error).__name__}")
            finally:
                if images and "image_sha256" not in row:
                    target.unlink(missing_ok=True)
        completed.append(row)
        print(f"{sample_id}: {row['status']}", flush=True)
        _write_progress_file(progress_path, requested=total_requested, completed_rows=completed, current_sample_id=sample_id)
    if len(completed) != len(spec["sample_ids"]):
        raise ValueError("The pinned split contains fewer samples than requested")
    if adapter is not None:
        adapter.close()
    return completed, {
        "device": device, "dtype": str(torch.float16 if adapter is not None else dtype),
        "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
        "torch": torch.__version__, "transformers": transformers.__version__,
    }


def main(spec_path, output_path):
    if os.environ.get("VLM_HF_CACHE_DIR"):
        os.environ["HF_HUB_CACHE"] = os.environ["VLM_HF_CACHE_DIR"]
    spec_bytes = Path(spec_path).read_bytes()
    spec = json.loads(spec_bytes)
    spec_sha = hashlib.sha256(spec_bytes).hexdigest()
    target = Path(output_path)
    rows, runtime = run(spec, target.parent, spec_sha=spec_sha)
    result = {
        "run_id": spec["run_id"], "spec_sha256": spec_sha,
        "model": spec["model"], "dataset": spec["dataset"], "runtime": runtime, "samples": rows,
    }
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    temporary.replace(target)


if __name__ == "__main__":
    main(*sys.argv[1:])
