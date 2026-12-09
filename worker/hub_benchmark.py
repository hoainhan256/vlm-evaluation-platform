"""Run a pinned image/question benchmark locally or inside a Kaggle notebook."""

from io import BytesIO
from itertools import chain, islice
import hashlib
import json
import os
from pathlib import Path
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
        yield sample_id, question, reference, metadata, prepared


def read_samples(spec):
    if spec["dataset"]["id"] == "Shengcao1006/MMHal-Bench":
        yield from read_mmhal(spec)
        return
    from datasets import ClassLabel, Image as DatasetImage, load_dataset
    from PIL import Image

    source = spec["dataset"]
    columns = spec["columns"]
    dataset = load_dataset(
        source["id"], source["config"], split=source["split"],
        revision=source["revision"], streaming=True, token=False,
    )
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
            yield sample_id, question.strip(), reference, metadata, None
            continue
        media = row.get(columns["image"])
        # Decode only bytes read from the dataset, never a filesystem path in a row.
        if not isinstance(media, dict) or not isinstance(media.get("bytes"), bytes):
            raise ValueError(f"{sample_id}: dataset must contain embedded image bytes")
        with Image.open(BytesIO(media["bytes"])) as image:
            prepared = image.convert("RGB")
        yield sample_id, question.strip(), reference if isinstance(reference, str) else None, metadata, prepared


def run(spec, output_dir):
    from contextlib import nullcontext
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
    for sample_id, question, reference, metadata, image in chain([first], samples):
        row = {
            "sample_id": sample_id, "question": question,
            "reference": reference, "metadata": metadata, "status": "completed", "response": None,
        }
        with (image if image is not None else nullcontext()):
            target = output_dir / f"{sample_id}.png"
            if image is not None:
                image.save(target, format="PNG")
                if target.stat().st_size <= 12 * 1024 * 1024:
                    row["image_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
                else:
                    metadata["image_unavailable"] = "Ảnh vượt giới hạn xem trước 12 MiB."
            prompt = question
            if spec["protocol"] in {"yes-no", "pope", "hallusionbench"}:
                prompt += "\nAnswer with Yes or No only."
            content = [{"type": "image", "image": image}] if image is not None else []
            messages = [{"role": "user", "content": [*content, {"type": "text", "text": prompt}]}]
            try:
                if adapter is None:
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
                if image is not None and "image_sha256" not in row:
                    target.unlink(missing_ok=True)
        completed.append(row)
        print(f"{sample_id}: {row['status']}", flush=True)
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
    target = Path(output_path)
    rows, runtime = run(spec, target.parent)
    result = {
        "run_id": spec["run_id"], "spec_sha256": hashlib.sha256(spec_bytes).hexdigest(),
        "model": spec["model"], "dataset": spec["dataset"], "runtime": runtime, "samples": rows,
    }
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    temporary.replace(target)


if __name__ == "__main__":
    main(*sys.argv[1:])
