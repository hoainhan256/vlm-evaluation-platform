from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from worker.model_adapters import GenerationRequest, ModelAdapterError, ModelInputError
from worker.model_adapters.mmhal_models import MMHalModel, MMHalModelAdapter
from worker.model_adapters.smolvlm2 import SmolVLM2Adapter, SmolVLM2Config

from .probs import extract_yes_no_probs
from .schemas import HallusionSchemaError, get_model_spec, load_models_config
from .vcd import (
    VCD_DEFAULT_ALPHA,
    VCD_DEFAULT_BETA,
    VCD_DEFAULT_NOISE_STEP,
    VCDLogitsProcessor,
    add_diffusion_noise,
)


def _move_inputs(inputs: Any, device: Any, dtype: Any = None) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in dict(inputs).items():
        if value is None:
            continue
        if hasattr(value, "to"):
            is_float = getattr(value, "is_floating_point", None)
            if dtype is not None and callable(is_float) and is_float():
                moved[key] = value.to(device=device, dtype=dtype)
            else:
                moved[key] = value.to(device=device)
        else:
            moved[key] = value
    return moved


def _resize_longest(image: Any, longest_side: int) -> Any:
    from PIL import Image

    longest = max(image.size)
    if longest <= longest_side:
        return image
    scale = longest_side / longest
    size = tuple(max(1, round(side * scale)) for side in image.size)
    return image.resize(size, Image.Resampling.LANCZOS)


class _AutoHFAdapter:
    def __init__(
        self,
        spec: dict[str, Any],
        *,
        device: str,
        cache_dir: Path | None,
        local_files_only: bool,
        dtype_name: str,
    ) -> None:
        self.spec = spec
        self.device = device
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self.dtype_name = dtype_name
        self._model = None
        self._processor = None
        self._torch = None
        self._dtype = None

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig
        except ImportError as exc:
            raise ModelAdapterError("Install the CUDA PyTorch and transformers runtime dependencies") from exc
        self._torch = torch
        device = torch.device(self.device)
        dtype = getattr(torch, self.dtype_name)
        shared = {
            "revision": self.spec["revision"],
            "cache_dir": self.cache_dir,
            "local_files_only": self.local_files_only,
            "trust_remote_code": bool(self.spec.get("trust_remote_code", False)),
        }
        try:
            self._processor = AutoProcessor.from_pretrained(self.spec["repo_id"], **shared)
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.spec["repo_id"],
                dtype=dtype,
                use_safetensors=True,
                **shared,
            ).to(device).eval()
            self._dtype = dtype
            self._generation_config = GenerationConfig
        except (OSError, ValueError, RuntimeError) as exc:
            self.close()
            raise ModelAdapterError(f"Could not load {self.spec['repo_id']}: {exc}") from exc

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self.load()
        torch = self._torch
        model = self._model
        processor = self._processor
        image = None
        if request.image_path is not None:
            from PIL import Image

            if not Path(request.image_path).is_file():
                raise ModelInputError("Input image file does not exist")
            with Image.open(request.image_path) as source:
                image = source.convert("RGB")
        content = []
        if image is not None:
            content.append({"type": "image"})
        content.append({"type": "text", "text": request.question})
        messages = [{"role": "user", "content": content}]
        started = perf_counter()
        try:
            prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            if image is None:
                try:
                    raw = processor(text=prompt, return_tensors="pt")
                except (TypeError, ValueError):
                    raw = self._tokenizer()(prompt, return_tensors="pt")
            else:
                raw = processor(text=prompt, images=[image], return_tensors="pt")
            inputs = _move_inputs(raw, model.device, self._dtype)
            generation = self._generation_config(
                do_sample=False,
                num_beams=1,
                max_new_tokens=request.max_new_tokens,
                bos_token_id=model.generation_config.bos_token_id,
                eos_token_id=model.generation_config.eos_token_id,
                pad_token_id=model.generation_config.pad_token_id,
                use_cache=True,
            )
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    generation_config=generation,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            sequence = outputs.sequences
            tokens = sequence[0, inputs["input_ids"].shape[-1]:].tolist()
            answer = processor.decode(tokens, skip_special_tokens=True)
            probs = extract_yes_no_probs(outputs.scores[0], self._tokenizer())
        except (OSError, ValueError, RuntimeError) as exc:
            raise ModelAdapterError(f"{self.spec['repo_id']} generation failed: {exc}") from exc
        if not answer.strip():
            raise ModelAdapterError(f"{self.spec['repo_id']} returned an empty response")
        eos = generation.eos_token_id
        eos_ids = eos if isinstance(eos, (list, tuple)) else [eos]
        reason = "stop" if tokens and tokens[-1] in eos_ids else "unknown"
        if reason == "unknown" and len(tokens) >= request.max_new_tokens:
            reason = "length"
        return GenerationResult(
            sample_id=request.sample_id,
            raw_response=answer,
            elapsed_ms=(perf_counter() - started) * 1000,
            generated_tokens=len(tokens),
            finish_reason=reason,
            prompt=prompt,
            yes_no_probs=probs,
        )

    def _tokenizer(self) -> Any:
        return getattr(self._processor, "tokenizer", None) or self._processor

    def close(self) -> None:
        self._model = None
        self._processor = None


class HallusionModelRuntime:
    def __init__(
        self,
        slug: str,
        *,
        env: str = "local",
        device: str | None = None,
        cache_dir: Path | str | None = None,
        allow_download: bool = False,
        dtype: str | None = None,
        models_path: Path | str | None = None,
        vcd_max_new_tokens: int = 16,
    ) -> None:
        if env not in {"local", "kaggle"}:
            raise ValueError("env must be 'local' or 'kaggle'")
        config = load_models_config(Path(models_path) if models_path is not None else None)
        self.spec = get_model_spec(slug, Path(models_path) if models_path is not None else None)
        self.env = env
        self.prompt_template = config["prompt_template"]
        self.generation_defaults = dict(config["generation_defaults"])
        self.vcd_max_new_tokens = int(vcd_max_new_tokens)
        self.device = device or os.environ.get("VLM_DEVICE") or "cuda:0"
        resolved_cache = cache_dir if cache_dir is not None else self._default_cache_dir()
        self.cache_dir = Path(resolved_cache).expanduser() if resolved_cache is not None else None
        self.local_files_only = env == "local" and not allow_download
        self.dtype_name = dtype or self.spec["default_dtype"]
        self._adapter: Any = None
        self._torch: Any = None

    def _default_cache_dir(self) -> Path | None:
        configured = os.environ.get("VLM_HF_CACHE_DIR")
        if configured:
            return Path(configured).expanduser()
        if self.env == "local":
            candidate = Path(__file__).resolve().parents[2] / ".hf_cache"
            if candidate.is_dir():
                return candidate
        return None

    def build_prompt(self, question: str) -> str:
        return self.prompt_template.format(question=str(question).strip())

    def runtime_info(self) -> dict[str, Any]:
        gpu = None
        try:
            import torch

            if torch.cuda.is_available():
                gpu = torch.cuda.get_device_name(0)
        except Exception:
            gpu = os.environ.get("VLM_GPU_NAME") or None
        return {"env": self.env, "gpu": gpu, "dtype": self.dtype_name}

    def _create_adapter(self) -> Any:
        kind = self.spec["adapter"]
        if kind == "smolvlm2":
            config = SmolVLM2Config(
                cache_dir=self.cache_dir,
                revision=self.spec["revision"],
                processor_revision=self.spec["revision"],
                device=self.device,
                local_files_only=self.local_files_only,
                portable=self.device == "cpu",
                model_id=self.spec["repo_id"],
            )
            return SmolVLM2Adapter(config)
        if kind in {"qwen3", "phi4"}:
            profile = MMHalModel(
                repo=self.spec["repo_id"],
                revision=self.spec["revision"],
                label=self.spec["label"],
                params=str(self.spec.get("params", "")),
                max_new_tokens=self.generation_defaults["max_new_tokens"],
                prompt_template_id="hallusionbench-shared-v1",
                python_env=self.spec.get("python_env"),
            )
            return MMHalModelAdapter(
                profile,
                device=self.device,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
            )
        if kind == "auto_hf":
            return _AutoHFAdapter(
                self.spec,
                device=self.device,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
                dtype_name=self.dtype_name,
            )
        raise HallusionSchemaError(f"Unsupported adapter kind: {kind!r}")

    def load(self) -> None:
        if self._adapter is not None:
            return
        adapter = self._create_adapter()
        adapter.load()
        self._adapter = adapter
        self._torch = getattr(adapter, "_torch", None)

    def close(self) -> None:
        if self._adapter is not None:
            self._adapter.close()
            self._adapter = None
        self._torch = None

    def _tokenizer(self) -> Any:
        processor = self._adapter._processor
        return getattr(processor, "tokenizer", None) or processor

    def _load_pil_image(self, image_path: Any, image: Any) -> Any:
        from PIL import Image

        if image is not None:
            return image
        if image_path is None:
            return None
        target = Path(image_path)
        if not target.is_file():
            raise ModelInputError("Input image file does not exist")
        with Image.open(target) as source:
            return source.convert("RGB")

    def _prepare_inputs(self, prompt_text: str, image_path: Any = None, *, image: Any = None) -> dict[str, Any]:
        self.load()
        adapter = self._adapter
        processor = adapter._processor
        model = adapter._model
        kind = self.spec["adapter"]
        pil = self._load_pil_image(image_path, image)
        if kind in {"smolvlm2", "auto_hf"}:
            content = []
            if pil is not None:
                content.append({"type": "image"})
            content.append({"type": "text", "text": prompt_text})
            messages = [{"role": "user", "content": content}]
            rendered = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            if pil is None:
                try:
                    raw = processor(text=rendered, return_tensors="pt")
                except (TypeError, ValueError):
                    raw = self._tokenizer()(rendered, return_tensors="pt")
            else:
                raw = processor(text=rendered, images=[pil], return_tensors="pt")
            dtype = getattr(adapter, "_dtype", None)
            return _move_inputs(raw, model.device, dtype)
        if kind == "qwen3":
            content = []
            resized = None
            if pil is not None:
                resized = _resize_longest(pil, 1024)
                content.append({"type": "image", "image": resized})
            content.append({"type": "text", "text": prompt_text})
            try:
                rendered = processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if pil is None:
                    try:
                        raw = processor(text=[rendered], padding=True, return_tensors="pt")
                    except (TypeError, ValueError):
                        raw = self._tokenizer()(rendered, return_tensors="pt")
                else:
                    raw = processor(text=[rendered], images=[resized], padding=True, return_tensors="pt")
            finally:
                if resized is not None and resized is not pil:
                    resized.close()
            return _move_inputs(raw, model.device)
        if kind == "phi4":
            if pil is None:
                rendered = f"<|user|>{prompt_text}<|end|><|assistant|>"
                raw = processor(text=rendered, return_tensors="pt")
            else:
                rendered = f"<|user|><|image_1|>{prompt_text}<|end|><|assistant|>"
                clipped = pil.copy()
                try:
                    from PIL import Image

                    clipped.thumbnail((720, 720), Image.Resampling.LANCZOS)
                    raw = processor(text=rendered, images=clipped, return_tensors="pt")
                finally:
                    clipped.close()
            return _move_inputs(raw, model.device)
        raise HallusionSchemaError(f"Unsupported adapter kind: {kind!r}")

    def generate_yesno(self, prompt_text: str, image_path: Any = None) -> dict[str, Any]:
        self.load()
        request = GenerationRequest(
            sample_id=Path(image_path).stem if image_path is not None else "text-only",
            question=prompt_text,
            image_path=Path(image_path) if image_path is not None else None,
            max_new_tokens=self.generation_defaults["max_new_tokens"],
        )
        result = self._adapter.generate(request)
        return {
            "raw_response": result.raw_response,
            "yes_no_probs": result.yes_no_probs,
            "prompt": prompt_text,
            "elapsed_ms": result.elapsed_ms,
            "finish_reason": result.finish_reason,
            "generated_tokens": result.generated_tokens,
        }

    def score_yesno(self, prompt_text: str, image_path: Any = None, *, image: Any = None) -> dict[str, Any]:
        self.load()
        torch = self._torch
        model = self._adapter._model
        inputs = self._prepare_inputs(prompt_text, image_path, image=image)
        with torch.inference_mode():
            outputs = model(**inputs, use_cache=False)
        logits = outputs.logits[:, -1, :]
        return extract_yes_no_probs(logits[0], self._tokenizer())

    def vcd_generate(
        self,
        prompt_text: str,
        image_path: Any,
        *,
        alpha: float = VCD_DEFAULT_ALPHA,
        beta: float = VCD_DEFAULT_BETA,
        noise_step: int = VCD_DEFAULT_NOISE_STEP,
        seed: int = 42,
        sample_id: str = "",
        max_new_tokens: int | None = None,
    ) -> dict[str, Any]:
        self.load()
        if image_path is None:
            raise ModelInputError("VCD requires an input image")
        max_tokens = self.vcd_max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        started = perf_counter()
        try:
            generated, first_probs, finish_reason = self._greedy_vcd(
                prompt_text, image_path, alpha, beta, noise_step, seed, sample_id, max_tokens, use_cache=True
            )
        except (TypeError, ValueError, RuntimeError):
            generated, first_probs, finish_reason = self._greedy_vcd(
                prompt_text, image_path, alpha, beta, noise_step, seed, sample_id, max_tokens, use_cache=False
            )
        text = self._tokenizer().decode(generated, skip_special_tokens=True)
        if not str(text).strip():
            raise ModelAdapterError("VCD returned an empty response")
        return {
            "raw_response": text,
            "yes_no_probs": first_probs,
            "prompt": prompt_text,
            "elapsed_ms": (perf_counter() - started) * 1000,
            "finish_reason": finish_reason,
            "generated_tokens": len(generated),
        }

    def _greedy_vcd(
        self,
        prompt_text: str,
        image_path: Any,
        alpha: float,
        beta: float,
        noise_step: int,
        seed: int,
        sample_id: str,
        max_new_tokens: int,
        *,
        use_cache: bool,
    ) -> tuple[list[int], dict[str, Any], str]:
        torch = self._torch
        model = self._adapter._model
        tokenizer = self._tokenizer()
        base = self._prepare_inputs(prompt_text, image_path)
        if base.get("pixel_values") is None:
            raise ModelInputError("VCD model inputs contain no pixel_values")
        noisy_base = dict(base)
        noisy_base["pixel_values"] = add_diffusion_noise(
            base["pixel_values"], noise_step, seed=seed, sample_id=sample_id
        )
        logits_processor = VCDLogitsProcessor(alpha=alpha, beta=beta)
        eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        eos_ids: set[int] = set()
        if isinstance(eos, (list, tuple)):
            eos_ids.update(int(value) for value in eos if isinstance(value, int) and not isinstance(value, bool))
        elif isinstance(eos, int) and not isinstance(eos, bool):
            eos_ids.add(eos)
        dtype = base["input_ids"].dtype
        device = base["input_ids"].device
        generated: list[int] = []
        past_orig = None
        past_noisy = None
        first_probs = None
        finish_reason = "length"
        with torch.inference_mode():
            for step in range(max_new_tokens):
                if use_cache:
                    if past_orig is None:
                        out_orig = model(**base, use_cache=True)
                        out_noisy = model(**noisy_base, use_cache=True)
                    else:
                        last = torch.tensor([[generated[-1]]], dtype=dtype, device=device)
                        out_orig = model(input_ids=last, past_key_values=past_orig, use_cache=True)
                        out_noisy = model(input_ids=last, past_key_values=past_noisy, use_cache=True)
                    past_orig = getattr(out_orig, "past_key_values", None)
                    past_noisy = getattr(out_noisy, "past_key_values", None)
                    if past_orig is None or past_noisy is None:
                        raise RuntimeError("VCD model returned no KV cache")
                else:
                    full_orig = dict(base)
                    full_noisy = dict(noisy_base)
                    if generated:
                        gen = torch.tensor([generated], dtype=dtype, device=device)
                        full_orig["input_ids"] = torch.cat([base["input_ids"], gen], dim=1)
                        full_noisy["input_ids"] = torch.cat([noisy_base["input_ids"], gen], dim=1)
                        if full_orig.get("attention_mask") is not None and full_noisy.get("attention_mask") is not None:
                            ones = torch.ones_like(gen)
                            full_orig["attention_mask"] = torch.cat([base["attention_mask"], ones], dim=1)
                            full_noisy["attention_mask"] = torch.cat([noisy_base["attention_mask"], ones], dim=1)
                    out_orig = model(**full_orig, use_cache=False)
                    out_noisy = model(**full_noisy, use_cache=False)
                vcd_logits = logits_processor(out_orig.logits[:, -1, :], out_noisy.logits[:, -1, :])
                if step == 0:
                    first_probs = extract_yes_no_probs(vcd_logits[0], tokenizer)
                next_id = int(torch.argmax(vcd_logits, dim=-1)[0].item())
                generated.append(next_id)
                if next_id in eos_ids:
                    finish_reason = "stop"
                    break
        if first_probs is None:
            raise ModelAdapterError("VCD produced no first-step logits")
        return generated, first_probs, finish_reason
