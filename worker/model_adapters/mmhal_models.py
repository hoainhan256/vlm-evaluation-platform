from collections.abc import Mapping
from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .base import GenerationRequest, GenerationResult, ModelAdapterError, ModelIdentity, ModelInputError, move_inputs_to


@dataclass(frozen=True)
class MMHalModel:
    repo: str
    revision: str
    label: str
    params: str
    max_new_tokens: int
    prompt_template_id: str
    python_env: str | None = None
    architecture: str = "qwen3_vl"

    def snapshot_is_cached(self) -> bool:
        home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
        hub = Path(os.environ.get("VLM_HF_CACHE_DIR") or os.environ.get("HF_HUB_CACHE") or home / "hub")
        snapshot = hub.expanduser() / ("models--" + self.repo.replace("/", "--")) / "snapshots" / self.revision
        try:
            index = json.loads((snapshot / "model.safetensors.index.json").read_text(encoding="utf-8"))
            files = set(index["weight_map"].values())
            return bool(files) and all((snapshot / name).is_file() for name in files)
        except (OSError, ValueError, KeyError):
            return False

    def is_ready(self) -> bool:
        if self.python_env:
            executable = os.environ.get(self.python_env)
            if not executable or not Path(executable).is_file():
                return False
        return self.snapshot_is_cached() or os.environ.get("VLM_ALLOW_DOWNLOAD", "").lower() in {"1", "true", "yes"}


MMHAL_MODELS = {
    "qwen3-vl-4b-instruct": MMHalModel(
        "Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "Qwen3-VL 4B Instruct", "4 tỷ tham số", 512, "mmhal-qwen3-kaggle-v1",
    ),
    "phi4-multimodal-instruct": MMHalModel(
        "microsoft/Phi-4-multimodal-instruct", "93f923e1a7727d1c4f446756212d9d3e8fcc5d81",
        "Phi-4 Multimodal Instruct", "5,6 tỷ tham số", 256, "mmhal-phi4-notebook-v1", "VLM_PHI4_PYTHON",
    ),
    "qwen2.5-vl-7b-instruct": MMHalModel(
        "Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "Qwen2.5-VL 7B Instruct", "7B", 512, "mmhal-qwen25-kaggle-v1",
        architecture="qwen2_5_vl",
    ),
}


class MMHalModelAdapter:
    def __init__(
        self,
        profile: MMHalModel,
        *,
        device: str | None = None,
        cache_dir: Path | str | None = None,
        local_files_only: bool | None = None,
        allow_float16_fallback: bool = False,
    ) -> None:
        self.profile = profile
        self.device = device or os.environ.get("VLM_DEVICE", "cuda:0")
        self.allow_float16_fallback = bool(allow_float16_fallback)
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else os.environ.get("VLM_HF_CACHE_DIR")
        if local_files_only is None:
            self.local_files_only = os.environ.get("VLM_ALLOW_DOWNLOAD", "").lower() not in {"1", "true", "yes"}
        else:
            self.local_files_only = bool(local_files_only)
        self._model = None
        self._processor = None
        self._torch = None
        self._offload = None

    @property
    def identity(self) -> ModelIdentity:
        return ModelIdentity(self.profile.repo, self.profile.revision, self.profile.revision, "transformers-local")

    def load(self) -> None:
        if self._model is not None:
            return
        phi = self.profile.python_env is not None
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoProcessor

            if not phi:
                if self.profile.architecture == "qwen2_5_vl":
                    from transformers import Qwen2_5_VLForConditionalGeneration as QwenVLCausalLM
                elif self.profile.architecture == "qwen3_vl":
                    from transformers import Qwen3VLForConditionalGeneration as QwenVLCausalLM
                else:
                    raise ModelAdapterError(
                        f"Unsupported Qwen architecture: {self.profile.architecture!r}"
                    )

            device = torch.device(self.device)
            if device.type != "cuda" or not torch.cuda.is_available() or device.index is None:
                raise ModelAdapterError("Select an available CUDA device using VLM_DEVICE=cuda:N")
            self._torch = torch
            with torch.cuda.device(device):
                gib = 1024 ** 3
                available, _ = torch.cuda.mem_get_info(device)
                gpu_budget = max(4 * gib, available - int(1.5 * gib))
                if gpu_budget < gib:
                    raise ModelAdapterError("Less than 3 GiB of GPU memory is free for this model")
                shared = {
                    "revision": self.profile.revision,
                    "cache_dir": self.cache_dir,
                    "local_files_only": self.local_files_only,
                    "trust_remote_code": phi,
                }
                self._processor = AutoProcessor.from_pretrained(self.profile.repo, **shared)
                self._offload = TemporaryDirectory(prefix="vlm-model-offload-")
                load_options = {
                    "device_map": "auto",
                    "max_memory": {device.index: gpu_budget, "cpu": "10GiB" if phi else "6GiB"},
                    "offload_folder": self._offload.name,
                    "use_safetensors": True,
                }
                if phi:
                    self._model = AutoModelForCausalLM.from_pretrained(
                        self.profile.repo, torch_dtype=torch.float16, _attn_implementation="eager",
                        low_cpu_mem_usage=True, **shared, **load_options,
                    ).eval()
                else:
                    if torch.cuda.is_bf16_supported(including_emulation=False):
                        model_dtype = torch.bfloat16
                    elif self.allow_float16_fallback:
                        model_dtype = torch.float16
                    else:
                        raise ModelAdapterError(
                            f"{self.profile.label} MMHal requires native BF16"
                        )
                    qwen_kwargs = {
                        "dtype": model_dtype,
                        **shared,
                        **load_options,
                    }
                    try:
                        self._model = QwenVLCausalLM.from_pretrained(
                            self.profile.repo,
                            attn_implementation="sdpa",
                            **qwen_kwargs,
                        ).eval()
                    except (ImportError, TypeError, ValueError, RuntimeError) as sdpa_exc:
                        try:
                            self._model = QwenVLCausalLM.from_pretrained(
                                self.profile.repo,
                                attn_implementation="eager",
                                **qwen_kwargs,
                            ).eval()
                        except (ImportError, TypeError, ValueError, RuntimeError):
                            raise sdpa_exc
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            self.close()
            raise ModelAdapterError(f"Could not load {self.profile.repo}: {exc}") from exc

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if request.image_path is None and not request.allow_text_only:
            raise ModelInputError("MMHal inference requires a local image")
        if request.image_path is not None and not request.image_path.is_file():
            raise ModelInputError("Input image file does not exist")
        self.load()
        from PIL import Image

        start = perf_counter()
        try:
            original = None
            if request.image_path is not None:
                with Image.open(request.image_path) as source:
                    original = source.convert("RGB")
            if self.profile.python_env:
                if original is None:
                    prompt = f"<|user|>{request.question}<|end|><|assistant|>"
                    inputs = self._processor(text=prompt, return_tensors="pt")
                else:
                    with original:
                        prompt = f"<|user|><|image_1|>{request.question}<|end|><|assistant|>"
                        original.thumbnail((720, 720), Image.Resampling.LANCZOS)
                        inputs = self._processor(text=prompt, images=original, return_tensors="pt")
                inputs = move_inputs_to(inputs, self._model.device)
            elif original is None:
                messages = [{"role": "user", "content": [{"type": "text", "text": request.question}]}]
                prompt = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                try:
                    raw = self._processor(text=[prompt], padding=True, return_tensors="pt")
                except (TypeError, ValueError):
                    tokenizer = getattr(self._processor, "tokenizer", None) or self._processor
                    try:
                        raw = tokenizer([prompt], padding=True, return_tensors="pt")
                    except (TypeError, ValueError):
                        raw = tokenizer(prompt, return_tensors="pt")
                inputs = move_inputs_to(raw, self.device)
            else:
                with original:
                    prompt, inputs = self._qwen_inputs(original, request.question, Image.Resampling.LANCZOS)
            generate_kwargs = {"max_new_tokens": request.max_new_tokens, "do_sample": False}
            if request.output_scores:
                generate_kwargs["return_dict_in_generate"] = True
                generate_kwargs["output_scores"] = True
            with self._torch.inference_mode():
                outputs = self._model.generate(**inputs, **generate_kwargs)
            sequence = outputs.sequences if hasattr(outputs, "sequences") else outputs
            tokens = sequence[:, inputs["input_ids"].shape[1]:]
            text = self._processor.batch_decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )[0].strip()
            probs = None
            if request.output_scores:
                tokenizer = getattr(self._processor, "tokenizer", None) or self._processor
                from worker.hallusion.probs import extract_yes_no_probs

                scores = getattr(outputs, "scores", None)
                if not scores:
                    raise ModelAdapterError(f"{self.profile.repo} returned no scores on {request.sample_id}")
                probs = extract_yes_no_probs(scores[0], tokenizer)
        except (OSError, ValueError, RuntimeError) as exc:
            raise ModelAdapterError(f"{self.profile.repo} failed on {request.sample_id}: {exc}") from exc
        if not text:
            raise ModelAdapterError(f"{self.profile.repo} returned an empty answer for {request.sample_id}")
        length = tokens.shape[1]
        eos = self._model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, (list, tuple)) else (eos,)
        reason = "stop" if length and tokens[0, -1].item() in eos_ids else "unknown"
        if reason == "unknown" and length == request.max_new_tokens:
            reason = "length"
        if self.profile.python_env:
            del inputs, sequence, tokens
        return GenerationResult(
            request.sample_id,
            text,
            (perf_counter() - start) * 1000,
            length,
            reason,
            prompt,
            probs,
        )

    def _qwen_inputs(self, image, question: str, resampling):
        longest = max(image.size)
        resized = image
        if longest > 1024:
            scale = 1024 / longest
            size = tuple(max(1, round(side * scale)) for side in image.size)
            resized = image.resize(size, resampling)
        try:
            messages = [{"role": "user", "content": [
                {"type": "image", "image": resized}, {"type": "text", "text": question},
            ]}]
            prompt = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            raw = None
            if self.profile.architecture == "qwen2_5_vl":
                # Qwen2.5-VL's processor natively expands image placeholders when
                # apply_chat_template is called in tokenize=True mode.
                try:
                    raw = self._processor.apply_chat_template(
                        messages,
                        tokenize=True,
                        add_generation_prompt=True,
                        return_tensors="pt",
                        return_dict=True,
                    )
                    if not isinstance(raw, Mapping) or "input_ids" not in raw:
                        raw = None
                except (AttributeError, TypeError, ValueError):
                    raw = None
            if raw is None:
                raw = self._processor(text=[prompt], images=[resized], padding=True, return_tensors="pt")
            return prompt, move_inputs_to(raw, self.device)
        finally:
            if resized is not image:
                resized.close()

    def close(self) -> None:
        self._model = None
        self._processor = None
        gc.collect()
        if self._offload is not None:
            self._offload.cleanup()
            self._offload = None
        if self._torch is not None and self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()
