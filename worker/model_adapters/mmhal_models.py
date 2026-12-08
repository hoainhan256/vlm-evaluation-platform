"""Local runtimes for the Qwen3 and Phi-4 MMHal notebook protocols."""

from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .base import GenerationRequest, GenerationResult, ModelAdapterError, ModelIdentity, ModelInputError


@dataclass(frozen=True)
class MMHalModel:
    repo: str
    revision: str
    label: str
    params: str
    max_new_tokens: int
    prompt_template_id: str
    python_env: str | None = None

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
}


class MMHalModelAdapter:
    def __init__(self, profile: MMHalModel) -> None:
        self.profile = profile
        self.device = os.environ.get("VLM_DEVICE", "cuda:0")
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
                from transformers import Qwen3VLForConditionalGeneration

            device = torch.device(self.device)
            if device.type != "cuda" or not torch.cuda.is_available() or device.index is None:
                raise ModelAdapterError("Select an available CUDA device using VLM_DEVICE=cuda:N")
            self._torch = torch
            with torch.cuda.device(device):
                gib = 1024 ** 3
                available, _ = torch.cuda.mem_get_info(device)
                # Reserve space for image activations and generation on the display GPU.
                gpu_budget = min(8 * gib, available - 2 * gib)
                if gpu_budget < gib:
                    raise ModelAdapterError("Less than 3 GiB of GPU memory is free for this model")
                shared = {
                    "revision": self.profile.revision,
                    "cache_dir": os.environ.get("VLM_HF_CACHE_DIR"),
                    "local_files_only": os.environ.get("VLM_ALLOW_DOWNLOAD", "").lower() not in {"1", "true", "yes"},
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
                    if not torch.cuda.is_bf16_supported(including_emulation=False):
                        raise ModelAdapterError("Qwen3 MMHal requires native BF16")
                    self._model = Qwen3VLForConditionalGeneration.from_pretrained(
                        self.profile.repo, dtype=torch.bfloat16, **shared, **load_options,
                    ).eval()
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            self.close()
            raise ModelAdapterError(f"Could not load {self.profile.repo}: {exc}") from exc

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if request.image_path is None:
            raise ModelInputError("MMHal inference requires a local image")
        self.load()
        from PIL import Image

        start = perf_counter()
        try:
            with Image.open(request.image_path) as source:
                original = source.convert("RGB")
            with original:
                if self.profile.python_env:
                    prompt = f"<|user|><|image_1|>{request.question}<|end|><|assistant|>"
                    original.thumbnail((720, 720), Image.Resampling.LANCZOS)
                    self._torch.cuda.empty_cache()
                    inputs = self._processor(text=prompt, images=original, return_tensors="pt")
                    inputs = {key: tensor.to(self._model.device) for key, tensor in inputs.items() if tensor is not None}
                else:
                    prompt, inputs = self._qwen_inputs(original, request.question, Image.Resampling.LANCZOS)
            with self._torch.no_grad():
                sequence = self._model.generate(**inputs, max_new_tokens=request.max_new_tokens, do_sample=False)
            tokens = sequence[:, inputs["input_ids"].shape[1]:]
            text = self._processor.batch_decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )[0].strip()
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
            self._torch.cuda.empty_cache()
        return GenerationResult(request.sample_id, text, (perf_counter() - start) * 1000, length, reason, prompt)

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
            inputs = self._processor(text=[prompt], images=[resized], padding=True, return_tensors="pt").to(self.device)
            return prompt, inputs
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
