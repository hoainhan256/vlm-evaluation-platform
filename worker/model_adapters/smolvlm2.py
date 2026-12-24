import gc
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from .base import (
    GenerationRequest,
    GenerationResult,
    ModelAdapterError,
    ModelIdentity,
    ModelInputError,
    move_inputs_to,
)

MODEL_ID = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
MODEL_REVISION = "be92141c8d0ceb98596a923c308ac2bbb4a7c466"
LIGHT_MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
LIGHT_MODEL_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"


@dataclass(frozen=True, slots=True)
class SmolVLM2Config:
    cache_dir: Path | None = None
    revision: str = MODEL_REVISION
    processor_revision: str = MODEL_REVISION
    device: str = "cuda:0"
    local_files_only: bool = True
    portable: bool = False
    model_id: str = MODEL_ID

    def __post_init__(self) -> None:
        for name in ("revision", "processor_revision"):
            if not re.fullmatch(r"[0-9a-f]{40}", getattr(self, name)):
                raise ModelInputError(f"{name} must be a pinned Hugging Face commit SHA")
        if not re.fullmatch(r"cuda:[0-9]+", self.device) and not (self.portable and self.device == "cpu"):
            raise ModelInputError("SmolVLM2 pilot requires an explicit cuda:N device")


class SmolVLM2Adapter:
    def __init__(self, config: SmolVLM2Config) -> None:
        self.config = config
        self._model = None
        self._processor = None
        self._torch = None
        self._generation_config = None
        self._image = None
        self._dtype = None

    @property
    def identity(self) -> ModelIdentity:
        return ModelIdentity(self.config.model_id, self.config.revision, self.config.processor_revision, "transformers-local")

    def load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from PIL import Image
            from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig
        except ImportError as exc:
            raise ModelAdapterError("Install the CUDA PyTorch and SmolVLM2 runtime dependencies") from exc

        self._torch = torch
        device = torch.device(self.config.device)
        self._dtype = torch.float32
        if device.type == "cuda":
            if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
                raise ModelAdapterError(f"CUDA device {device} is unavailable")
            with torch.cuda.device(device):
                native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
            if not native_bf16 and not self.config.portable:
                raise ModelAdapterError(f"CUDA device {device} does not support native BF16")
            self._dtype = torch.bfloat16 if native_bf16 else torch.float16
        shared = {
            "cache_dir": self.config.cache_dir,
            "local_files_only": self.config.local_files_only,
            "trust_remote_code": False,
        }
        try:
            self._processor = AutoProcessor.from_pretrained(
                self.config.model_id, revision=self.config.processor_revision, **shared
            )
            self._model = AutoModelForImageTextToText.from_pretrained(
                self.config.model_id,
                revision=self.config.revision,
                dtype=self._dtype,
                attn_implementation="sdpa",
                use_safetensors=True,
                **shared,
            ).to(device).eval()
        except (OSError, ValueError, RuntimeError) as exc:
            self.close()
            raise ModelAdapterError(f"Could not load the pinned SmolVLM2 checkpoint on {device}: {exc}") from exc
        self._generation_config = GenerationConfig
        self._image = Image

    def generate(self, request: GenerationRequest) -> GenerationResult:
        if request.image_path is None and not request.allow_text_only:
            raise ModelInputError("This SmolVLM2 adapter requires one local image")
        if request.image_path is not None and not request.image_path.is_file():
            raise ModelInputError("Input image file does not exist")
        self.load()
        torch = self._torch
        model = self._model
        processor = self._processor
        image = None
        if request.image_path is not None:
            try:
                with self._image.open(request.image_path) as source:
                    image = source.convert("RGB")
            except (OSError, ValueError, self._image.DecompressionBombError) as exc:
                raise ModelInputError("Could not decode the input image") from exc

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
                    inputs = processor(text=prompt, return_tensors="pt")
                except (TypeError, ValueError):
                    tokenizer = getattr(processor, "tokenizer", None) or processor
                    inputs = tokenizer(prompt, return_tensors="pt")
            else:
                with image:
                    inputs = processor(text=prompt, images=[image], return_tensors="pt")
            inputs = move_inputs_to(inputs, model.device, self._dtype)
            generation = self._generation_config(
                do_sample=False,
                num_beams=1,
                max_new_tokens=request.max_new_tokens,
                bos_token_id=model.generation_config.bos_token_id,
                eos_token_id=model.generation_config.eos_token_id,
                pad_token_id=model.generation_config.pad_token_id,
                use_cache=True,
            )
            generate_kwargs: dict[str, bool] = {}
            if request.output_scores:
                generate_kwargs["return_dict_in_generate"] = True
                generate_kwargs["output_scores"] = True
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    generation_config=generation,
                    **generate_kwargs,
                )
            sequence = outputs.sequences if hasattr(outputs, "sequences") else outputs
            tokens = sequence[0, inputs["input_ids"].shape[-1]:].tolist()
            answer = processor.decode(tokens, skip_special_tokens=True)
            probs = None
            if request.output_scores:
                tokenizer = getattr(processor, "tokenizer", None) or processor
                from worker.hallusion.probs import extract_yes_no_probs

                scores = getattr(outputs, "scores", None)
                if not scores:
                    raise ModelAdapterError("SmolVLM2 generation returned no scores")
                probs = extract_yes_no_probs(scores[0], tokenizer)
        except (OSError, ValueError, RuntimeError) as exc:
            raise ModelAdapterError(f"SmolVLM2 generation failed for {request.sample_id}: {exc}") from exc
        if not answer.strip():
            raise ModelAdapterError(f"SmolVLM2 returned an empty response for {request.sample_id}")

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

    def close(self) -> None:
        had_model = self._model is not None
        self._model = None
        self._processor = None
        if had_model:
            gc.collect()
        if had_model and self.config.device.startswith("cuda:"):
            with self._torch.cuda.device(self.config.device):
                self._torch.cuda.empty_cache()
