from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
import inspect
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Any

from worker.model_adapters import GenerationRequest, GenerationResult, ModelAdapterError, ModelInputError
from worker.model_adapters.mmhal_models import MMHalModel, MMHalModelAdapter
from worker.model_adapters.smolvlm2 import SmolVLM2Adapter, SmolVLM2Config

from .probs import average_yes_no_probs, extract_yes_no_probs
from .schemas import HallusionSchemaError, get_model_spec, load_models_config
from .vcd import (
    VCD_DEFAULT_ALPHA,
    VCD_DEFAULT_BETA,
    VCD_DEFAULT_NOISE_STEP,
    VCDLogitsProcessor,
    add_diffusion_noise,
    vcd_one_step_shared,
)

# HallusionBench has 346 unique images shared by 1129 questions; keeping the
# decoded RGB images in a small LRU avoids reopening/redecoding the same file
# for every question while bounding memory to the dataset's unique image count.
IMAGE_CACHE_MAXSIZE = 346

_QWEN3_ADAPTER_KINDS = frozenset({"qwen3", "qwen3_vl", "qwen3-vl"})
_QWEN25_ADAPTER_KINDS = frozenset(
    {"qwen2_5_vl", "qwen2_5-vl", "qwen2.5-vl", "qwen25", "qwen2.5"}
)
_QWEN_ADAPTER_KINDS = _QWEN3_ADAPTER_KINDS | _QWEN25_ADAPTER_KINDS


def _qwen_architecture(kind: str, spec: Mapping[str, Any]) -> str | None:
    """Resolve the MMHal Qwen loader family from the models.json entry."""
    if kind not in _QWEN_ADAPTER_KINDS:
        return None
    if kind in _QWEN25_ADAPTER_KINDS:
        return "qwen2_5_vl"
    repo_id = str(spec.get("repo_id", "")).lower()
    if "qwen2.5-vl" in repo_id or "qwen2_5-vl" in repo_id:
        return "qwen2_5_vl"
    return "qwen3_vl"


@lru_cache(maxsize=IMAGE_CACHE_MAXSIZE)
def _open_rgb_image_cached(path_str: str, mtime_ns: int, size: int) -> Any:
    del mtime_ns, size  # part of the cache key only
    from PIL import Image

    with Image.open(path_str) as source:
        return source.convert("RGB")


def image_cache_info() -> Any:
    return _open_rgb_image_cached.cache_info()


def clear_image_cache() -> None:
    _open_rgb_image_cached.cache_clear()


def _accepts_forward_kwarg(model: Any, name: str) -> bool:
    target = getattr(model, "forward", None)
    if not callable(target):
        target = model
    try:
        signature = inspect.signature(target)
    except (TypeError, ValueError):
        return False
    parameters = signature.parameters
    if name in parameters:
        return True
    return any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values())


def _last_token_logits(logits: Any) -> Any:
    if getattr(logits, "ndim", 0) == 2:
        return logits
    return logits[:, -1, :]


def build_mirrored_prompt(prompt_text: str) -> str:
    """Return a presentation-mirrored Yes/No prompt (no GT / no API)."""
    text = str(prompt_text)
    replacements = (
        ("Answer with Yes or No only.", "Answer with No or Yes only."),
        ("answer with yes or no only.", "answer with no or yes only."),
        ("Yes or No", "No or Yes"),
        ("yes or no", "no or yes"),
        ("YES or NO", "NO or YES"),
    )
    for source, target in replacements:
        if source in text:
            return text.replace(source, target)
    return text.rstrip() + "\nAnswer with No or Yes only."

_VCD_IMAGE_KEYS = (
    "pixel_values",
    "pixel_values_videos",
    "pixel_attention_mask",
    "pixel_mask",
    "input_image_embeds",
    "image_pixel_values",
    "image_attention_mask",
    "image_sizes",
    "image_grid_thw",
    "video_grid_thw",
    "input_features",
    "input_features_mask",
    "audio_input_features",
    "audio_embed_sizes",
    "audio_attention_mask",
)
_VCD_IMAGE_INPUT_CANDIDATES = ("input_image_embeds", "pixel_values", "image_pixel_values")

_PA2_PROMPT_HEADER = (
    "Detected text in the image (sorted by visual size/prominence; "
    "LARGE_TITLE is main text, SMALL_FINEPRINT is tiny credit/background text):"
)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _bbox_xyxy(bbox: Any) -> tuple[float, float, float, float]:
    """Convert pixel bbox (flat xyxy or 4 corner points) to axis-aligned xyxy."""
    if isinstance(bbox, (str, bytes)) or bbox is None:
        raise ValueError(f"Invalid OCR bbox: {bbox!r}")
    try:
        items = list(bbox)
    except TypeError as exc:
        raise ValueError(f"Invalid OCR bbox: {bbox!r}") from exc
    if len(items) == 4 and all(_is_number(value) for value in items):
        x1, y1, x2, y2 = (float(value) for value in items)
    else:
        xs: list[float] = []
        ys: list[float] = []
        for point in items:
            if not isinstance(point, (Sequence, tuple, list)) or isinstance(point, (str, bytes)):
                raise ValueError(f"Invalid OCR bbox point: {point!r}")
            coords = list(point)
            if len(coords) < 2 or not _is_number(coords[0]) or not _is_number(coords[1]):
                raise ValueError(f"Invalid OCR bbox point: {point!r}")
            xs.append(float(coords[0]))
            ys.append(float(coords[1]))
        if not xs:
            raise ValueError("Invalid OCR bbox: empty coordinate list")
        x1, x2 = min(xs), max(xs)
        y1, y2 = min(ys), max(ys)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def _line_fields(line: Any) -> tuple[str, float, Any]:
    if isinstance(line, Mapping):
        text = line.get("text")
        conf = line.get("conf", line.get("confidence"))
        bbox = line.get("bbox", line.get("box"))
        return str(text if text is not None else ""), conf, bbox  # type: ignore[return-value]
    text = getattr(line, "text", "")
    conf = getattr(line, "confidence", getattr(line, "conf", None))
    bbox = getattr(line, "bbox", getattr(line, "box", None))
    return str(text if text is not None else ""), conf, bbox  # type: ignore[return-value]


def build_pa2_ocr_grounded_prompt(
    question: str,
    ocr_lines: Sequence[Mapping[str, Any] | Any],
    image_size: tuple[int, int],
    *,
    max_lines: int = 20,
    min_confidence: float = 0.55,
) -> tuple[str, list[str], int]:
    """Build the PA-2 OCR-grounded Yes/No prompt from unscaled OCR pixel lines.

    Returns ``(prompt_text, ocr_tags, kept_lines_count)``. The prompt never reads
    ground truth; lines are ranked by relative area, relative height, confidence.
    """
    if isinstance(max_lines, bool) or not isinstance(max_lines, int) or max_lines < 1:
        raise ValueError("max_lines must be a positive integer")
    if len(image_size) != 2:
        raise ValueError("image_size must be a (width, height) pair")
    width, height = image_size
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not _is_number(width)
        or not _is_number(height)
        or float(width) <= 0.0
        or float(height) <= 0.0
    ):
        raise ValueError("image_size width and height must be positive numbers")
    width_f = float(width)
    height_f = float(height)
    threshold = float(min_confidence)
    if not math.isfinite(threshold):
        raise ValueError("min_confidence must be finite")

    ranked: list[tuple[float, float, float, str, list[float], str, float]] = []
    for raw_line in ocr_lines or ():
        text_raw, conf_raw, bbox_raw = _line_fields(raw_line)
        text = str(text_raw).strip()
        if not text:
            continue
        if conf_raw is None or not _is_number(conf_raw):
            try:
                conf = float(conf_raw)  # type: ignore[arg-type]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid OCR confidence: {conf_raw!r}") from exc
        else:
            conf = float(conf_raw)
        if not math.isfinite(conf):
            raise ValueError(f"Invalid OCR confidence: {conf_raw!r}")
        if conf < threshold:
            continue
        x1, y1, x2, y2 = _bbox_xyxy(bbox_raw)
        nx1 = x1 / width_f
        ny1 = y1 / height_f
        nx2 = x2 / width_f
        ny2 = y2 / height_f
        h_rel = ny2 - ny1
        area_rel = (nx2 - nx1) * h_rel
        if h_rel >= 0.08:
            tag = "LARGE_TITLE"
        elif h_rel >= 0.03:
            tag = "BODY"
        else:
            tag = "SMALL_FINEPRINT"
        ranked.append((area_rel, h_rel, conf, tag, [nx1, ny1, nx2, ny2], text, conf))

    ranked.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    selected = ranked[:max_lines]
    tags: list[str] = []
    bullets: list[str] = []
    for area_rel, h_rel, conf, tag, bbox_norm, text, _ in selected:
        rounded_bbox = [round(value, 3) for value in bbox_norm]
        bullets.append(
            f'- [{tag}] "{text}" (bbox={rounded_bbox}, conf={conf:.2f})'
        )
        tags.append(tag)
    block = "\n".join(bullets) if bullets else "- (no confident text detected)"
    prompt_text = (
        f"{_PA2_PROMPT_HEADER}\n"
        f"{block}\n\n"
        "Use BOTH the image visual layout and the detected text above to answer accurately.\n"
        f"Question: {str(question).strip()}\n"
        "Answer with Yes or No only."
    )
    return prompt_text, tags, len(selected)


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


def _prepare_vcd_inputs(
    model: Any,
    input_ids: Any,
    *,
    past_key_values: Any,
    attention_mask: Any,
    position_ids: Any,
    cache_position: Any,
    extra: dict[str, Any],
    first_step: bool,
    use_cache: bool,
    style: str,
    accepted: set[str] | None,
    has_var_kw: bool,
) -> dict[str, Any]:
    call_extra = dict(extra)
    if not first_step and use_cache:
        for key in _VCD_IMAGE_KEYS:
            call_extra.pop(key, None)
    for reserved in (
        "input_ids",
        "attention_mask",
        "past_key_values",
        "position_ids",
        "cache_position",
        "use_cache",
        "next_sequence_length",
        "is_first_iteration",
        "decoder_attention_mask",
        "decoder_position_ids",
        "num_logits_to_keep",
        "logits_to_keep",
    ):
        call_extra.pop(reserved, None)
    prepare = getattr(model, "prepare_inputs_for_generation", None)
    if not callable(prepare):
        prepared = dict(call_extra)
        prepared["input_ids"] = input_ids
        prepared["use_cache"] = use_cache
        if past_key_values is not None:
            prepared["past_key_values"] = past_key_values
        if attention_mask is not None:
            prepared["attention_mask"] = attention_mask
        if position_ids is not None:
            prepared["position_ids"] = position_ids
        if cache_position is not None:
            prepared["cache_position"] = cache_position
        if _accepts_forward_kwarg(model, "logits_to_keep"):
            prepared["logits_to_keep"] = 1
        elif _accepts_forward_kwarg(model, "num_logits_to_keep"):
            prepared["num_logits_to_keep"] = 1
        return prepared

    def allowed(name: str) -> bool:
        return has_var_kw or accepted is None or name in accepted

    call_kwargs: dict[str, Any] = {}
    if style == "v5":
        if allowed("next_sequence_length"):
            call_kwargs["next_sequence_length"] = 1 if (use_cache and not first_step) else None
        if allowed("past_key_values"):
            call_kwargs["past_key_values"] = None if first_step else past_key_values
        if allowed("attention_mask") and attention_mask is not None:
            call_kwargs["attention_mask"] = attention_mask
        if allowed("position_ids") and position_ids is not None:
            call_kwargs["position_ids"] = position_ids
        if allowed("is_first_iteration"):
            call_kwargs["is_first_iteration"] = first_step
        if allowed("use_cache"):
            call_kwargs["use_cache"] = use_cache
        for key, value in call_extra.items():
            if allowed(key):
                call_kwargs[key] = value
    else:
        if allowed("past_key_values"):
            call_kwargs["past_key_values"] = past_key_values
        if allowed("attention_mask") and attention_mask is not None:
            call_kwargs["attention_mask"] = attention_mask
        if allowed("position_ids") and position_ids is not None:
            call_kwargs["position_ids"] = position_ids
        if cache_position is not None and (
            accepted is None
            or "cache_position" in accepted
            or (has_var_kw and style == "legacy")
        ):
            call_kwargs["cache_position"] = cache_position
        if allowed("use_cache"):
            call_kwargs["use_cache"] = use_cache
        for key, value in call_extra.items():
            if allowed(key):
                call_kwargs[key] = value
    wants_num_logits = _accepts_forward_kwarg(model, "num_logits_to_keep")
    wants_logits = _accepts_forward_kwarg(model, "logits_to_keep")
    if accepted is not None:
        if wants_num_logits and "num_logits_to_keep" in accepted:
            call_kwargs["num_logits_to_keep"] = 1
        elif wants_logits and "logits_to_keep" in accepted:
            call_kwargs["logits_to_keep"] = 1
        elif has_var_kw:
            if wants_logits:
                call_kwargs["logits_to_keep"] = 1
            elif wants_num_logits:
                call_kwargs["num_logits_to_keep"] = 1
    prepared = prepare(input_ids, **call_kwargs)
    if not isinstance(prepared, dict):
        prepared = dict(prepared)
    if "num_logits_to_keep" in prepared and prepared["num_logits_to_keep"] is None:
        prepared["num_logits_to_keep"] = 1
    if "logits_to_keep" in prepared and prepared["logits_to_keep"] is None:
        prepared["logits_to_keep"] = 1
    if "logits_to_keep" not in prepared and "num_logits_to_keep" not in prepared:
        if wants_logits:
            prepared["logits_to_keep"] = 1
        elif wants_num_logits:
            prepared["num_logits_to_keep"] = 1
    return prepared


def _advance_vcd_kwargs(mapping: dict[str, Any], torch: Any) -> None:
    mask = mapping.get("attention_mask")
    if mask is not None and hasattr(mask, "shape"):
        ones = torch.ones((mask.shape[0], 1), dtype=mask.dtype, device=mask.device)
        mapping["attention_mask"] = torch.cat([mask, ones], dim=-1)
    token_types = mapping.get("token_type_ids")
    if token_types is not None and hasattr(token_types, "shape"):
        mapping["token_type_ids"] = torch.cat([token_types, token_types[:, -1:]], dim=-1)
    mm_types = mapping.get("mm_token_type_ids")
    if mm_types is not None and hasattr(mm_types, "shape"):
        mapping["mm_token_type_ids"] = torch.cat(
            [mm_types, mm_types.new_zeros((mm_types.shape[0], 1))], dim=-1
        )
    position_ids = mapping.get("position_ids")
    if position_ids is not None and hasattr(position_ids, "shape"):
        required_dim = [1] * (position_ids.dim() - 1) + [-1]
        next_pos = (
            torch.arange(1, 2, dtype=position_ids.dtype, device=position_ids.device).view(*required_dim)
            + position_ids[..., -1:]
        )
        mapping["position_ids"] = torch.cat([position_ids, next_pos], dim=-1)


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
        self._generation_config = None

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
                scores = getattr(outputs, "scores", None)
                if not scores:
                    raise ModelAdapterError(f"{self.spec['repo_id']} generate returned no scores")
                probs = extract_yes_no_probs(scores[0], self._tokenizer())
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
                portable=self.device == "cpu" or self.env == "kaggle" or self.dtype_name == "float16",
                model_id=self.spec["repo_id"],
            )
            return SmolVLM2Adapter(config)
        qwen_architecture = _qwen_architecture(kind, self.spec)
        if kind == "phi4" or qwen_architecture is not None:
            profile = MMHalModel(
                repo=self.spec["repo_id"],
                revision=self.spec["revision"],
                label=self.spec["label"],
                params=str(self.spec.get("params", "")),
                max_new_tokens=self.generation_defaults["max_new_tokens"],
                prompt_template_id="hallusionbench-shared-v1",
                python_env=self.spec.get("python_env"),
                architecture=qwen_architecture or "qwen3_vl",
            )
            return MMHalModelAdapter(
                profile,
                device=self.device,
                cache_dir=self.cache_dir,
                local_files_only=self.local_files_only,
                allow_float16_fallback=True,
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
        if image is not None:
            return image
        if image_path is None:
            return None
        target = Path(image_path)
        if not target.is_file():
            raise ModelInputError("Input image file does not exist")
        try:
            stat_result = target.stat()
            return _open_rgb_image_cached(
                str(target.resolve()),
                int(stat_result.st_mtime_ns),
                int(stat_result.st_size),
            )
        except OSError as exc:
            raise ModelInputError(f"Input image file could not be read: {exc}") from exc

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
        qwen_architecture = _qwen_architecture(kind, self.spec)
        if qwen_architecture is not None:
            content = []
            resized = None
            if pil is not None:
                resized = _resize_longest(pil, 1024)
                content.append({"type": "image", "image": resized})
            content.append({"type": "text", "text": prompt_text})
            messages = [{"role": "user", "content": content}]
            try:
                rendered = processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                raw = None
                if qwen_architecture == "qwen2_5_vl" and pil is not None:
                    # Qwen2.5-VL expands vision placeholders directly inside
                    # apply_chat_template when tokenize=True + return_dict=True.
                    try:
                        candidate = processor.apply_chat_template(
                            messages,
                            tokenize=True,
                            add_generation_prompt=True,
                            return_tensors="pt",
                            return_dict=True,
                        )
                        if isinstance(candidate, Mapping) and "input_ids" in candidate:
                            raw = candidate
                    except (AttributeError, TypeError, ValueError):
                        raw = None
                if raw is None:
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
            allow_text_only=True,
            output_scores=True,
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
        forward_kwargs = dict(inputs)
        forward_kwargs["use_cache"] = False
        if _accepts_forward_kwarg(model, "logits_to_keep"):
            forward_kwargs["logits_to_keep"] = 1
        elif _accepts_forward_kwarg(model, "num_logits_to_keep"):
            forward_kwargs["num_logits_to_keep"] = 1
        with torch.inference_mode():
            outputs = model(**forward_kwargs)
        logits = _last_token_logits(outputs.logits)
        return extract_yes_no_probs(logits[0], self._tokenizer())

    def sym_pilot_yesno(
        self,
        prompt_text: str,
        image_path: Any = None,
        *,
        image: Any = None,
    ) -> dict[str, Any]:
        """Pilot Symmetrization: average standard and label-order mirrored prompts."""
        started = perf_counter()
        first = self.score_yesno(prompt_text, image_path, image=image)
        mirrored_prompt = build_mirrored_prompt(prompt_text)
        second = self.score_yesno(mirrored_prompt, image_path, image=image)
        combined = average_yes_no_probs((first, second))
        return {
            "raw_response": "Yes" if combined["p_yes"] >= 0.5 else "No",
            "yes_no_probs": combined,
            "prompt": mirrored_prompt,
            "elapsed_ms": (perf_counter() - started) * 1000,
            "finish_reason": "stop",
            "generated_tokens": 1,
        }

    # Compatibility aliases for the Stage 3B pilot mode naming.
    sym_pilot_generate = sym_pilot_yesno
    sym_pilot_score = sym_pilot_yesno

    def _prepare_vcd_one_step_inputs(
        self,
        torch: Any,
        base: Mapping[str, Any],
        noisy_base: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        model = self._adapter._model
        prepare = getattr(model, "prepare_inputs_for_generation", None)
        if not callable(prepare):
            return dict(base), dict(noisy_base)
        try:
            signature = inspect.signature(prepare)
        except (TypeError, ValueError):
            signature = None
        accepted: set[str] | None = None
        has_var_kw = True
        style = "legacy"
        if signature is not None:
            params = signature.parameters
            accepted = set(params)
            has_var_kw = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())
            if "next_sequence_length" in accepted or "is_first_iteration" in accepted:
                style = "v5"

        def _prepare(mapping: Mapping[str, Any]) -> dict[str, Any]:
            input_ids = mapping["input_ids"]
            extra = {key: value for key, value in mapping.items() if key != "input_ids"}
            if "position_ids" not in extra:
                attention_mask = extra.get("attention_mask")
                if (
                    attention_mask is not None
                    and hasattr(attention_mask, "shape")
                    and getattr(attention_mask, "dim", lambda: 0)() == 2
                ):
                    inferred = attention_mask.long().cumsum(-1) - 1
                    inferred = inferred.masked_fill(attention_mask == 0, 1)
                    extra["position_ids"] = inferred
            prompt_len = int(input_ids.shape[-1])
            cache_position = torch.arange(prompt_len, dtype=torch.long, device=input_ids.device)
            return _prepare_vcd_inputs(
                model,
                input_ids,
                past_key_values=None,
                attention_mask=extra.get("attention_mask"),
                position_ids=extra.get("position_ids"),
                cache_position=cache_position,
                extra=extra,
                first_step=True,
                use_cache=False,
                style=style,
                accepted=accepted,
                has_var_kw=has_var_kw,
            )

        return _prepare(base), _prepare(noisy_base)

    def vcd_fast_generate(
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
        """One-step unclipped VCD fast path (Stage 3A Fast Engine).

        Prepares the prompt/image inputs once, runs one original forward and
        one diffusion-noised forward, then blends the first-token logits with
        :func:`vcd_one_step_shared`.  No autoregressive decoding loop is used,
        so runtime is two forwards total instead of up to ``2 * max_tokens``.
        """
        del max_new_tokens  # one-step path always scores a single position
        self.load()
        if image_path is None:
            raise ModelInputError("VCD requires an input image")
        started = perf_counter()
        torch = self._torch
        model = self._adapter._model
        tokenizer = self._tokenizer()
        base = self._prepare_inputs(prompt_text, image_path)
        image_key = None
        for candidate in _VCD_IMAGE_INPUT_CANDIDATES:
            if base.get(candidate) is not None:
                image_key = candidate
                break
        if image_key is None:
            raise ModelInputError("VCD model inputs contain no image tensor")
        noisy_base = dict(base)
        noisy_base[image_key] = add_diffusion_noise(
            base[image_key], noise_step, seed=seed, sample_id=sample_id
        )
        orig_inputs, noisy_inputs = self._prepare_vcd_one_step_inputs(torch, base, noisy_base)
        wants_logits = _accepts_forward_kwarg(model, "logits_to_keep")
        wants_num_logits = _accepts_forward_kwarg(model, "num_logits_to_keep")
        for mapping in (orig_inputs, noisy_inputs):
            for key in ("logits_to_keep", "num_logits_to_keep"):
                if key in mapping and mapping[key] is None:
                    mapping[key] = 1
            if "logits_to_keep" not in mapping and "num_logits_to_keep" not in mapping:
                if wants_logits:
                    mapping["logits_to_keep"] = 1
                elif wants_num_logits:
                    mapping["num_logits_to_keep"] = 1
        with torch.inference_mode():
            out_orig = model(**orig_inputs)
            out_noisy = model(**noisy_inputs)
        orig_logits = _last_token_logits(out_orig.logits)
        noisy_logits = _last_token_logits(out_noisy.logits)
        blended = vcd_one_step_shared(orig_logits, noisy_logits, alpha=alpha, beta=beta)
        probs = extract_yes_no_probs(
            blended[0] if getattr(blended, "ndim", 0) == 2 else blended,
            tokenizer,
        )
        raw_response = "Yes" if probs["p_yes"] >= probs["p_no"] else "No"
        return {
            "raw_response": raw_response,
            "yes_no_probs": probs,
            "prompt": prompt_text,
            "elapsed_ms": (perf_counter() - started) * 1000,
            "finish_reason": "stop",
            "generated_tokens": 1,
        }

    # Compatibility alias for callers using the alternative word order.
    vcd_generate_fast = vcd_fast_generate

    def _is_oom_error(self, exc: BaseException) -> bool:
        torch = self._torch
        if torch is not None:
            candidates = [
                getattr(torch, "OutOfMemoryError", None),
                getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
            ]
            for candidate in candidates:
                if isinstance(candidate, type) and isinstance(exc, candidate):
                    return True
        if type(exc).__name__ == "OutOfMemoryError":
            return True
        return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()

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
        except (TypeError, ValueError, RuntimeError) as exc:
            if isinstance(exc, ModelAdapterError) or self._is_oom_error(exc):
                raise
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
        image_key = None
        for candidate in _VCD_IMAGE_INPUT_CANDIDATES:
            if base.get(candidate) is not None:
                image_key = candidate
                break
        if image_key is None:
            raise ModelInputError("VCD model inputs contain no image tensor")
        noisy_base = dict(base)
        noisy_base[image_key] = add_diffusion_noise(
            base[image_key], noise_step, seed=seed, sample_id=sample_id
        )
        logits_processor = VCDLogitsProcessor(alpha=alpha, beta=beta)
        eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        eos_ids: set[int] = set()
        if isinstance(eos, (list, tuple)):
            eos_ids.update(int(value) for value in eos if isinstance(value, int) and not isinstance(value, bool))
        elif isinstance(eos, int) and not isinstance(eos, bool):
            eos_ids.add(eos)
        initial_ids = base["input_ids"]
        noisy_initial_ids = noisy_base["input_ids"]
        dtype = initial_ids.dtype
        device = initial_ids.device
        prompt_len = int(initial_ids.shape[-1])
        orig_kwargs = {key: value for key, value in base.items() if key != "input_ids"}
        noisy_kwargs = {key: value for key, value in noisy_base.items() if key != "input_ids"}
        prepare = getattr(model, "prepare_inputs_for_generation", None)
        accepted: set[str] | None = None
        has_var_kw = True
        style = "legacy"
        if callable(prepare):
            try:
                signature = inspect.signature(prepare)
            except (TypeError, ValueError):
                signature = None
            if signature is not None:
                params = signature.parameters
                accepted = set(params)
                has_var_kw = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())
                if "next_sequence_length" in accepted or "is_first_iteration" in accepted:
                    style = "v5"
        if (
            "position_ids" not in orig_kwargs
            and style == "v5"
            and hasattr(model, "_prepare_position_ids_for_generation")
        ):
            try:
                prepared_positions = model._prepare_position_ids_for_generation(initial_ids, orig_kwargs)
                if prepared_positions is not None:
                    orig_kwargs["position_ids"] = prepared_positions
                    noisy_kwargs["position_ids"] = (
                        prepared_positions.clone() if hasattr(prepared_positions, "clone") else prepared_positions
                    )
            except Exception:
                pass
        if "position_ids" not in orig_kwargs:
            attention_mask = orig_kwargs.get("attention_mask")
            if attention_mask is not None and hasattr(attention_mask, "shape") and attention_mask.dim() == 2:
                inferred = attention_mask.long().cumsum(-1) - 1
                inferred = inferred.masked_fill(attention_mask == 0, 1)
                orig_kwargs["position_ids"] = inferred
                noisy_kwargs["position_ids"] = inferred.clone() if hasattr(inferred, "clone") else inferred
        generated: list[int] = []
        past_orig = None
        past_noisy = None
        first_probs = None
        finish_reason = "length"
        with torch.inference_mode():
            for step in range(max_new_tokens):
                first_step = step == 0
                if generated:
                    gen_tensor = torch.tensor([generated], dtype=dtype, device=device)
                    full_ids = torch.cat([initial_ids, gen_tensor], dim=1)
                    full_noisy_ids = torch.cat([noisy_initial_ids, gen_tensor], dim=1)
                else:
                    full_ids = initial_ids
                    full_noisy_ids = noisy_initial_ids
                seq_before = prompt_len + len(generated)
                if use_cache:
                    if first_step:
                        cache_position = torch.arange(prompt_len, dtype=torch.long, device=device)
                    else:
                        cache_position = torch.tensor([seq_before - 1], dtype=torch.long, device=device)
                    if style == "v5":
                        ids_orig = full_ids
                        ids_noisy = full_noisy_ids
                    else:
                        ids_orig = full_ids if first_step else full_ids[:, -1:]
                        ids_noisy = full_noisy_ids if first_step else full_noisy_ids[:, -1:]
                else:
                    cache_position = torch.arange(seq_before, dtype=torch.long, device=device)
                    ids_orig = full_ids
                    ids_noisy = full_noisy_ids
                orig_inputs = _prepare_vcd_inputs(
                    model,
                    ids_orig,
                    past_key_values=past_orig if use_cache else None,
                    attention_mask=orig_kwargs.get("attention_mask"),
                    position_ids=orig_kwargs.get("position_ids"),
                    cache_position=cache_position,
                    extra=orig_kwargs,
                    first_step=first_step,
                    use_cache=use_cache,
                    style=style,
                    accepted=accepted,
                    has_var_kw=has_var_kw,
                )
                noisy_inputs = _prepare_vcd_inputs(
                    model,
                    ids_noisy,
                    past_key_values=past_noisy if use_cache else None,
                    attention_mask=noisy_kwargs.get("attention_mask"),
                    position_ids=noisy_kwargs.get("position_ids"),
                    cache_position=cache_position,
                    extra=noisy_kwargs,
                    first_step=first_step,
                    use_cache=use_cache,
                    style=style,
                    accepted=accepted,
                    has_var_kw=has_var_kw,
                )
                out_orig = model(**orig_inputs)
                out_noisy = model(**noisy_inputs)
                if use_cache:
                    past_orig = getattr(out_orig, "past_key_values", None)
                    past_noisy = getattr(out_noisy, "past_key_values", None)
                    if past_orig is None or past_noisy is None:
                        raise RuntimeError("VCD model returned no KV cache")
                if first_step and use_cache:
                    for key in _VCD_IMAGE_KEYS:
                        orig_kwargs.pop(key, None)
                        noisy_kwargs.pop(key, None)
                _advance_vcd_kwargs(orig_kwargs, torch)
                _advance_vcd_kwargs(noisy_kwargs, torch)
                vcd_logits = logits_processor(out_orig.logits[:, -1, :], out_noisy.logits[:, -1, :])
                if first_step:
                    first_probs = extract_yes_no_probs(vcd_logits[0], tokenizer)
                next_id = int(torch.argmax(vcd_logits, dim=-1)[0].item())
                generated.append(next_id)
                if next_id in eos_ids:
                    finish_reason = "stop"
                    break
        if first_probs is None:
            raise ModelAdapterError("VCD produced no first-step logits")
        return generated, first_probs, finish_reason
