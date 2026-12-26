from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol


class ModelAdapterError(RuntimeError):
    pass


class ModelInputError(ModelAdapterError):
    pass


def move_inputs_to(inputs: Any, device: Any, dtype: Any = None) -> dict[str, Any]:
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


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    model_id: str
    model_revision: str | None
    processor_revision: str | None
    backend: str


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    sample_id: str
    question: str
    image_path: Path | None = None
    max_new_tokens: int = 256
    allow_text_only: bool = False
    output_scores: bool = False

    def __post_init__(self) -> None:
        if not self.sample_id.strip() or not self.question.strip():
            raise ModelInputError("sample_id and question must be nonempty")
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ModelInputError("max_new_tokens must be a positive integer")
        if not isinstance(self.allow_text_only, bool):
            raise ModelInputError("allow_text_only must be a boolean")
        if not isinstance(self.output_scores, bool):
            raise ModelInputError("output_scores must be a boolean")


@dataclass(frozen=True, slots=True)
class GenerationResult:
    sample_id: str
    raw_response: str
    elapsed_ms: float
    generated_tokens: int | None = None
    finish_reason: Literal["stop", "length", "unknown"] = "unknown"
    prompt: str | None = None
    yes_no_probs: dict[str, Any] | None = None


class ModelAdapter(Protocol):
    @property
    def identity(self) -> ModelIdentity: ...

    def generate(self, request: GenerationRequest) -> GenerationResult: ...

    def close(self) -> None: ...
