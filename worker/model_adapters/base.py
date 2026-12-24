from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol


class ModelAdapterError(RuntimeError):
    pass


class ModelInputError(ModelAdapterError):
    pass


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

    def __post_init__(self) -> None:
        if not self.sample_id.strip() or not self.question.strip():
            raise ModelInputError("sample_id and question must be nonempty")
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ModelInputError("max_new_tokens must be a positive integer")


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
