"""Public model adapter interface for the benchmark runner."""

from .base import (
    GenerationRequest,
    GenerationResult,
    ModelAdapter,
    ModelAdapterError,
    ModelIdentity,
    ModelInputError,
)

__all__ = [
    "GenerationRequest",
    "GenerationResult",
    "ModelAdapter",
    "ModelAdapterError",
    "ModelIdentity",
    "ModelInputError",
]
