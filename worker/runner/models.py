"""Model allowlist and deterministic fake adapters for the B03 pilot."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

from worker.model_adapters import (
    GenerationRequest,
    GenerationResult,
    ModelAdapter,
    ModelAdapterError,
    ModelIdentity,
    ModelInputError,
)
from worker.model_adapters.mmhal_models import MMHAL_MODELS, MMHalModelAdapter


class FakeModelAdapter:
    """Small deterministic adapter; fake-flaky fails every second request."""

    def __init__(self, model_id: str, *, fail_every: int = 0, fail_load: bool = False) -> None:
        self._identity = ModelIdentity(model_id, None, None, "fake")
        self._fail_every = fail_every
        self._fail_load = fail_load
        self._calls = 0
        self.closed = False

    @property
    def identity(self) -> ModelIdentity:
        return self._identity

    def load(self) -> None:
        if self._fail_load:
            raise ModelAdapterError("Fake model load failed")

    def generate(self, request: GenerationRequest) -> GenerationResult:
        self._calls += 1
        if self._fail_every and self._calls % self._fail_every == 0:
            raise ModelInputError(f"Fake sample failure for {request.sample_id}")
        return GenerationResult(
            sample_id=request.sample_id,
            raw_response=f"[fake:{self._identity.model_id}] {request.question}",
            elapsed_ms=0.0,
            generated_tokens=None,
            finish_reason="unknown",
            prompt=None,
        )

    def close(self) -> None:
        self.closed = True


class ModelFactory(Protocol):
    def create(self, model_id: str) -> ModelAdapter: ...
    def label(self, model_id: str) -> str: ...


class ModelRegistry:
    """Explicit model-ID allowlist. Checkpoint locations never come from job JSON."""

    def create(self, model_id: str) -> ModelAdapter:
        if model_id == "fake-ok":
            return FakeModelAdapter("fake-ok")
        if model_id == "fake-flaky":
            return FakeModelAdapter("fake-flaky", fail_every=2)
        if model_id == "fake-load-error":
            return FakeModelAdapter("fake-load-error", fail_load=True)
        if model_id in MMHAL_MODELS:
            return MMHalModelAdapter(MMHAL_MODELS[model_id])
        if model_id == "smolvlm2-2.2b-instruct":
            # Keep torch/transformers out of fake runs and CLI startup.
            from worker.model_adapters.smolvlm2 import SmolVLM2Adapter, SmolVLM2Config

            cache_value = os.environ.get("VLM_HF_CACHE_DIR")
            device = os.environ.get("VLM_DEVICE", "cuda:0")
            allow_download = os.environ.get("VLM_ALLOW_DOWNLOAD", "").lower() in {"1", "true", "yes"}
            return SmolVLM2Adapter(
                SmolVLM2Config(
                    cache_dir=Path(cache_value).expanduser() if cache_value else None,
                    device=device,
                    local_files_only=not allow_download,
                )
            )
        raise ModelAdapterError(f"Model {model_id!r} is not on the worker allowlist")

    def label(self, model_id: str) -> str:
        return display_model_label(model_id)


def display_model_label(model_id: str) -> str:
    if model_id in MMHAL_MODELS:
        return MMHAL_MODELS[model_id].label
    labels = {
        "fake-ok": "Model giả (luôn thành công)",
        "fake-flaky": "Model giả (lỗi một số mẫu)",
        "fake-load-error": "Model giả (lỗi khi nạp model)",
        "smolvlm2-2.2b-instruct": "SmolVLM2 2.2B Instruct",
    }
    try:
        return labels[model_id]
    except KeyError as exc:
        raise ModelAdapterError(f"Model {model_id!r} is not on the worker allowlist") from exc
