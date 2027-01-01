"""Model allowlist and deterministic fake adapters for the B03 pilot."""

from __future__ import annotations

import os
from pathlib import Path
import time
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


class CloudRemoteModelAdapter:
    """Dispatches local preset B03 inference to Kaggle 1-Click REST API or Colab/Kaggle Live GPU Worker."""

    def __init__(self, model_id: str, repo: str, revision: str | None = None) -> None:
        platform = str(os.environ.get("VLM_CLOUD_PLATFORM") or "kaggle_api").strip().lower()
        gpu_type = str(os.environ.get("VLM_CLOUD_GPU_TYPE") or "NvidiaTeslaT4").strip()
        self._repo = repo
        self._revision = revision
        self._platform = platform
        self._gpu_type = gpu_type
        self._cloud_url = os.environ.get("VLM_CLOUD_GPU_URL", "").strip()
        self._identity = ModelIdentity(repo, revision or f"cloud-{platform}", f"cloud-{platform}", "remote-gpu")

    @property
    def identity(self) -> ModelIdentity:
        return self._identity

    def load(self) -> None:
        if self._platform == "kaggle_api":
            from d03 import kaggle_client

            try:
                kaggle_client.resolve_kaggle_credentials()
            except kaggle_client.KaggleApiError as exc:
                raise ModelAdapterError(str(exc)) from exc
            return
        from d03 import cloud_client

        try:
            cloud_client.ping_cloud_worker(self._cloud_url or None)
        except cloud_client.CloudWorkerError as exc:
            raise ModelAdapterError(str(exc)) from exc

    def generate(self, request: GenerationRequest) -> GenerationResult:
        from d03 import cloud_client, kaggle_client
        from worker.api_infer import load_pil_images_from_path

        t0 = time.perf_counter()
        imgs = load_pil_images_from_path(request.image_path)
        try:
            b64s = [cloud_client.encode_pil_image(im) for im in imgs]
            if self._platform == "kaggle_api":
                resp = kaggle_client.run_infer_batch_on_kaggle(
                    model_id=self._repo,
                    model_revision=self._revision,
                    max_new_tokens=request.max_new_tokens,
                    gpu_type=self._gpu_type,
                    items=[{"sample_id": request.sample_id, "question": request.question, "images_b64": b64s}],
                )
            else:
                resp = cloud_client.remote_infer_batch(
                    model_id=self._repo,
                    model_revision=self._revision,
                    max_new_tokens=request.max_new_tokens,
                    platform=self._platform,
                    base_url=self._cloud_url or None,
                    items=[{"sample_id": request.sample_id, "question": request.question, "images_b64": b64s}],
                )
            out_row = (resp.get("outputs") or [{}])[0]
            if out_row.get("status") != "completed" or not str(out_row.get("response") or "").strip():
                raise ModelInputError(str(out_row.get("error") or "Cloud GPU returned empty output"))
            return GenerationResult(
                sample_id=request.sample_id,
                raw_response=str(out_row["response"]),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                generated_tokens=None,
                finish_reason="stop",
                prompt=request.question,
            )
        except (cloud_client.CloudWorkerError, kaggle_client.KaggleApiError) as exc:
            raise ModelInputError(str(exc)) from exc
        finally:
            for im in imgs:
                im.close()

    def close(self) -> None:
        pass


class ApiVisionModelAdapter:
    """Runs local preset B03 inference via OpenAI-compatible Vision API (0% local GPU)."""

    def __init__(self) -> None:
        self._provider = str(os.environ.get("VLM_INFER_API_PROVIDER") or "gemini").strip().lower()
        self._base_url = str(os.environ.get("VLM_INFER_API_BASE_URL") or "").strip() or None
        self._model = str(os.environ.get("VLM_INFER_API_MODEL") or "gemini-flash-latest").strip()
        self._state = {"active_model": self._model}
        self._identity = ModelIdentity(f"{self._provider}:{self._model}", "api", "api", "remote")

    @property
    def identity(self) -> ModelIdentity:
        return self._identity

    def load(self) -> None:
        from worker.api_infer import resolve_infer_api_key

        try:
            resolve_infer_api_key()
        except ValueError as exc:
            raise ModelAdapterError(str(exc)) from exc

    def generate(self, request: GenerationRequest) -> GenerationResult:
        from worker.api_infer import infer_via_vision_api, load_pil_images_from_path

        t0 = time.perf_counter()
        imgs = load_pil_images_from_path(request.image_path)
        try:
            text, active = infer_via_vision_api(
                prompt=request.question,
                images=imgs,
                provider=self._provider,
                base_url=self._base_url,
                model=self._model,
                max_new_tokens=request.max_new_tokens,
                model_state=self._state,
            )
            if active and active != self._model:
                self._model = active
                self._identity = ModelIdentity(f"{self._provider}:{active}", "api", "api", "remote")
            return GenerationResult(
                sample_id=request.sample_id,
                raw_response=text,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                generated_tokens=None,
                finish_reason="stop",
                prompt=request.question,
            )
        except Exception as exc:
            raise ModelInputError(str(exc)) from exc
        finally:
            for im in imgs:
                im.close()

    def close(self) -> None:
        pass


class ModelRegistry:
    """Explicit model-ID allowlist. Checkpoint locations never come from job JSON."""

    def create(self, model_id: str) -> ModelAdapter:
        if model_id == "fake-ok":
            return FakeModelAdapter("fake-ok")
        if model_id == "fake-flaky":
            return FakeModelAdapter("fake-flaky", fail_every=2)
        if model_id == "fake-load-error":
            return FakeModelAdapter("fake-load-error", fail_load=True)
        infer_exec = str(os.environ.get("VLM_INFER_EXECUTION") or "local").strip().lower()
        if infer_exec == "api":
            return ApiVisionModelAdapter()
        if infer_exec == "cloud":
            if model_id in MMHAL_MODELS:
                prof = MMHAL_MODELS[model_id]
                return CloudRemoteModelAdapter(model_id, prof.repo, prof.revision)
            if model_id == "smolvlm2-2.2b-instruct":
                return CloudRemoteModelAdapter(model_id, "HuggingFaceTB/SmolVLM2-2.2B-Instruct")
            raise ModelAdapterError(f"Model {model_id!r} is not on the worker allowlist")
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
