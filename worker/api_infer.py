"""Shared Vision API and Cloud GPU inference helpers for B03 local presets and Hub benchmarks.

Supports:
  - OpenAI-compatible Vision API (Google Gemini with automatic 404/503 Flash fallback, Beeknoee, OpenAI, OpenRouter)
  - Remote Google Colab / Kaggle Live GPU Worker (`/infer/batch`)

Credentials are strictly read from environment variables (`MMHAL_API_KEY` / `GEMINI_API_KEY` / `VLM_CLOUD_GPU_TOKEN`)
and are NEVER logged or persisted.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

from d03 import cloud_client
from d03 import mmhal_api as api_det


def resolve_infer_api_key(explicit: str | None = None) -> str:
    for candidate in (
        explicit,
        os.getenv("VLM_INFER_API_KEY"),
        os.getenv("MMHAL_API_KEY"),
        os.getenv("GEMINI_API_KEY"),
        os.getenv("BEEKNOEE_API_KEY"),
        os.getenv("OPENAI_API_KEY"),
    ):
        val = str(candidate or "").strip()
        if val:
            return val
    raise ValueError(
        "Thiếu API key để chạy suy luận bằng Mô hình API. Nhập API key trên web hoặc đặt GEMINI_API_KEY / MMHAL_API_KEY trong .env."
    )


def infer_via_vision_api(
    *,
    prompt: str,
    images: list[Image.Image],
    provider: str = api_det.DEFAULT_PROVIDER,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    max_new_tokens: int = 256,
    model_state: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Send 1 image+question inference request to an OpenAI-compatible Vision API. Returns (text, active_model)."""
    prov = (provider or api_det.DEFAULT_PROVIDER).strip().lower()
    defaults = api_det.PROVIDER_DEFAULTS.get(prov, api_det.PROVIDER_DEFAULTS[api_det.DEFAULT_PROVIDER])
    url_root = (base_url or defaults["base_url"]).strip().rstrip("/")
    active_model = str((model_state or {}).get("active_model") or model or defaults["model"]).strip()
    key = resolve_infer_api_key(api_key)
    endpoint = url_root if url_root.endswith("/chat/completions") else f"{url_root}/chat/completions"

    content: list[dict[str, Any]] = []
    for img in images:
        b64 = cloud_client.encode_pil_image(img, max_side=1120)
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    content.append({"type": "text", "text": prompt})

    def _call(target_model: str) -> tuple[int, str]:
        payload = {
            "model": target_model,
            "temperature": 0,
            "max_tokens": max(64, int(max_new_tokens)),
            "messages": [{"role": "user", "content": content}],
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
                "User-Agent": "vlm-evaluation-platform/api-infer-v1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return int(resp.status), resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as err:
            return int(err.code), err.read().decode("utf-8", errors="replace")

    status, raw = _call(active_model)
    if api_det.is_gemini_endpoint(prov, url_root) and api_det.should_fallback_gemini_model(status, raw):
        if api_det.is_model_overloaded(status, raw):
            time.sleep(2.0)
            status, raw = _call(active_model)
        if api_det.should_fallback_gemini_model(status, raw):
            tried = {active_model.lower()}
            discovered = api_det.rank_same_cost_gemini_models(
                api_det.discover_gemini_models(url_root, key),
                failed_models=tried,
            )
            candidates = list(discovered) + [
                m for m in api_det.GEMINI_EQUIVALENT_FLASH_FALLBACKS
                if m.lower() not in tried and m not in discovered
            ]
            for cand in candidates[:6]:
                c_status, c_raw = _call(cand)
                if 200 <= c_status < 300:
                    active_model = cand
                    if model_state is not None:
                        model_state["active_model"] = cand
                    status, raw = c_status, c_raw
                    break

    if status < 200 or status >= 300:
        raise RuntimeError(f"Vision API trả về lỗi HTTP {status} ({active_model}): {raw[:240]}")
    parsed = json.loads(raw)
    choices = parsed.get("choices") or []
    msg = (choices[0].get("message") or {}) if choices else {}
    text = msg.get("content") or ""
    if isinstance(text, list):
        text = "\n".join(str(p.get("text") or "") for p in text if isinstance(p, dict))
    text = str(text).strip()
    if not text:
        raise RuntimeError(f"Vision API ({active_model}) trả về câu trả lời rỗng.")
    return text, active_model


def load_pil_images_from_path(image_path: Path | None) -> list[Image.Image]:
    if image_path is None or not Path(image_path).is_file():
        return []
    with Image.open(image_path) as img:
        return [img.convert("RGB")]
