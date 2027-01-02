"""HTTP client for dispatching GPU model execution to a Google Colab / Kaggle Live GPU Worker.

Pure Python standard library (`urllib.request`, zero third-party HTTP dependencies).
Security rules:
  - Auth token is read from explicit argument or `VLM_CLOUD_GPU_TOKEN` env var; NEVER logged or persisted.
  - Only `http://` and `https://` URLs are allowed.
  - Ground truth / references are NEVER sent to label-blind visual detection endpoints.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Callable
from urllib.parse import urlparse

from PIL import Image

DEFAULT_TIMEOUT_SEC = 900
PING_TIMEOUT_SEC = 20
ASYNC_POLL_SEC = 2.0
MAX_IMAGE_SIDE = 1280


class CloudWorkerError(RuntimeError):
    """Raised when the remote Colab/Kaggle GPU worker is unreachable, unauthorized, or fails."""

    def __init__(self, message: str, *, status: int | None = None):
        super().__init__(message)
        self.status = status


def normalize_cloud_url(url: str | None) -> str:
    raw = str(url or os.getenv("VLM_CLOUD_GPU_URL") or "").strip().rstrip("/")
    if not raw:
        raise CloudWorkerError(
            "Thiếu Cloud GPU Worker URL. Mở Notebook Colab/Kaggle, sao chép URL tunnel hoặc đặt VLM_CLOUD_GPU_URL trong .env."
        )
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise CloudWorkerError("Cloud GPU Worker URL phải bắt đầu bằng https:// hoặc http:// hợp lệ.")
    return raw


def resolve_cloud_token(token: str | None = None) -> str:
    return str(token if token is not None else os.getenv("VLM_CLOUD_GPU_TOKEN") or "").strip()


def encode_pil_image(image: Image.Image, *, max_side: int = MAX_IMAGE_SIDE) -> str:
    rgb = image.convert("RGB")
    if max(rgb.size) > max_side:
        rgb = rgb.copy()
        rgb.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    token: str = "",
    timeout: int = DEFAULT_TIMEOUT_SEC,
    http_post: Callable[[str, dict[str, str], bytes, int], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    headers: dict[str, str] = {
        "Accept": "application/json",
        "User-Agent": "vlm-evaluation-platform/cloud-gpu-client-v1",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = b""
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    last_error: Exception | None = None
    max_attempts = 2 if method == "POST" else 1
    for attempt in range(max_attempts):
        try:
            if http_post is not None:
                status, raw = http_post(url, headers, body, timeout)
            else:
                req = urllib.request.Request(
                    url,
                    data=body if method != "GET" else None,
                    headers=headers,
                    method=method,
                )
                try:
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        status = int(resp.status)
                        raw = resp.read().decode("utf-8", errors="replace")
                except urllib.error.HTTPError as err:
                    status = int(err.code)
                    raw = err.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            last_error = err
            if attempt + 1 < max_attempts:
                time.sleep(1.5)
                continue
            raise CloudWorkerError(
                f"Không kết nối được tới GPU Cloud Worker ({type(err).__name__}). "
                "Kiểm tra Notebook Colab/Kaggle còn đang chạy và URL tunnel còn hiệu lực."
            ) from None

        if status in (401, 403):
            raise CloudWorkerError(
                "Xác thực GPU Cloud Worker thất bại (HTTP 401/403). Kiểm tra lại Cloud Auth Token.",
                status=status,
            )
        if status in (502, 503, 504) and attempt + 1 < max_attempts:
            time.sleep(2.0)
            continue
        if status < 200 or status >= 300:
            detail = ""
            try:
                err_obj = json.loads(raw)
                detail = str(err_obj.get("error") or err_obj.get("detail") or "").strip()
            except ValueError:
                detail = raw.strip()[:220]
            raise CloudWorkerError(
                f"GPU Cloud Worker trả về lỗi HTTP {status}" + (f": {detail}" if detail else "."),
                status=status,
            )
        try:
            data = json.loads(raw)
        except ValueError as err:
            raise CloudWorkerError("GPU Cloud Worker trả về phản hồi không phải JSON hợp lệ.") from err
        if not isinstance(data, dict):
            raise CloudWorkerError("GPU Cloud Worker trả về cấu trúc JSON không hợp lệ.")
        return data
    raise CloudWorkerError(f"GPU Cloud Worker không phản hồi: {last_error}")


def ping_cloud_worker(
    base_url: str | None = None,
    *,
    token: str | None = None,
    timeout: int = PING_TIMEOUT_SEC,
    http_post: Callable[[str, dict[str, str], bytes, int], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    root = normalize_cloud_url(base_url)
    auth = resolve_cloud_token(token)
    return _http_json(f"{root}/health", method="GET", token=auth, timeout=timeout, http_post=http_post)


def _post_job_or_sync(
    root: str,
    endpoint: str,
    payload: dict[str, Any],
    *,
    token: str = "",
    timeout: int = DEFAULT_TIMEOUT_SEC,
    http_post: Callable[[str, dict[str, str], bytes, int], tuple[int, str]] | None = None,
    poll_sec: float = ASYNC_POLL_SEC,
) -> dict[str, Any]:
    """Use async /jobs/submit + short-poll to bypass Cloudflare 120s HTTP 524 proxy timeout."""
    if http_post is not None:
        return _http_json(
            f"{root}{endpoint}",
            method="POST",
            payload=payload,
            token=token,
            timeout=timeout,
            http_post=http_post,
        )
    try:
        submitted = _http_json(
            f"{root}/jobs/submit",
            method="POST",
            payload={"endpoint": endpoint, "payload": payload},
            token=token,
            timeout=min(45, timeout),
        )
    except CloudWorkerError as err:
        if err.status == 404:
            # Older Colab notebook without /jobs/submit: fall back to direct sync POST.
            return _http_json(
                f"{root}{endpoint}",
                method="POST",
                payload=payload,
                token=token,
                timeout=timeout,
            )
        raise

    job_id = str(submitted.get("job_id") or "").strip()
    if not job_id:
        raise CloudWorkerError("GPU Cloud Worker thiếu job_id khi nhận tác vụ bất đồng bộ.")

    deadline = time.monotonic() + max(30, int(timeout))
    transient_errors = 0
    while time.monotonic() < deadline:
        try:
            state = _http_json(
                f"{root}/jobs/{job_id}",
                method="GET",
                token=token,
                timeout=30,
            )
            transient_errors = 0
        except CloudWorkerError as err:
            if err.status in (401, 403, 404):
                raise
            transient_errors += 1
            if transient_errors >= 6:
                raise
            time.sleep(min(5.0, poll_sec * transient_errors))
            continue

        status = str(state.get("status") or "").lower()
        if status == "completed":
            result = state.get("result")
            if not isinstance(result, dict):
                raise CloudWorkerError("GPU Cloud Worker hoàn tất nhưng thiếu dữ liệu kết quả.")
            return result
        if status == "failed":
            raise CloudWorkerError(str(state.get("error") or "GPU Cloud Worker gặp lỗi khi xử lý lô."))
        time.sleep(poll_sec)

    raise CloudWorkerError(
        f"Hết thời gian chờ GPU Cloud Worker xử lý lô ({timeout}s). Kiểm tra log Cell 3 trên Colab/Kaggle."
    )


def remote_detect_slot(
    slot: str,
    items: list[tuple[str, str, str, Image.Image]],
    *,
    base_url: str | None = None,
    token: str | None = None,
    platform: str = "colab",
    tasks: dict[str, list[str]] | None = None,
    timeout: int = DEFAULT_TIMEOUT_SEC,
    http_post: Callable[[str, dict[str, str], bytes, int], tuple[int, str]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run one detector slot (`v10`, `internvl`, `gemma4`, or `tasks_visual`) on Colab/Kaggle GPU."""
    root = normalize_cloud_url(base_url)
    auth = resolve_cloud_token(token)
    encoded_items = []
    for iid, q, a, img in items:
        entry: dict[str, Any] = {
            "sample_id": str(iid),
            "question": str(q or ""),
            "answer": str(a or ""),
            "image_b64": encode_pil_image(img),
        }
        if tasks and str(iid) in tasks:
            entry["tasks"] = list(tasks[str(iid)])
        encoded_items.append(entry)
    resp = _post_job_or_sync(
        root,
        "/detect/slot",
        {"slot": slot, "platform": platform, "items": encoded_items},
        token=auth,
        timeout=timeout,
        http_post=http_post,
    )
    results = resp.get("results")
    if not isinstance(results, dict):
        raise CloudWorkerError("GPU Cloud Worker thiếu trường 'results' khi chạy Detect.")
    return results


def remote_judge_mmhal(
    samples: list[dict[str, Any]],
    *,
    local_model: str = "qwen3-4b",
    base_url: str | None = None,
    token: str | None = None,
    platform: str = "colab",
    timeout: int = DEFAULT_TIMEOUT_SEC,
    http_post: Callable[[str, dict[str, str], bytes, int], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Run B06 MMHal 0-6 rubric judging on Colab/Kaggle GPU."""
    root = normalize_cloud_url(base_url)
    auth = resolve_cloud_token(token)
    return _post_job_or_sync(
        root,
        "/judge/mmhal",
        {
            "local_model": local_model,
            "platform": platform,
            "samples": samples,
        },
        token=auth,
        timeout=timeout,
        http_post=http_post,
    )


def remote_infer_batch(
    *,
    model_id: str,
    model_revision: str | None = None,
    adapter: str | None = None,
    max_new_tokens: int = 256,
    items: list[dict[str, Any]],
    base_url: str | None = None,
    token: str | None = None,
    platform: str = "colab",
    timeout: int = DEFAULT_TIMEOUT_SEC,
    http_post: Callable[[str, dict[str, str], bytes, int], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Run VLM inference for a batch of samples on Colab/Kaggle GPU."""
    root = normalize_cloud_url(base_url)
    auth = resolve_cloud_token(token)
    return _post_job_or_sync(
        root,
        "/infer/batch",
        {
            "model_id": model_id,
            "model_revision": model_revision,
            "adapter": adapter,
            "max_new_tokens": int(max_new_tokens),
            "platform": platform,
            "items": items,
        },
        token=auth,
        timeout=timeout,
        http_post=http_post,
    )
