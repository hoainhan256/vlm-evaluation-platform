"""Direct Kaggle API 1-Click GPU runner for Detector, B06 Judge, and Benchmark Inference.

Pure Python standard library (`urllib.request`, `gzip`, `base64`, `tarfile`) — uses Kaggle's
official production RPC API (`https://api.kaggle.com/v1/kernels.KernelsApiService/*`) with
zero extra HTTP dependencies.

Supported credential sources (checked automatically in order):
  1. Explicit args -> env (`VLM_KAGGLE_USERNAME`/`KAGGLE_USERNAME` + `VLM_KAGGLE_KEY`/`KAGGLE_KEY`/`KAGGLE_API_TOKEN`)
  2. `~/.kaggle/credentials.json` (OAuth login from `kaggle auth login` — Bearer `access_token`)
  3. `~/.kaggle/kaggle.json` (classic API key Basic Auth or `KGAT_...` Bearer token)

Security:
  - Kaggle API keys / OAuth tokens are NEVER logged, written into notebooks, or saved to sidecars/DB/Git.
  - Ground truth / references are NEVER embedded into label-blind visual detection payloads.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import os
import re
import subprocess
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from d03 import cloud_client

KAGGLE_RPC_BASE = "https://api.kaggle.com/v1/kernels.KernelsApiService"
VALID_GPU_SHAPES = ("NvidiaTeslaT4", "NvidiaTeslaP100", "None")
DEFAULT_GPU_SHAPE = "NvidiaTeslaT4"
DEFAULT_POLL_SEC = 15.0
DEFAULT_TIMEOUT_SEC = 55 * 60
REPO_ROOT = Path(__file__).resolve().parents[1]
KAGGLE_PACKAGES = [
    "transformers>=5.20.0,<5.30",
    "accelerate>=1.10",
    "bitsandbytes>=0.49",
    "huggingface_hub>=0.30",
    "einops",
    "sentencepiece",
    "pillow",
]
_LEGACY_HEX_RE = re.compile(r"^[0-9a-fA-F]{32}$")


class KaggleApiError(RuntimeError):
    """Raised when Kaggle API authentication, push, execution, or output retrieval fails."""

    def __init__(self, message: str, *, status: int | None = None):
        super().__init__(message)
        self.status = status


def normalize_gpu_shape(gpu: str | None) -> str:
    val = str(gpu or DEFAULT_GPU_SHAPE).strip()
    return val if val in VALID_GPU_SHAPES else DEFAULT_GPU_SHAPE


def _is_iso_expired(exp_str: str | None) -> bool:
    if not exp_str:
        return False
    try:
        dt = datetime.fromisoformat(str(exp_str).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp() <= time.time() + 60
    except ValueError:
        return False


def _read_oauth_credentials_file(refresh_if_expired: bool = True) -> tuple[str, str]:
    cred_path = Path.home() / ".kaggle" / "credentials.json"
    if not cred_path.is_file():
        return "", ""
    try:
        parsed = json.loads(cred_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "", ""
    user = str(parsed.get("username") or "").strip()
    token = str(parsed.get("access_token") or "").strip()
    exp = parsed.get("access_token_expiration")
    if refresh_if_expired and token and _is_iso_expired(exp):
        cli = str(os.getenv("VLM_KAGGLE_CLI") or "").strip()
        if cli and Path(cli).is_file():
            try:
                subprocess.run(
                    [cli, "kernels", "list", "--mine", "--page-size", "1"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=20,
                    check=False,
                )
                return _read_oauth_credentials_file(refresh_if_expired=False)
            except Exception:
                pass
    return user, token


def resolve_kaggle_credentials(
    username: str | None = None,
    key: str | None = None,
) -> tuple[str, str]:
    user = str(
        username
        or os.getenv("VLM_KAGGLE_USERNAME")
        or os.getenv("KAGGLE_USERNAME")
        or ""
    ).strip()
    secret = str(
        key
        or os.getenv("VLM_KAGGLE_KEY")
        or os.getenv("KAGGLE_KEY")
        or os.getenv("KAGGLE_API_TOKEN")
        or ""
    ).strip()
    if not (user and secret):
        # Prefer ~/.kaggle/credentials.json (official OAuth login) if present
        oauth_user, oauth_token = _read_oauth_credentials_file()
        if oauth_token:
            user = user or oauth_user
            secret = secret or oauth_token
    if not (user and secret):
        kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
        if kaggle_json.is_file():
            try:
                parsed = json.loads(kaggle_json.read_text(encoding="utf-8"))
                user = user or str(parsed.get("username") or "").strip()
                secret = secret or str(parsed.get("key") or "").strip()
            except (OSError, ValueError):
                pass
    if not user or not secret:
        raise KaggleApiError(
            "Thiếu thông tin Kaggle (Username & API Key / OAuth). Hãy đăng nhập Kaggle hoặc chọn file kaggle.json trên web.",
            status=400,
        )
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", user):
        raise KaggleApiError("Kaggle Username không hợp lệ.", status=400)
    return user, secret


def _auth_header(username: str, key: str) -> str:
    if key.startswith(("KGAT_", "CfDJ")) or (len(key) > 48 and not _LEGACY_HEX_RE.fullmatch(key)):
        return f"Bearer {key}"
    raw = f"{username}:{key}".encode("utf-8")
    return "Basic " + base64.b64encode(raw).decode("ascii")


def _kaggle_request(
    url: str,
    *,
    username: str,
    key: str,
    method: str = "POST",
    payload: dict[str, Any] | None = None,
    timeout: int = 60,
    http_call: Callable[[str, str, dict[str, str], bytes | None, int], tuple[int, bytes]] | None = None,
) -> tuple[int, bytes]:
    headers: dict[str, str] = {
        "Authorization": _auth_header(username, key),
        "Accept": "application/json",
        "User-Agent": "vlm-evaluation-platform/kaggle-rpc-v1",
    }
    body: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    if http_call is not None:
        return http_call(method, url, headers, body, timeout)

    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as err:
        return int(err.code), err.read()
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        raise KaggleApiError(
            f"Không kết nối được tới Kaggle API ({type(err).__name__}). Kiểm tra kết nối Internet."
        ) from None


def verify_kaggle_credentials(
    username: str | None = None,
    key: str | None = None,
    *,
    http_call: Callable[[str, str, dict[str, str], bytes | None, int], tuple[int, bytes]] | None = None,
) -> dict[str, Any]:
    user, secret = resolve_kaggle_credentials(username, key)
    status, raw = _kaggle_request(
        f"{KAGGLE_RPC_BASE}/ListKernels",
        username=user,
        key=secret,
        method="POST",
        payload={"group": "PROFILE", "pageSize": 1},
        http_call=http_call,
    )
    if status in (401, 403):
        raise KaggleApiError(
            "Kaggle Username hoặc API Key/Token không đúng hoặc đã hết hạn (HTTP 401/403).",
            status=status,
        )
    if status < 200 or status >= 300:
        raise KaggleApiError(
            f"Kaggle API trả về lỗi HTTP {status}: {raw.decode('utf-8', errors='replace')[:200]}",
            status=status,
        )
    return {"ok": True, "username": user}


def _pack_repo_files(rel_paths: list[str]) -> str:
    """Create a compact gzipped tar archive of selected local Python files, returned as base64."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        seen: set[str] = set()
        for rel in rel_paths:
            norm = rel.replace("\\", "/")
            if norm in seen:
                continue
            full = REPO_ROOT / norm
            if full.is_file():
                tf.add(full, arcname=norm)
                seen.add(norm)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _all_d03_and_worker_files() -> list[str]:
    files: list[str] = []
    for folder in ("d03", "worker/model_adapters", "worker/evaluators"):
        root_dir = REPO_ROOT / folder
        if root_dir.is_dir():
            for path in sorted(root_dir.glob("*.py")):
                if path.name.startswith("test_"):
                    continue
                files.append(str(path.relative_to(REPO_ROOT)).replace("\\", "/"))
    for extra in ("worker/__init__.py", "worker/cloud_gpu_worker.py"):
        if (REPO_ROOT / extra).is_file():
            files.append(extra)
    return files


def _pack_json_gzip_b64(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    return base64.b64encode(gzip.compress(raw, compresslevel=6)).decode("ascii")


def _build_kaggle_task_notebook(
    *,
    task_kind: str,
    code_bundle_b64: str,
    payload_gz_b64: str,
    packages: list[str],
    runner_code: str,
) -> dict[str, Any]:
    bootstrap = "\n".join([
        "import base64, gzip, io, json, os, subprocess, sys, tarfile, traceback",
        "from pathlib import Path",
        "subprocess.run(['nvidia-smi'], check=False)",
        f"PKGS = {packages!r}",
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade', *PKGS], check=True)",
        "work = Path('/kaggle/working/vlm_job')",
        "work.mkdir(parents=True, exist_ok=True)",
        f"code_tar = base64.b64decode({code_bundle_b64!r})",
        "with tarfile.open(fileobj=io.BytesIO(code_tar), mode='r:gz') as tf:",
        "    tf.extractall(work)",
        f"payload_bytes = gzip.decompress(base64.b64decode({payload_gz_b64!r}))",
        "(work / 'payload.json').write_bytes(payload_bytes)",
        "os.chdir(work)",
        "sys.path.insert(0, str(work))",
        "os.environ['HF_HUB_OFFLINE'] = '0'",
        "os.environ['TOKENIZERS_PARALLELISM'] = 'false'",
        runner_code,
    ])
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": [
            {
                "cell_type": "code",
                "id": f"vlm-{task_kind}",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": bootstrap,
            }
        ],
    }


def _fetch_output_log_tail(
    *,
    user: str,
    slug_short: str,
    secret: str,
    http_call: Callable[[str, str, dict[str, str], bytes | None, int], tuple[int, bytes]] | None,
) -> str:
    try:
        o_code, o_raw = _kaggle_request(
            f"{KAGGLE_RPC_BASE}/ListKernelSessionOutput",
            username=user,
            key=secret,
            method="POST",
            payload={"userName": user, "kernelSlug": slug_short, "pageSize": 20},
            timeout=30,
            http_call=http_call,
        )
        if 200 <= o_code < 300:
            o_json = json.loads(o_raw.decode("utf-8"))
            log_text = str(o_json.get("log") or "").strip()
            if log_text:
                return log_text[-450:]
    except Exception:
        pass
    return ""


def push_and_collect_kaggle_job(
    *,
    task_kind: str,
    notebook: dict[str, Any],
    gpu_type: str = DEFAULT_GPU_SHAPE,
    username: str | None = None,
    key: str | None = None,
    output_filename: str = "vlm-result.json",
    poll_sec: float = DEFAULT_POLL_SEC,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    on_status: Callable[[str], None] | None = None,
    http_call: Callable[[str, str, dict[str, str], bytes | None, int], tuple[int, bytes]] | None = None,
) -> dict[str, Any]:
    """Push a private GPU notebook via Kaggle RPC API, poll until finished, and return parsed JSON output."""
    user, secret = resolve_kaggle_credentials(username, key)
    shape = normalize_gpu_shape(gpu_type)
    enable_gpu = shape != "None"
    slug_short = f"vlm-{task_kind}-{uuid.uuid4().hex[:10]}"
    full_slug = f"{user}/{slug_short}"

    push_body: dict[str, Any] = {
        "slug": full_slug,
        "newTitle": slug_short,
        "text": json.dumps(notebook, ensure_ascii=False),
        "language": "python",
        "kernelType": "notebook",
        "isPrivate": True,
        "enableGpu": enable_gpu,
        "enableInternet": True,
        "datasetDataSources": [],
        "competitionDataSources": [],
        "kernelDataSources": [],
        "modelDataSources": [],
        "categoryIds": [],
    }
    if enable_gpu:
        push_body["machineShape"] = shape

    if on_status:
        on_status("kaggle_submitting")
    p_status, p_raw = _kaggle_request(
        f"{KAGGLE_RPC_BASE}/SaveKernel",
        username=user,
        key=secret,
        method="POST",
        payload=push_body,
        timeout=120,
        http_call=http_call,
    )
    if p_status in (401, 403):
        raise KaggleApiError(
            "Kaggle từ chối đẩy notebook (HTTP 401/403). Kiểm tra lại tài khoản/token và xác minh số điện thoại trên Kaggle.",
            status=p_status,
        )
    if p_status < 200 or p_status >= 300:
        detail = p_raw.decode("utf-8", errors="replace")[:300]
        raise KaggleApiError(f"Không đẩy được notebook lên Kaggle (HTTP {p_status}): {detail}", status=p_status)

    try:
        push_resp = json.loads(p_raw.decode("utf-8"))
    except ValueError:
        push_resp = {}
    if isinstance(push_resp, dict) and push_resp.get("error"):
        raise KaggleApiError(f"Kaggle báo lỗi khi tạo kernel: {push_resp['error']}")

    status_url = f"{KAGGLE_RPC_BASE}/GetKernelSessionStatus"
    output_url = f"{KAGGLE_RPC_BASE}/ListKernelSessionOutput"
    status_payload = {"userName": user, "kernelSlug": slug_short}

    deadline = time.monotonic() + float(timeout_sec)
    consecutive_errors = 0
    while time.monotonic() < deadline:
        s_code, s_raw = _kaggle_request(
            status_url,
            username=user,
            key=secret,
            method="POST",
            payload=status_payload,
            http_call=http_call,
        )
        if s_code < 200 or s_code >= 300:
            consecutive_errors += 1
            if consecutive_errors >= 5:
                raise KaggleApiError(
                    f"Không đọc được trạng thái kernel Kaggle sau 5 lần thử (HTTP {s_code}).",
                    status=s_code,
                )
            time.sleep(min(poll_sec, 5.0))
            continue
        consecutive_errors = 0
        try:
            st = json.loads(s_raw.decode("utf-8"))
        except ValueError:
            st = {}
        state = str(st.get("status") or "").strip().lower().split(".")[-1]
        if state in ("queued", "pending"):
            if on_status:
                on_status("kaggle_queued")
        elif state in ("running", "in_progress"):
            if on_status:
                on_status("kaggle_running")
        elif state in ("error", "failed", "cancelled", "canceled", "cancelacknowledged", "cancel_acknowledged"):
            fail_msg = str(st.get("failureMessage") or "").strip()
            log_tail = _fetch_output_log_tail(user=user, slug_short=slug_short, secret=secret, http_call=http_call)
            extra = f": {fail_msg}" if fail_msg else ""
            if log_tail:
                extra += f" | Log: {log_tail}"
            raise KaggleApiError(f"Notebook Kaggle ({full_slug}) thất bại ({state}){extra}")
        elif state in ("complete", "completed", "succeeded"):
            if on_status:
                on_status("kaggle_downloading")
            o_code, o_raw = _kaggle_request(
                output_url,
                username=user,
                key=secret,
                method="POST",
                payload={"userName": user, "kernelSlug": slug_short, "pageSize": 100},
                timeout=90,
                http_call=http_call,
            )
            if o_code < 200 or o_code >= 300:
                raise KaggleApiError(
                    f"Kaggle đã chạy xong nhưng không lấy được danh sách tệp kết quả (HTTP {o_code}).",
                    status=o_code,
                )
            o_json = json.loads(o_raw.decode("utf-8"))
            files = o_json.get("files") or []
            target = next(
                (f for f in files if str(f.get("fileName") or "").endswith(output_filename)),
                None,
            )
            if not target or not target.get("url"):
                log_tail = str(o_json.get("log") or "").strip()[-450:]
                raise KaggleApiError(
                    f"Notebook Kaggle ({full_slug}) hoàn tất nhưng không tạo tệp {output_filename}."
                    + (f" Log: {log_tail}" if log_tail else "")
                )
            dl_url = str(target["url"])
            parsed_dl = urllib.parse.urlparse(dl_url)
            dl_host = (parsed_dl.hostname or "").lower()
            is_kaggle_host = dl_host == "kaggle.com" or dl_host.endswith(".kaggle.com")
            if is_kaggle_host:
                d_code, d_raw = _kaggle_request(
                    dl_url, username=user, key=secret, method="GET", timeout=120, http_call=http_call
                )
            elif http_call is not None:
                d_code, d_raw = http_call("GET", dl_url, {"Accept": "application/json"}, None, 120)
            else:
                req = urllib.request.Request(
                    dl_url,
                    headers={"Accept": "application/json", "User-Agent": "vlm-evaluation-platform/kaggle-rpc-v1"},
                )
                try:
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        d_code, d_raw = int(resp.status), resp.read()
                except urllib.error.HTTPError as err:
                    d_code, d_raw = int(err.code), err.read()
                except (urllib.error.URLError, TimeoutError, OSError) as err:
                    raise KaggleApiError(
                        f"Không tải được tệp kết quả từ Kaggle storage ({type(err).__name__})."
                    ) from None
            if d_code < 200 or d_code >= 300:
                raise KaggleApiError(
                    f"Không tải được tệp kết quả {output_filename} từ Kaggle (HTTP {d_code}).",
                    status=d_code,
                )
            try:
                parsed = json.loads(d_raw.decode("utf-8"))
            except ValueError as err:
                raise KaggleApiError(f"Tệp kết quả {output_filename} từ Kaggle không phải JSON hợp lệ.") from err
            if not isinstance(parsed, dict):
                raise KaggleApiError(f"Tệp kết quả {output_filename} từ Kaggle sai cấu trúc.")
            return parsed
        time.sleep(poll_sec)

    raise KaggleApiError(f"Hết thời gian chờ notebook Kaggle ({full_slug}).")


def run_detect_slot_on_kaggle(
    slot: str,
    items: list[tuple[str, str, str, Image.Image]],
    *,
    gpu_type: str = DEFAULT_GPU_SHAPE,
    username: str | None = None,
    key: str | None = None,
    tasks: dict[str, list[str]] | None = None,
    poll_sec: float = DEFAULT_POLL_SEC,
    http_call: Callable[[str, str, dict[str, str], bytes | None, int], tuple[int, bytes]] | None = None,
) -> dict[str, dict[str, Any]]:
    encoded_items = []
    for iid, q, a, img in items:
        entry: dict[str, Any] = {
            "sample_id": str(iid),
            "question": str(q or ""),
            "answer": str(a or ""),
            "image_b64": cloud_client.encode_pil_image(img),
        }
        if tasks and str(iid) in tasks:
            entry["tasks"] = list(tasks[str(iid)])
        encoded_items.append(entry)

    runner_code = "\n".join([
        "from worker.cloud_gpu_worker import CloudGpuRuntime",
        "payload = json.loads((work / 'payload.json').read_text(encoding='utf-8'))",
        "rt = CloudGpuRuntime()",
        "out = rt.run_detect_slot(payload['slot'], payload['items'])",
        "Path('/kaggle/working/vlm-result.json').write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')",
    ])
    nb = _build_kaggle_task_notebook(
        task_kind=f"det-{slot}",
        code_bundle_b64=_pack_repo_files(_all_d03_and_worker_files()),
        payload_gz_b64=_pack_json_gzip_b64({"slot": slot, "items": encoded_items}),
        packages=KAGGLE_PACKAGES,
        runner_code=runner_code,
    )
    resp = push_and_collect_kaggle_job(
        task_kind=f"det-{slot}",
        notebook=nb,
        gpu_type=gpu_type,
        username=username,
        key=key,
        poll_sec=poll_sec,
        http_call=http_call,
    )
    results = resp.get("results")
    if not isinstance(results, dict):
        raise KaggleApiError("Kaggle Detect trả về thiếu trường 'results'.")
    return results


def run_tri_jury_on_kaggle(
    items: list[tuple[str, str, str, Image.Image]],
    *,
    gpu_type: str = DEFAULT_GPU_SHAPE,
    username: str | None = None,
    key: str | None = None,
    poll_sec: float = DEFAULT_POLL_SEC,
    http_call: Callable[[str, str, dict[str, str], bytes | None, int], tuple[int, bytes]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run all 3 Tri-Jury v1 voters (v10 + internvl + short-circuit gemma4) inside ONE Kaggle GPU kernel."""
    encoded_items = [
        {
            "sample_id": str(iid),
            "question": str(q or ""),
            "answer": str(a or ""),
            "image_b64": cloud_client.encode_pil_image(img),
        }
        for iid, q, a, img in items
    ]
    runner_code = "\n".join([
        "from PIL import Image",
        "from d03 import mmhal_jury as jury",
        "from worker.cloud_gpu_worker import gpu_hardware_info",
        "payload = json.loads((work / 'payload.json').read_text(encoding='utf-8'))",
        "batch_items = []",
        "for it in payload['items']:",
        "    with Image.open(io.BytesIO(base64.b64decode(it['image_b64']))) as im:",
        "        rgb = im.convert('RGB')",
        "    batch_items.append((it['sample_id'], it.get('question') or '', it.get('answer') or '', rgb))",
        "mgr = jury.Models()",
        "try:",
        "    out_map = jury.verify_batch(batch_items, mgr)",
        "finally:",
        "    mgr.close()",
        "serialized = {iid: {'audit': aud, 'findings': fnd} for iid, (aud, fnd) in out_map.items()}",
        "Path('/kaggle/working/vlm-result.json').write_text(json.dumps({'results': serialized, 'hardware': gpu_hardware_info()}, ensure_ascii=False), encoding='utf-8')",
    ])
    nb = _build_kaggle_task_notebook(
        task_kind="trijury",
        code_bundle_b64=_pack_repo_files(_all_d03_and_worker_files()),
        payload_gz_b64=_pack_json_gzip_b64({"items": encoded_items}),
        packages=KAGGLE_PACKAGES,
        runner_code=runner_code,
    )
    resp = push_and_collect_kaggle_job(
        task_kind="trijury",
        notebook=nb,
        gpu_type=gpu_type,
        username=username,
        key=key,
        poll_sec=poll_sec,
        http_call=http_call,
    )
    results = resp.get("results")
    if not isinstance(results, dict):
        raise KaggleApiError("Kaggle Tri-Jury trả về thiếu trường 'results'.")
    return results


def run_judge_mmhal_on_kaggle(
    samples: list[dict[str, Any]],
    *,
    local_model: str = "qwen3-4b",
    gpu_type: str = DEFAULT_GPU_SHAPE,
    username: str | None = None,
    key: str | None = None,
    poll_sec: float = DEFAULT_POLL_SEC,
    http_call: Callable[[str, str, dict[str, str], bytes | None, int], tuple[int, bytes]] | None = None,
) -> dict[str, Any]:
    runner_code = "\n".join([
        "from worker.cloud_gpu_worker import CloudGpuRuntime",
        "payload = json.loads((work / 'payload.json').read_text(encoding='utf-8'))",
        "rt = CloudGpuRuntime()",
        "out = rt.run_judge_mmhal(payload['local_model'], payload['samples'])",
        "Path('/kaggle/working/vlm-result.json').write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')",
    ])
    nb = _build_kaggle_task_notebook(
        task_kind="judge",
        code_bundle_b64=_pack_repo_files(_all_d03_and_worker_files()),
        payload_gz_b64=_pack_json_gzip_b64({"local_model": local_model, "samples": samples}),
        packages=KAGGLE_PACKAGES,
        runner_code=runner_code,
    )
    return push_and_collect_kaggle_job(
        task_kind="judge",
        notebook=nb,
        gpu_type=gpu_type,
        username=username,
        key=key,
        poll_sec=poll_sec,
        http_call=http_call,
    )


def run_infer_batch_on_kaggle(
    *,
    model_id: str,
    items: list[dict[str, Any]],
    model_revision: str | None = None,
    adapter: str | None = None,
    max_new_tokens: int = 256,
    gpu_type: str = DEFAULT_GPU_SHAPE,
    username: str | None = None,
    key: str | None = None,
    poll_sec: float = DEFAULT_POLL_SEC,
    http_call: Callable[[str, str, dict[str, str], bytes | None, int], tuple[int, bytes]] | None = None,
) -> dict[str, Any]:
    runner_code = "\n".join([
        "from worker.cloud_gpu_worker import CloudGpuRuntime",
        "payload = json.loads((work / 'payload.json').read_text(encoding='utf-8'))",
        "rt = CloudGpuRuntime()",
        "out = rt.run_infer_batch(payload)",
        "Path('/kaggle/working/vlm-result.json').write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')",
    ])
    nb = _build_kaggle_task_notebook(
        task_kind="infer",
        code_bundle_b64=_pack_repo_files(_all_d03_and_worker_files()),
        payload_gz_b64=_pack_json_gzip_b64({
            "model_id": model_id,
            "model_revision": model_revision,
            "adapter": adapter,
            "max_new_tokens": int(max_new_tokens),
            "items": items,
        }),
        packages=KAGGLE_PACKAGES,
        runner_code=runner_code,
    )
    return push_and_collect_kaggle_job(
        task_kind="infer",
        notebook=nb,
        gpu_type=gpu_type,
        username=username,
        key=key,
        poll_sec=poll_sec,
        http_call=http_call,
    )
