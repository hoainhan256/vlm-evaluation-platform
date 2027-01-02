"""Remote GPU Cloud Worker server for Google Colab and Kaggle notebooks.

Pure Python standard-library HTTP server (`ThreadingHTTPServer`, zero extra web framework deps)
designed to run inside a free/paid Google Colab or Kaggle GPU notebook behind an HTTPS tunnel
(`cloudflared` quick tunnel or `ngrok`).

Supported authenticated endpoints (Bearer token via `VLM_CLOUD_GPU_TOKEN` or `--token`):
  - `GET  /health`       -> GPU model, VRAM, platform (`colab` / `kaggle` / `cloud`), active slot
  - `POST /detect/slot`  -> Run Tri-Jury slot (`v10`, `internvl`, `gemma4`) or `tasks_visual`
  - `POST /judge/mmhal`  -> Run B06 MMHal 0-6 rubric judge (`qwen3-4b`, `internvl35-8b`, `gemma4-12b`, `qwen25-1.5b`)
  - `POST /infer/batch`  -> Run Hugging Face VLM inference on a batch of samples

Also includes `build_cloud_notebook(platform=...)` to generate a ready-to-run `.ipynb` file
for Google Colab or Kaggle.
"""

from __future__ import annotations

import argparse
import base64
import gc
import hmac
import io
import json
import os
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from PIL import Image

MAX_REQUEST_BYTES = 64 * 1024 * 1024


def detect_cloud_platform() -> str:
    explicit = str(os.getenv("VLM_CLOUD_PLATFORM") or "").strip().lower()
    if explicit in ("colab", "kaggle", "cloud"):
        return explicit
    if os.getenv("COLAB_RELEASE_TAG") or os.getenv("COLAB_GPU") or Path("/content").is_dir():
        return "colab"
    if os.getenv("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/working").is_dir():
        return "kaggle"
    return "cloud"


def gpu_hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": detect_cloud_platform(),
        "cuda": False,
        "gpu": "CPU",
        "vram_gb": 0.0,
        "vram_allocated_gb": 0.0,
    }
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["cuda"] = True
            info["gpu"] = str(torch.cuda.get_device_name(0))
            info["vram_gb"] = round(float(props.total_memory) / 1e9, 2)
            info["vram_allocated_gb"] = round(float(torch.cuda.memory_allocated(0)) / 1e9, 2)
    except Exception:
        pass
    return info


def _decode_image_b64(b64: str) -> Image.Image:
    raw = base64.b64decode(b64)
    with Image.open(io.BytesIO(raw)) as img:
        return img.convert("RGB")


def _release_gpu(obj: Any) -> None:
    if obj is None:
        return
    try:
        from d03.mmhal_jury import release_cuda_model

        release_cuda_model(obj)
        return
    except Exception:
        pass
    try:
        close_fn = getattr(obj, "close", None)
        if callable(close_fn):
            close_fn()
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


class CloudGpuRuntime:
    """Thread-safe single-model-resident GPU runtime for Colab / Kaggle notebooks."""

    def __init__(
        self,
        *,
        slot_runner: Callable[[str, list[dict[str, Any]]], dict[str, dict[str, Any]]] | None = None,
        judge_runner: Callable[[str, list[dict[str, Any]]], dict[str, Any]] | None = None,
        infer_runner: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ):
        self._lock = threading.Lock()
        self._active_key: str | None = None
        self._active_obj: Any = None
        self._slot_runner = slot_runner
        self._judge_runner = judge_runner
        self._infer_runner = infer_runner

    def _release(self) -> None:
        if self._active_obj is not None:
            _release_gpu(self._active_obj)
            self._active_obj = None
        self._active_key = None

    def _acquire(self, key: str, builder: Callable[[], Any]) -> Any:
        if self._active_key == key and self._active_obj is not None:
            return self._active_obj
        self._release()
        self._active_obj = builder()
        self._active_key = key
        return self._active_obj

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            **gpu_hardware_info(),
            "active_model": self._active_key,
            "capabilities": ["detect_slot", "judge_mmhal", "infer_batch"],
        }

    def run_detect_slot(self, slot: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        slot_norm = str(slot or "").strip().lower()
        if slot_norm not in ("v10", "internvl", "gemma4", "tasks_visual"):
            raise ValueError(f"Unsupported detect slot: {slot}")
        if self._slot_runner is not None:
            with self._lock:
                return {"slot": slot_norm, "results": self._slot_runner(slot_norm, items)}

        with self._lock:
            import torch
            from d03 import mmhal_atom as atom
            from d03 import mmhal_gemma4 as g4
            from d03 import mmhal_v10 as v10

            # Allow online HF downloads on Colab/Kaggle unless explicitly disabled.
            os.environ.setdefault("HF_HUB_OFFLINE", "0")
            results: dict[str, dict[str, Any]] = {}
            with torch.inference_mode():
                if slot_norm == "v10":
                    model_obj = self._acquire("detect:v10", lambda: v10.Models())
                    for item in items:
                        sid = str(item["sample_id"])
                        img = _decode_image_b64(item["image_b64"])
                        try:
                            aud, fnd = v10.verify(str(item.get("question") or ""), str(item.get("answer") or ""), img, model_obj)
                            results[sid] = {"audit": aud, "findings": fnd, "error": None}
                        except Exception as err:
                            results[sid] = {"audit": None, "findings": [], "error": f"{type(err).__name__}: {str(err)[:180]}"}
                        finally:
                            img.close()
                elif slot_norm == "internvl":
                    model_obj = self._acquire(
                        "detect:internvl",
                        lambda: atom.Models(backend="internvl", load_dino=True, dino_device="cpu"),
                    )
                    for item in items:
                        sid = str(item["sample_id"])
                        img = _decode_image_b64(item["image_b64"])
                        try:
                            aud, fnd = atom.verify(str(item.get("question") or ""), str(item.get("answer") or ""), img, model_obj)
                            results[sid] = {"audit": aud, "findings": fnd, "error": None}
                        except Exception as err:
                            results[sid] = {"audit": None, "findings": [], "error": f"{type(err).__name__}: {str(err)[:180]}"}
                        finally:
                            img.close()
                elif slot_norm == "gemma4":
                    model_obj = self._acquire(
                        "detect:gemma4",
                        lambda: g4.Models(load_dino=True, dino_device="cpu"),
                    )
                    for item in items:
                        sid = str(item["sample_id"])
                        img = _decode_image_b64(item["image_b64"])
                        try:
                            aud, fnd = g4.verify(
                                str(item.get("question") or ""),
                                str(item.get("answer") or ""),
                                img,
                                model_obj,
                                enable_small_count_probe=False,
                            )
                            results[sid] = {"audit": aud, "findings": fnd, "error": None}
                        except Exception as err:
                            results[sid] = {"audit": None, "findings": [], "error": f"{type(err).__name__}: {str(err)[:220]}"}
                        finally:
                            img.close()
                else:
                    # Generic non-MMHal visual verification (SmolVLM2 on Cloud GPU)
                    import tempfile
                    from d03.tasks import check_tasks
                    from worker.model_adapters.smolvlm2 import SmolVLM2Adapter, SmolVLM2Config

                    adapter = self._acquire(
                        "detect:tasks_visual",
                        lambda: SmolVLM2Adapter(
                            SmolVLM2Config(
                                device="cuda:0" if torch.cuda.is_available() else "cpu",
                                local_files_only=False,
                                portable=True,
                            )
                        ),
                    )
                    with tempfile.TemporaryDirectory(prefix="vlm-cloud-vis-") as tmp:
                        for item in items:
                            sid = str(item["sample_id"])
                            img = _decode_image_b64(item["image_b64"])
                            img_path = Path(tmp) / f"{sid}.jpg"
                            img.save(img_path, format="JPEG", quality=92)
                            img.close()
                            try:
                                sample_obj = {
                                    "sample_id": sid,
                                    "question": str(item.get("question") or ""),
                                    "response": str(item.get("answer") or ""),
                                }
                                fnd = check_tasks(
                                    sample_obj,
                                    img_path,
                                    lambda req: adapter.generate(req).raw_response,
                                    tasks=item.get("tasks") or ["claims"],
                                    detector_id="tasks-v1/visual",
                                )
                                results[sid] = {"audit": None, "findings": fnd, "error": None}
                            except Exception as err:
                                results[sid] = {"audit": None, "findings": [], "error": f"{type(err).__name__}: {str(err)[:180]}"}
            return {"slot": slot_norm, "results": results, "hardware": gpu_hardware_info()}

    def run_judge_mmhal(self, local_model: str, samples: list[dict[str, Any]]) -> dict[str, Any]:
        if self._judge_runner is not None:
            with self._lock:
                return self._judge_runner(local_model, samples)

        with self._lock:
            from worker.evaluators.mmhal_judge import (
                LOCAL_JUDGE_CATALOG,
                LocalRubricJudge,
                parse_judge_score,
            )

            os.environ.setdefault("HF_HUB_OFFLINE", "0")
            if local_model not in LOCAL_JUDGE_CATALOG:
                raise ValueError(f"Unsupported judge model: {local_model}")
            runner = self._acquire(
                f"judge:{local_model}",
                lambda: LocalRubricJudge(local_model),
            )
            scores: list[dict[str, Any]] = []
            for sample in samples:
                sid = str(sample["sample_id"])
                raw = runner.generate(sample)
                score, explanation = parse_judge_score(raw)
                scores.append({"sample_id": sid, "score": score, "explanation": explanation})
            return {
                "judge": f"Cloud GPU ({LOCAL_JUDGE_CATALOG[local_model]['label']})",
                "local_model": local_model,
                "scores": scores,
                "hardware": gpu_hardware_info(),
            }

    def run_infer_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._infer_runner is not None:
            with self._lock:
                return self._infer_runner(payload)

        with self._lock:
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            os.environ.setdefault("HF_HUB_OFFLINE", "0")
            model_id = str(payload.get("model_id") or "").strip()
            if not model_id:
                raise ValueError("Missing model_id")
            revision = payload.get("model_revision") or None
            max_new_tokens = int(payload.get("max_new_tokens") or 256)
            items = payload.get("items") or []
            cache_key = f"infer:{model_id}@{revision or 'main'}"

            def _load() -> tuple[Any, Any]:
                has_cuda = torch.cuda.is_available()
                vram_gb = 0.0
                if has_cuda:
                    vram_gb = float(torch.cuda.get_device_properties(0).total_memory) / 1e9
                else:
                    print("[cloud-gpu] WARNING: CUDA not available! Inference on CPU will be very slow. Enable T4 GPU in Colab Runtime.", flush=True)
                compute_dtype = (
                    torch.bfloat16
                    if (has_cuda and torch.cuda.is_bf16_supported())
                    else (torch.float16 if has_cuda else torch.float32)
                )
                kwargs: dict[str, Any] = {"trust_remote_code": False}
                if revision:
                    kwargs["revision"] = revision

                # Cap visual token explosion on Qwen-VL / dynamic-resolution models while keeping OCR sharp.
                proc_kwargs = dict(kwargs)
                max_pix = int(os.getenv("VLM_CLOUD_MAX_PIXELS") or str(768 * 28 * 28))
                min_pix = int(os.getenv("VLM_CLOUD_MIN_PIXELS") or str(256 * 28 * 28))
                try:
                    proc = AutoProcessor.from_pretrained(
                        model_id, min_pixels=min_pix, max_pixels=max_pix, **proc_kwargs,
                    )
                except TypeError:
                    proc = AutoProcessor.from_pretrained(model_id, **proc_kwargs)
                    img_proc = getattr(proc, "image_processor", None)
                    if img_proc is not None and hasattr(img_proc, "max_pixels"):
                        img_proc.max_pixels = max_pix

                env_4bit = str(os.getenv("VLM_CLOUD_LOAD_IN_4BIT", "auto")).strip().lower()
                want_4bit = has_cuda and (
                    env_4bit in ("1", "true", "yes")
                    or (env_4bit == "auto" and vram_gb <= 18.0)
                )
                quant_cfg = None
                if want_4bit:
                    try:
                        from transformers import BitsAndBytesConfig

                        quant_cfg = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=compute_dtype,
                        )
                    except Exception:
                        quant_cfg = None

                load_kwargs: dict[str, Any] = dict(kwargs)
                if quant_cfg is not None:
                    load_kwargs["quantization_config"] = quant_cfg
                    load_kwargs["device_map"] = {"": 0}
                elif has_cuda:
                    load_kwargs["dtype"] = compute_dtype
                    load_kwargs["device_map"] = {"": 0}
                else:
                    load_kwargs["dtype"] = compute_dtype

                t_load = time.perf_counter()
                mdl = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs).eval()
                hw_after = gpu_hardware_info()
                print(
                    f"[cloud-gpu] Loaded {model_id} in {time.perf_counter() - t_load:.1f}s | "
                    f"4bit={quant_cfg is not None} | dtype={compute_dtype} | "
                    f"gpu={hw_after['gpu']} ({hw_after['vram_allocated_gb']:.1f}/{hw_after['vram_gb']:.1f} GB)",
                    flush=True,
                )
                return mdl, proc

            t_batch = time.perf_counter()
            model, processor = self._acquire(cache_key, _load)
            outputs: list[dict[str, Any]] = []
            with torch.inference_mode():
                for item in items:
                    sid = str(item["sample_id"])
                    question = str(item.get("question") or "")
                    imgs = [_decode_image_b64(b) for b in (item.get("images_b64") or []) if b]
                    try:
                        content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in imgs]
                        content.append({"type": "text", "text": question})
                        messages = [{"role": "user", "content": content}]
                        inputs = processor.apply_chat_template(
                            messages,
                            tokenize=True,
                            add_generation_prompt=True,
                            return_tensors="pt",
                            return_dict=True,
                        )
                        device = getattr(model, "device", "cuda:0" if torch.cuda.is_available() else "cpu")
                        inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in inputs.items()}
                        generated = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
                        prompt_len = inputs["input_ids"].shape[1]
                        text = processor.decode(generated[0, prompt_len:], skip_special_tokens=True).strip()
                        outputs.append({"sample_id": sid, "status": "completed", "response": text, "error": None})
                    except Exception as err:
                        outputs.append({"sample_id": sid, "status": "failed", "response": None, "error": f"{type(err).__name__}: {str(err)[:180]}"})
                    finally:
                        for im in imgs:
                            im.close()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elapsed = time.perf_counter() - t_batch
            per_item = elapsed / max(1, len(items))
            print(
                f"[cloud-gpu] infer_batch done: {len(items)} items in {elapsed:.1f}s ({per_item:.2f}s/sample)",
                flush=True,
            )
            return {
                "model_id": model_id,
                "model_revision": revision or "main",
                "outputs": outputs,
                "hardware": gpu_hardware_info(),
            }


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    token: str = "",
    runtime: CloudGpuRuntime | None = None,
) -> ThreadingHTTPServer:
    rt = runtime or CloudGpuRuntime()
    expected_token = str(token or "").strip()
    jobs_lock = threading.Lock()
    jobs: dict[str, dict[str, Any]] = {}

    def _dispatch_sync(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        ep = str(endpoint or "").strip().rstrip("/")
        if ep == "/detect/slot":
            return rt.run_detect_slot(payload.get("slot", ""), payload.get("items") or [])
        if ep == "/judge/mmhal":
            return rt.run_judge_mmhal(str(payload.get("local_model") or "qwen3-4b"), payload.get("samples") or [])
        if ep == "/infer/batch":
            return rt.run_infer_batch(payload)
        raise ValueError(f"Unsupported endpoint: {endpoint!r}")

    def _submit_async_job(endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        ep = str(endpoint or "").strip().rstrip("/")
        if ep not in ("/detect/slot", "/judge/mmhal", "/infer/batch"):
            raise ValueError(f"Unsupported async endpoint: {endpoint!r}")
        job_id = secrets.token_hex(8)
        entry: dict[str, Any] = {
            "job_id": job_id,
            "endpoint": ep,
            "status": "running",
            "started_at": time.monotonic(),
            "finished_at": None,
            "result": None,
            "error": None,
        }
        with jobs_lock:
            jobs[job_id] = entry
            if len(jobs) > 64:
                oldest_done = [
                    k for k, v in jobs.items()
                    if v.get("status") in ("completed", "failed")
                ]
                for old_key in oldest_done[: max(0, len(jobs) - 32)]:
                    jobs.pop(old_key, None)

        def _worker() -> None:
            try:
                res = _dispatch_sync(ep, payload)
                with jobs_lock:
                    entry["status"] = "completed"
                    entry["result"] = res
                    entry["finished_at"] = time.monotonic()
            except Exception as err:
                with jobs_lock:
                    entry["status"] = "failed"
                    entry["error"] = f"{type(err).__name__}: {err}"
                    entry["finished_at"] = time.monotonic()

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "status": "running"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Suppress noisy GET /jobs/<id> poll lines while keeping all real request logs.
            if self.command == "GET" and self.path.startswith("/jobs/"):
                return
            print(f"[cloud-gpu] {self.command} {self.path} -> {args[1] if len(args) > 1 else ''}", flush=True)

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if not expected_token:
                return True
            auth = str(self.headers.get("Authorization") or "")
            if not auth.startswith("Bearer "):
                self._send_json(401, {"error": "Missing Bearer token."})
                return False
            supplied = auth[len("Bearer "):].strip()
            if not hmac.compare_digest(supplied, expected_token):
                self._send_json(403, {"error": "Invalid Cloud GPU Auth Token."})
                return False
            return True

        def _read_json(self) -> dict[str, Any] | None:
            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length."})
                return None
            if length < 0 or length > MAX_REQUEST_BYTES:
                self._send_json(413, {"error": "Request body too large."})
                return None
            raw = self.rfile.read(length) if length else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except ValueError:
                self._send_json(400, {"error": "Invalid JSON body."})
                return None
            if not isinstance(data, dict):
                self._send_json(400, {"error": "Expected JSON object."})
                return None
            return data

        def do_GET(self) -> None:
            path = self.path.rstrip("/")
            if path == "/health":
                if not self._check_auth():
                    return
                self._send_json(200, rt.health())
                return
            if path.startswith("/jobs/"):
                if not self._check_auth():
                    return
                job_id = path[len("/jobs/"):].strip()
                with jobs_lock:
                    entry = jobs.get(job_id)
                    if entry is None:
                        snap = None
                    else:
                        end_t = entry["finished_at"] if entry["finished_at"] is not None else time.monotonic()
                        snap = {
                            "job_id": entry["job_id"],
                            "status": entry["status"],
                            "elapsed_sec": round(max(0.0, end_t - entry["started_at"]), 1),
                            "error": entry["error"],
                            **({"result": entry["result"]} if entry["status"] == "completed" else {}),
                        }
                if snap is None:
                    self._send_json(404, {"error": "Job not found."})
                    return
                self._send_json(200, snap)
                return
            self._send_json(404, {"error": "Not found."})

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            body = self._read_json()
            if body is None:
                return
            path = self.path.rstrip("/")
            try:
                if path == "/jobs/submit":
                    ep = str(body.get("endpoint") or "")
                    payload = body.get("payload")
                    if not isinstance(payload, dict):
                        raise ValueError("Missing payload object for /jobs/submit.")
                    accepted = _submit_async_job(ep, payload)
                    self._send_json(202, accepted)
                    return
                if path in ("/detect/slot", "/judge/mmhal", "/infer/batch"):
                    res = _dispatch_sync(path, body)
                    self._send_json(200, res)
                    return
                self._send_json(404, {"error": "Not found."})
            except ValueError as err:
                self._send_json(400, {"error": str(err)})
            except Exception as err:
                self._send_json(500, {"error": f"{type(err).__name__}: {str(err)[:240]}"})

    return ThreadingHTTPServer((host, int(port)), Handler)


def build_cloud_notebook(
    platform: str = "colab",
    *,
    repo_url: str = "https://github.com/hoainhan256/vlm-evaluation-platform.git",
    branch: str = "main",
    port: int = 8765,
) -> dict[str, Any]:
    """Generate a ready-to-run nbformat-4 Jupyter notebook for Google Colab or Kaggle GPU."""
    plat = "kaggle" if str(platform).lower().startswith("kaggle") else "colab"
    title = "Kaggle GPU" if plat == "kaggle" else "Google Colab GPU"
    workdir = "/kaggle/working/vlm-evaluation-platform" if plat == "kaggle" else "/content/vlm-evaluation-platform"

    intro_md = (
        f"# VLM Evaluation Platform — {title} Cloud Worker\n\n"
        "Notebook này biến GPU miễn phí/cloud (T4 / P100 / L4 / A100) thành **GPU Cloud Worker** cho web cục bộ:\n"
        "- Hỗ trợ **Detector Tri-Jury v1** (từng Slot 1 / Slot 2 / Slot 3 hoặc cả 3 bước).\n"
        "- Hỗ trợ **Chấm điểm MMHal (B06)** bằng mô hình giám khảo GPU.\n"
        "- Hỗ trợ **Suy luận Benchmark** không chiếm GPU máy cá nhân.\n\n"
        "**Hướng dẫn 3 bước:**\n"
        + (
            "1. Trong Kaggle: mở **Settings → Accelerator → GPU T4 x2 (hoặc P100)** và bật **Internet ON**.\n"
            if plat == "kaggle"
            else "1. Trong Google Colab: mở **Runtime → Change runtime type → T4 GPU (hoặc L4 / A100)**.\n"
        )
        + "2. Chạy lần lượt 3 cell bên dưới (Run All).\n"
        "3. Sao chép **Cloud GPU Worker URL** và **Cloud Auth Token** in ra ở Cell 3 rồi dán vào giao diện Web.\n"
    )

    cell1_setup = "\n".join([
        "# Cell 1: Kiểm tra GPU và cài đặt các gói cần thiết",
        "import subprocess, sys",
        "subprocess.run(['nvidia-smi'], check=False)",
        "pkgs = ['transformers>=5.20.0,<5.30', 'accelerate>=1.10', 'bitsandbytes>=0.49', 'huggingface_hub>=0.30', 'hf_transfer', 'num2words', 'timm', 'einops', 'sentencepiece', 'pillow']",
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *pkgs], check=True)",
        "# Tải cloudflared (tạo HTTPS tunnel miễn phí, không cần tài khoản ngrok)",
        "import urllib.request, os, stat",
        "cf = '/usr/local/bin/cloudflared' if os.access('/usr/local/bin', os.W_OK) else './cloudflared'",
        "if not os.path.exists(cf):",
        "    urllib.request.urlretrieve('https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64', cf)",
        "    os.chmod(cf, os.stat(cf).st_mode | stat.S_IEXEC)",
        "print('Setup GPU + cloudflared hoàn tất:', cf)",
    ])

    cell2_code = "\n".join([
        "# Cell 2: Tải mã nguồn dự án (hoặc giữ nguyên nếu đã clone)",
        "import os, subprocess",
        f"REPO_URL = {repo_url!r}  # Đổi thành link GitHub repo của bạn nếu khác",
        f"BRANCH = {branch!r}",
        f"WORKDIR = {workdir!r}",
        "if not os.path.isdir(WORKDIR):",
        "    subprocess.run(['git', 'clone', '--depth', '1', '-b', BRANCH, REPO_URL, WORKDIR], check=True)",
        "else:",
        "    subprocess.run(['git', '-C', WORKDIR, 'pull', '--ff-only'], check=False)",
        "os.chdir(WORKDIR)",
        "print('Thư mục làm việc:', os.getcwd())",
    ])

    cell3_start = "\n".join([
        "# Cell 3: Khởi động GPU Cloud Worker + mở HTTPS Tunnel",
        "import os, re, secrets, subprocess, sys, threading, time",
        "os.environ['HF_HUB_OFFLINE'] = '0'",
        f"os.environ['VLM_CLOUD_PLATFORM'] = {plat!r}",
        "TOKEN = os.environ.get('VLM_CLOUD_GPU_TOKEN') or ('vlm-cloud-' + secrets.token_urlsafe(24))",
        "os.environ['VLM_CLOUD_GPU_TOKEN'] = TOKEN",
        f"PORT = {int(port)}",
        "worker_proc = subprocess.Popen([sys.executable, '-m', 'worker.cloud_gpu_worker', '--host', '127.0.0.1', '--port', str(PORT), '--token', TOKEN])",
        "time.sleep(2)",
        "cf = '/usr/local/bin/cloudflared' if os.path.exists('/usr/local/bin/cloudflared') else './cloudflared'",
        "tunnel = subprocess.Popen([cf, 'tunnel', '--url', f'http://127.0.0.1:{PORT}', '--no-autoupdate'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)",
        "public_url = None",
        "for line in tunnel.stdout:",
        "    m = re.search(r'(https://[a-z0-9-]+\\.trycloudflare\\.com)', line)",
        "    if m:",
        "        public_url = m.group(1)",
        "        print('=' * 72, flush=True)",
        f"        print('GPU CLOUD WORKER ({title}) ĐÃ SẴN SÀNG!', flush=True)",
        "        print('Cloud GPU Worker URL :', public_url, flush=True)",
        "        print('Cloud Auth Token     :', TOKEN, flush=True)",
        "        print('=' * 72, flush=True)",
        "        print('Giữ cell này đang chạy trong suốt quá trình Detect / Judge / Inference.', flush=True)",
        "        break",
        "threading.Thread(target=lambda: [None for _ in tunnel.stdout], daemon=True).start()",
        "try:",
        "    worker_proc.wait()",
        "except KeyboardInterrupt:",
        "    tunnel.terminate()",
        "    worker_proc.terminate()",
    ])

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            **({"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}} if plat == "colab" else {}),
        },
        "cells": [
            {"cell_type": "markdown", "id": "intro", "metadata": {}, "source": intro_md},
            {"cell_type": "code", "id": "setup", "execution_count": None, "metadata": {}, "outputs": [], "source": cell1_setup},
            {"cell_type": "code", "id": "repo", "execution_count": None, "metadata": {}, "outputs": [], "source": cell2_code},
            {"cell_type": "code", "id": "serve", "execution_count": None, "metadata": {}, "outputs": [], "source": cell3_start},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--token", default="")
    parser.add_argument("--export-notebook", choices=("colab", "kaggle"), default=None)
    parser.add_argument("--repo-url", default="https://github.com/hoainhan256/vlm-evaluation-platform.git")
    parser.add_argument("--branch", default="main")
    args = parser.parse_args()

    if args.export_notebook:
        nb = build_cloud_notebook(args.export_notebook, repo_url=args.repo_url, branch=args.branch, port=args.port)
        print(json.dumps(nb, ensure_ascii=False, indent=2))
        return

    token = args.token or os.getenv("VLM_CLOUD_GPU_TOKEN") or ("vlm-cloud-" + secrets.token_urlsafe(24))
    server = create_server(args.host, args.port, token=token)
    hw = gpu_hardware_info()
    print(f"[cloud-gpu] Listening on http://{args.host}:{args.port} | platform={hw['platform']} | gpu={hw['gpu']} ({hw['vram_gb']} GB)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
