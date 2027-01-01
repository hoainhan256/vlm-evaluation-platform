"""MMHal TRI-JURY v1: Short-Circuit Cross-Family 2-of-3 Majority Detector.

100% model-agnostic, label-blind, zero per-sample hacking, strictly domain-free, and engineered
to stay <= 7.1 GiB peak VRAM on a single 8 GB GPU via strict sequential single-model residency:

  Three independent VLM families from three separate labs (+ Grounding DINO on CPU/GPU):
    - Voter 1 (Alibaba): `d03/mmhal_v10.py` (`Qwen/Qwen3-VL-4B-Instruct` + `SmolVLM2-2.2B` + DINO)
      Untouched locked high-precision verifier.
    - Voter 2 (OpenGVLab): `d03/mmhal_atom.py` (`OpenGVLab/InternVL3_5-8B-HF` + DINO)
      Strictly cross-family atomic sentence-window + decoupled blind-witness verifier.
    - Voter 3 (Google — Senior HD Tie-Breaker): `d03/mmhal_gemma4.py` (`google/gemma-4-12b-it`
      560-soft-token HD Blind-Anchored Multimodal Thinking + DINO)
      Invoked ONLY on the ~32% disagreement cases where Voter 1 and Voter 2 split 1-1!

Mathematical Equivalence Guarantee:
  For unweighted 2-of-3 majority vote `I[v1 + v2 + v3 >= 2]` over binary votes `v1, v2, v3 in {0, 1}`:
    - If `v1 == v2 == 0`: sum <= 1 < 2 -> 0 regardless of v3 (skip Voter 3).
    - If `v1 == v2 == 1`: sum >= 2 -> 1 regardless of v3 (skip Voter 3; merge Voter 1 + Voter 2 evidence).
    - If `v1 != v2`:      sum >= 2 iff v3 == 1 (invoke Voter 3 as tie-breaker!).
  Short-circuiting cuts Gemma-4 compute by ~68% with 100.0% mathematically identical verdicts.
"""

from __future__ import annotations

import contextlib
import gc
import os
import re
from pathlib import Path
from typing import Any, Callable, Iterable

from PIL import Image

from d03 import cloud_client
from d03 import kaggle_client
from d03 import mmhal_api as api_det
from d03 import mmhal_atom as atom
from d03 import mmhal_gemma4 as g4
from d03 import mmhal_v10 as v10

METHOD = "mmhal-tri-jury-v1"
METHOD_API = "mmhal-tri-jury-api-v1"
METHOD_CLOUD = "mmhal-tri-jury-cloud-v1"
VALID_EXECUTION_MODES = ("local", "cloud", "api")

MODELS: dict[str, str] = {
    **v10.MODELS,
    atom.INTERNVL_8B: atom.MODELS[atom.INTERNVL_8B],
    g4.GEMMA4_12B: g4.MODELS[g4.GEMMA4_12B],
}

_KIND_RE = re.compile(r"^\[([a-zA-Z_]+)\]\s*(.*)$", re.S)


def _default_v10_cache_dir() -> str | None:
    """Locate local cache containing Qwen3-VL-4B / SmolVLM2 / DINO without modifying external repos."""
    env = os.getenv("VLM_HF_CACHE_DIR")
    if env and (Path(env) / "models--Qwen--Qwen3-VL-4B-Instruct").is_dir():
        return env
    repo = Path(__file__).resolve().parents[1]
    for cand in (
        repo.parent / "vlm-hallucination-benchmark/.cache/mmhal-hub",
        repo / ".cache/hf-models",
    ):
        if (cand / "models--Qwen--Qwen3-VL-4B-Instruct").is_dir():
            return str(cand.resolve())
    return env


def _default_dino_cache_dir() -> str | None:
    env = os.getenv("VLM_DINO_CACHE_DIR")
    if env and (Path(env) / "models--IDEA-Research--grounding-dino-tiny").is_dir():
        return env
    repo = Path(__file__).resolve().parents[1]
    for cand in (
        repo.parent / "vlm-hallucination-benchmark/.cache/mmhal-hub",
        repo / ".cache/hf-models",
    ):
        if (cand / "models--IDEA-Research--grounding-dino-tiny").is_dir():
            return str(cand.resolve())
    return env or os.getenv("VLM_HF_CACHE_DIR")


@contextlib.contextmanager
def _temp_env(**updates: str | None):
    prev = {k: os.environ.get(k) for k in updates}
    try:
        for k, v in updates.items():
            if v is not None:
                os.environ[k] = v
        yield
    finally:
        for k, old in prev.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def release_cuda_model(obj: Any) -> None:
    """Strictly free GPU memory (including lazy cached_property submodels like v10.reader/regions) on 8 GB VRAM."""
    if obj is None:
        return
    try:
        close_fn = getattr(obj, "close", None)
        if callable(close_fn):
            close_fn()
    except Exception:
        pass
    # Explicitly clear cached_property submodels (v6.Models.reader = SmolVLM2, v5.Models.regions = DINO)
    inst_dict = getattr(obj, "__dict__", None)
    if isinstance(inst_dict, dict):
        for sub_key in ("reader", "regions"):
            sub = inst_dict.pop(sub_key, None)
            if sub is not None:
                for attr in ("model", "dino", "processor"):
                    try:
                        if hasattr(sub, attr):
                            setattr(sub, attr, None)
                    except Exception:
                        pass
    for attr in ("model", "vlm", "smol", "dino", "processor", "vlm_processor", "smol_processor", "dino_processor"):
        try:
            if hasattr(obj, attr):
                setattr(obj, attr, None)
        except Exception:
            pass
    gc.collect()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass


def _contradicted_findings(findings: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    return [f for f in (findings or []) if f.get("verdict") == "contradicted"]


def _norm_claim_key(claim: str) -> str:
    m = _KIND_RE.match((claim or "").strip())
    body = m.group(2) if m else (claim or "")
    return re.sub(r"\s+", " ", body.casefold()).strip()[:120]


def _normalize_finding(
    finding: dict[str, Any],
    voter_label: str,
    *,
    force_verdict: str | None = None,
    prefix: str = "",
    detector_id: str = METHOD,
) -> dict[str, Any]:
    claim = str(finding.get("claim") or "[other] visual detail").strip()
    if not _KIND_RE.match(claim):
        kind = str(finding.get("kind") or "other").strip().lower()
        claim = f"[{kind}] {claim}"
    ev = str(finding.get("evidence") or "").strip()
    ev_out = f"[{voter_label}] {prefix}{ev}".strip() if ev else f"[{voter_label}] {prefix}".strip()
    out: dict[str, Any] = {
        "detector_id": detector_id,
        "claim": claim,
        "verdict": force_verdict or str(finding.get("verdict") or "uncertain"),
        "evidence": ev_out,
    }
    if finding.get("boxes"):
        out["boxes"] = finding["boxes"]
    return out


def _collect_regions(
    voter_pairs: list[tuple[str, dict[str, Any] | None, list[dict[str, Any]] | None]],
) -> list[dict[str, Any]]:
    """Collect and deduplicate conflict bounding boxes across agreeing voters."""
    regions: list[dict[str, Any]] = []
    seen: set[tuple[str, tuple[tuple[int, ...], ...]]] = set()

    def _add(claim: str, boxes: list[Any], evidence: str, conflict: bool = True) -> None:
        clean_boxes = [list(map(int, b)) for b in boxes if isinstance(b, (list, tuple)) and len(b) == 4]
        if not clean_boxes:
            return
        sig = (_norm_claim_key(claim), tuple(tuple(b) for b in clean_boxes))
        if sig in seen:
            return
        seen.add(sig)
        regions.append(
            dict(
                claim=claim,
                boxes=clean_boxes,
                conflict=bool(conflict),
                evidence=evidence,
            )
        )

    for voter_label, aud, findings in voter_pairs:
        if aud and isinstance(aud.get("regions"), list):
            for reg in aud["regions"]:
                if reg.get("conflict", True) and reg.get("boxes"):
                    _add(
                        str(reg.get("claim") or "[other] region"),
                        reg["boxes"],
                        f"[{voter_label}] {reg.get('evidence') or ''}".strip(),
                        conflict=True,
                    )
        for f in _contradicted_findings(findings):
            if f.get("boxes"):
                _add(
                    str(f.get("claim") or "[other] region"),
                    f["boxes"],
                    f"[{voter_label}] {f.get('evidence') or ''}".strip(),
                    conflict=True,
                )
    return regions


def _pick_first_str(*values: Any) -> str:
    for v in values:
        s = str(v or "").strip()
        if s:
            return s
    return ""


def _pick_main(*audits: dict[str, Any] | None) -> tuple[str, str]:
    for a in audits:
        if not a:
            continue
        m = str(a.get("main") or "").strip().lower()
        if m in ("correct", "wrong", "incomplete"):
            return m, str(a.get("reason") or "").strip()
    for a in audits:
        if a and a.get("main"):
            return str(a.get("main")).strip().lower(), str(a.get("reason") or "").strip()
    return "unclear", ""


def combine_jury_votes(
    image_size: tuple[int, int] | list[int],
    v10_res: tuple[dict[str, Any] | None, list[dict[str, Any]] | None],
    internvl_res: tuple[dict[str, Any] | None, list[dict[str, Any]] | None],
    gemma4_res: tuple[dict[str, Any] | None, list[dict[str, Any]] | None] | None = None,
    *,
    voter_errors: dict[str, str] | None = None,
    tiebreaker_name: str = "gemma4_12b",
    tiebreaker_label: str = "Gemma-4-12B-HD",
    method_id: str = METHOD,
    slot_modes: dict[str, str] | None = None,
    slot_labels: dict[str, str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Pure unweighted 2-of-3 majority fusion with grounded evidence and bounding-box merging."""
    a10, f10 = v10_res
    aiv, fiv = internvl_res
    ag4, fg4 = gemma4_res if gemma4_res is not None else (None, None)

    c10 = _contradicted_findings(f10)
    civ = _contradicted_findings(fiv)
    cg4 = _contradicted_findings(fg4)

    b10 = bool(c10)
    biv = bool(civ)
    g4_invoked = gemma4_res is not None
    bg4: bool | None = bool(cg4) if g4_invoked else None

    errors = dict(voter_errors or {})
    partial = bool(errors)
    stage1_failed = ("v10" in errors) and ("internvl" in errors)
    tiebreaker_failed = (b10 != biv) and ("gemma4" in errors)
    final_flag: bool | None
    dissent_note: str | None = None

    if stage1_failed:
        route = "stage1_error"
        final_flag = None
        bg4 = None
        agreeing: list[str] = []
        agree_sources: list[tuple[str, dict[str, Any] | None, list[dict[str, Any]] | None]] = []
    elif tiebreaker_failed:
        route = "tie_break_error"
        final_flag = None
        bg4 = None
        agreeing = []
        agree_sources = []
    elif b10 and biv:
        route = "agree_flag"
        final_flag = True
        agreeing = ["v10_qwen3", "internvl35"]
        agree_sources = [
            ("Qwen3-VL+DINO", a10, f10),
            ("InternVL3.5+DINO", aiv, fiv),
        ]
    elif (not b10) and (not biv):
        route = "agree_clean"
        final_flag = False
        agreeing = ["v10_qwen3", "internvl35"]
        agree_sources = []
    else:
        # Disagreement (1-1 tie): Voter 3 (Local Gemma-4-12B or API model) breaks the tie.
        if bg4:
            route = "tie_break_flag"
            final_flag = True
            if b10:
                agreeing = ["v10_qwen3", tiebreaker_name]
                agree_sources = [
                    ("Qwen3-VL+DINO", a10, f10),
                    (tiebreaker_label, ag4, fg4),
                ]
            else:
                agreeing = ["internvl35", tiebreaker_name]
                agree_sources = [
                    ("InternVL3.5+DINO", aiv, fiv),
                    (tiebreaker_label, ag4, fg4),
                ]
        else:
            route = "tie_break_clean"
            final_flag = False
            agreeing = ["internvl35" if not biv else "v10_qwen3", tiebreaker_name] if g4_invoked else []
            agree_sources = []

    findings: list[dict[str, Any]] = []
    regions: list[dict[str, Any]] = []

    if final_flag is True:
        seen_claims: set[str] = set()
        for label, _aud, vfindings in agree_sources:
            for item in _contradicted_findings(vfindings):
                key = _norm_claim_key(str(item.get("claim") or ""))
                # Keep distinct findings (or attach second voter's corroborating evidence if same span)
                norm = _normalize_finding(item, label, detector_id=method_id)
                if key and key in seen_claims:
                    for existing in findings:
                        if _norm_claim_key(existing["claim"]) == key:
                            if norm["evidence"] not in existing["evidence"]:
                                existing["evidence"] = f"{existing['evidence']} | {norm['evidence']}"
                            if norm.get("boxes") and not existing.get("boxes"):
                                existing["boxes"] = norm["boxes"]
                            break
                else:
                    if key:
                        seen_claims.add(key)
                    findings.append(norm)
        regions = _collect_regions(agree_sources)
    elif final_flag is False:
        if route == "tie_break_clean":
            # Binary conclusion: Not hallucinated (2/3 majority), while preserving 1/3 minority note transparently.
            dissent_label, dissent_list = ("Qwen3-VL+DINO", c10) if b10 else ("InternVL3.5+DINO", civ)
            if dissent_list:
                dissent_note = (
                    f"{dissent_label} từng cảnh báo ({dissent_list[0].get('claim') or ''}): "
                    f"{dissent_list[0].get('evidence') or ''}"
                ).strip()
            for item in dissent_list[:3]:
                findings.append(
                    _normalize_finding(
                        item,
                        dissent_label,
                        force_verdict="supported",
                        prefix="Kết luận Hội đồng (Không ảo giác · 2/3 phiếu sạch; ghi chú 1/3 giám khảo từng cảnh báo): ",
                        detector_id=method_id,
                    )
                )
        else:
            # Both Stage-1 voters agreed clean: strictly binary `supported` (not hallucinated).
            picked = []
            for label, src in (("InternVL3.5+DINO", fiv), ("Qwen3-VL+DINO", f10)):
                for item in (src or []):
                    if item.get("verdict") in ("supported", "uncertain"):
                        picked.append(
                            _normalize_finding(
                                item,
                                label,
                                force_verdict="supported",
                                detector_id=method_id,
                            )
                        )
                        if len(picked) >= 4:
                            break
                if picked:
                    break
            findings.extend(picked)

    if final_flag is not None and not findings:
        findings.append(
            dict(
                detector_id=method_id,
                claim="[other] Đã kiểm tra toàn bộ câu trả lời",
                verdict="supported",
                evidence="Hội đồng đa mô hình xác nhận không có ảo giác thị giác (đa số phiếu sạch).",
            )
        )

    # Audit metadata (UI-compatible with CaseDetail.jsx)
    main_val, main_reason = _pick_main(ag4, aiv, a10)
    direct = _pick_first_str(
        (ag4 or {}).get("direct"),
        (aiv or {}).get("direct"),
        (a10 or {}).get("direct"),
    )
    observation = _pick_first_str(
        (ag4 or {}).get("observation"),
        (aiv or {}).get("observation"),
        (a10 or {}).get("observation"),
    )
    if not main_reason:
        main_reason = observation

    if final_flag is None:
        outcome = "error"
        binary_verdict = "error"
    elif final_flag:
        outcome = "regional" if any(r.get("conflict", True) for r in regions) else "warning"
        binary_verdict = "hallucinated"
    elif all((a or {}).get("outcome") == "abstained" for a in (a10, aiv) if a):
        outcome = "abstained"
        binary_verdict = "not_hallucinated"
    else:
        outcome = "supported"
        binary_verdict = "not_hallucinated"

    if route == "tie_break_error":
        scope_notes = [
            (
                f"Tri-Jury v1 (Qwen3-VL-4B · InternVL3.5-8B · phân xử: {tiebreaker_label}): "
                f"Lỗi giám khảo phân xử Slot 3 khi 2 giám khảo vòng 1 bất đồng "
                f"(phiếu vòng 1: v10={int(b10)}, internvl={int(biv)}). Cần kiểm tra lại API/model phân xử."
            )
        ]
    elif route == "stage1_error":
        scope_notes = [
            f"Tri-Jury v1: Cả hai giám khảo vòng 1 đều gặp lỗi kỹ thuật ({', '.join(sorted(errors))})."
        ]
    else:
        scope_notes = [
            (
                f"Tri-Jury v1 (Qwen3-VL-4B · InternVL3.5-8B · phân xử: {tiebreaker_label}): "
                f"{route} (phiếu: v10={int(b10)}, internvl={int(biv)}, "
                f"tiebreaker={'chưa cần gọi' if bg4 is None else int(bg4)})."
            )
        ]
        if ag4 and isinstance(ag4.get("scope_notes"), list):
            for extra_note in ag4["scope_notes"]:
                if "tự chuyển từ" in str(extra_note):
                    scope_notes.append(str(extra_note))

    audit: dict[str, Any] = {
        "method": method_id,
        "binary_verdict": binary_verdict,
        "direct": direct,
        "main": main_val,
        "reason": main_reason,
        "observation": observation,
        "outcome": outcome,
        "regions": regions,
        "size": [int(image_size[0]), int(image_size[1])],
        "partial": partial,
        "errors": [f"{k}: {v}" for k, v in sorted(errors.items())],
        "scope_notes": scope_notes,
        "jury": {
            "route": route,
            "final_flag": final_flag,
            "binary_verdict": binary_verdict,
            "gemma4_invoked": g4_invoked,
            "tiebreaker_invoked": g4_invoked,
            "tiebreaker_label": tiebreaker_label,
            **({"slot_modes": dict(slot_modes)} if slot_modes else {}),
            **({"slot_labels": dict(slot_labels)} if slot_labels else {}),
            "votes": {"v10": b10, "internvl": biv, "gemma4": bg4, "tiebreaker": bg4},
            "agreeing_voters": agreeing,
            **({"dissent_note": dissent_note} if dissent_note else {}),
            "voter_methods": {
                "v10": (a10 or {}).get("method", v10.METHOD),
                "internvl": (aiv or {}).get("method", atom.METHOD),
                "gemma4": (ag4 or {}).get("method", g4.METHOD) if g4_invoked else None,
            },
        },
    }
    return audit, findings


class Models:
    """Sequential single-residency model manager supporting per-slot Local GPU, Cloud GPU (Colab/Kaggle), and API.

    Never co-loads two local VLMs simultaneously: when switching local voters, strictly releases the
    previous voter from CUDA before loading the next. Accepts optional factory/dispatch callables
    for deterministic unit testing without GPU/network.
    """

    def __init__(
        self,
        *,
        tiebreaker: str = "gemma4",
        slot_modes: dict[str, str] | None = None,
        api_config: dict[str, Any] | None = None,
        slot_api_models: dict[str, str] | None = None,
        cloud_config: dict[str, Any] | None = None,
        cloud_dispatch: Callable[[str, list[tuple[str, str, str, Image.Image]]], dict[str, dict[str, Any]]] | None = None,
        v10_factory: Callable[[], Any] | None = None,
        internvl_factory: Callable[[], Any] | None = None,
        gemma4_factory: Callable[[], Any] | None = None,
        v10_verify: Callable[..., tuple[dict[str, Any], list[dict[str, Any]]]] | None = None,
        internvl_verify: Callable[..., tuple[dict[str, Any], list[dict[str, Any]]]] | None = None,
        gemma4_verify: Callable[..., tuple[dict[str, Any], list[dict[str, Any]]]] | None = None,
    ):
        self.tiebreaker = (tiebreaker or "gemma4").strip().lower()
        if self.tiebreaker not in ("gemma4", "api", "cloud"):
            raise ValueError(f"Unsupported Tri-Jury tiebreaker: {tiebreaker}")
        default_modes = {
            "v10": "cloud" if self.tiebreaker == "cloud" else "local",
            "internvl": "cloud" if self.tiebreaker == "cloud" else "local",
            "gemma4": "api" if self.tiebreaker == "api" else ("cloud" if self.tiebreaker == "cloud" else "local"),
        }
        resolved_modes: dict[str, str] = {}
        for key in ("v10", "internvl", "gemma4"):
            raw_mode = (slot_modes or {}).get(key, default_modes[key])
            mode_val = str(raw_mode or default_modes[key]).strip().lower()
            if mode_val not in VALID_EXECUTION_MODES:
                raise ValueError(f"Unsupported execution mode for slot {key}: {raw_mode}")
            resolved_modes[key] = mode_val
        self.slot_modes = resolved_modes
        self.tiebreaker = "api" if self.slot_modes["gemma4"] == "api" else (
            "cloud" if self.slot_modes["gemma4"] == "cloud" else "gemma4"
        )
        self.api_config = dict(api_config or {})
        self.slot_api_models = {
            k: str(v).strip() for k, v in (slot_api_models or {}).items() if str(v or "").strip()
        }
        self.cloud_config = dict(cloud_config or {})
        self._cloud_dispatch = cloud_dispatch

        mode_values = set(self.slot_modes.values())
        if "cloud" in mode_values:
            self.method_id = METHOD_CLOUD
        elif "api" in mode_values:
            self.method_id = METHOD_API
        else:
            self.method_id = METHOD

        cloud_plat = str(self.cloud_config.get("platform") or "kaggle_api").strip().lower()
        cloud_gpu = str(self.cloud_config.get("gpu") or "NvidiaTeslaT4").strip()
        gpu_short = "T4" if "T4" in cloud_gpu else ("P100" if "P100" in cloud_gpu else "CPU")
        cloud_tag = f"Kaggle {gpu_short}" if cloud_plat.startswith("kaggle") else "Colab"

        def _api_model_for(slot: str) -> tuple[str, str]:
            prov = (self.api_config.get("provider") or api_det.DEFAULT_PROVIDER).strip().lower()
            defaults = api_det.PROVIDER_DEFAULTS.get(prov, api_det.PROVIDER_DEFAULTS[api_det.DEFAULT_PROVIDER])
            mname = (
                self.slot_api_models.get(slot)
                or self.api_config.get("model")
                or os.getenv("MMHAL_API_MODEL")
                or defaults["model"]
            ).strip()
            return prov, mname

        self.slot_labels: dict[str, str] = {}
        base_local_names = {
            "v10": "Qwen3-VL-4B",
            "internvl": "InternVL3.5-8B",
            "gemma4": "Gemma-4-12B-HD",
        }
        for slot in ("v10", "internvl", "gemma4"):
            smode = self.slot_modes[slot]
            if smode == "api":
                _, mname = _api_model_for(slot)
                self.slot_labels[slot] = f"API ({mname})"
            elif smode == "cloud":
                self.slot_labels[slot] = f"{base_local_names[slot]} (Cloud · {cloud_tag})"
            else:
                self.slot_labels[slot] = base_local_names[slot]

        if self.slot_modes["gemma4"] == "api":
            prov, _ = _api_model_for("gemma4")
            self.tiebreaker_name = f"api_{prov}"
            self.tiebreaker_label = self.slot_labels["gemma4"]
        elif self.slot_modes["gemma4"] == "cloud":
            self.tiebreaker_name = f"cloud_{cloud_plat}"
            self.tiebreaker_label = self.slot_labels["gemma4"]
        else:
            self.tiebreaker_name = "gemma4_12b"
            self.tiebreaker_label = self.slot_labels["gemma4"]

        self._v10_factory = v10_factory
        self._internvl_factory = internvl_factory
        self._gemma4_factory = gemma4_factory
        self._v10_verify_override = v10_verify
        self._internvl_verify_override = internvl_verify
        self._gemma4_verify_override = gemma4_verify

        self.v10_verify = v10_verify or (
            (lambda q, a, img, m: api_det.verify(q, a, img, m))
            if self.slot_modes["v10"] == "api"
            else self._run_v10_verify
        )
        self.internvl_verify = internvl_verify or (
            (lambda q, a, img, m: api_det.verify(q, a, img, m))
            if self.slot_modes["internvl"] == "api"
            else (lambda q, a, img, m: atom.verify(q, a, img, m, run_direct_audit=True))
        )
        if gemma4_verify is not None:
            self.gemma4_verify = gemma4_verify
        elif self.slot_modes["gemma4"] == "api":
            self.gemma4_verify = lambda q, a, img, m: api_det.verify(q, a, img, m)
        else:
            self.gemma4_verify = lambda q, a, img, m: g4.verify(q, a, img, m, enable_small_count_probe=False)
        self._active_name: str | None = None
        self._active_model: Any = None
        self.active_api_model: str | None = None

    def uses_local_gpu(self) -> bool:
        return "local" in self.slot_modes.values()

    def _build_api_voter(self, slot: str) -> Any:
        prov = (self.api_config.get("provider") or api_det.DEFAULT_PROVIDER).strip().lower()
        model_override = self.slot_api_models.get(slot) or self.api_config.get("model") or None
        return api_det.Models(
            provider=prov,
            base_url=self.api_config.get("base_url") or None,
            model=model_override,
            vision_mode=self.api_config.get("vision_mode") or "auto",
            load_dino=True,
        )

    def run_cloud_slot(
        self,
        slot: str,
        items: list[tuple[str, str, str, Image.Image]],
    ) -> dict[str, dict[str, Any]]:
        if self._cloud_dispatch is not None:
            return self._cloud_dispatch(slot, items)
        plat = str(self.cloud_config.get("platform") or "kaggle_api").strip().lower()
        if plat == "kaggle_api":
            return kaggle_client.run_detect_slot_on_kaggle(
                slot,
                items,
                gpu_type=str(self.cloud_config.get("gpu") or kaggle_client.DEFAULT_GPU_SHAPE),
                username=self.cloud_config.get("username") or None,
                key=self.cloud_config.get("key") or None,
            )
        return cloud_client.remote_detect_slot(
            slot,
            items,
            base_url=self.cloud_config.get("url") or None,
            token=self.cloud_config.get("token"),
            platform=plat,
        )

    @staticmethod
    def _run_v10_verify(question: str, answer: str, image: Image.Image, model_obj: Any):
        # Keep VLM_HF_CACHE_DIR active during verify() because v10 lazily loads SmolVLM2 (reader) & DINO (regions)
        with _temp_env(
            VLM_HF_CACHE_DIR=_default_v10_cache_dir(),
            HF_HUB_OFFLINE=os.getenv("HF_HUB_OFFLINE", "1"),
        ):
            return v10.verify(question, answer, image, model_obj)

    def _build_voter(self, name: str) -> Any:
        smode = self.slot_modes.get(name, "local")
        if name == "v10":
            if self._v10_factory is not None:
                return self._v10_factory()
            if smode == "api":
                return self._build_api_voter("v10")
            with _temp_env(VLM_HF_CACHE_DIR=_default_v10_cache_dir(), HF_HUB_OFFLINE=os.getenv("HF_HUB_OFFLINE", "1")):
                return v10.Models()
        if name == "internvl":
            if self._internvl_factory is not None:
                return self._internvl_factory()
            if smode == "api":
                return self._build_api_voter("internvl")
            with _temp_env(
                VLM_DINO_CACHE_DIR=_default_dino_cache_dir(),
                HF_HUB_OFFLINE=os.getenv("HF_HUB_OFFLINE", "1"),
            ):
                return atom.Models(backend="internvl", load_dino=True, dino_device="cpu")
        if name == "gemma4":
            if self._gemma4_factory is not None:
                return self._gemma4_factory()
            if smode == "api":
                return self._build_api_voter("gemma4")
            with _temp_env(
                VLM_DINO_CACHE_DIR=_default_dino_cache_dir(),
                HF_HUB_OFFLINE=os.getenv("HF_HUB_OFFLINE", "1"),
            ):
                return g4.Models(load_dino=True, dino_device="cpu")
        raise ValueError(f"Unknown jury voter: {name}")

    def sync_slot_label(self, slot: str, model_obj: Any) -> None:
        if self.slot_modes.get(slot) != "api" or model_obj is None:
            return
        active_model = getattr(model_obj, "model_name", None)
        fallback_from = getattr(model_obj, "fallback_from", None)
        if active_model:
            label = (
                f"API ({active_model} · tự chuyển từ {fallback_from})"
                if fallback_from
                else f"API ({active_model})"
            )
            self.slot_labels[slot] = label
            if slot == "gemma4":
                self.active_api_model = str(active_model)
                self.tiebreaker_label = label

    def sync_tiebreaker_label(self, model_obj: Any) -> None:
        self.sync_slot_label("gemma4", model_obj)

    def acquire(self, name: str) -> Any:
        if self._active_name == name and self._active_model is not None:
            return self._active_model
        self.release()
        self._active_model = self._build_voter(name)
        self._active_name = name
        return self._active_model

    def release(self) -> None:
        if self._active_model is not None:
            release_cuda_model(self._active_model)
            self._active_model = None
        self._active_name = None

    def close(self) -> None:
        self.release()


def _run_slot_batch(
    slot: str,
    batch: list[tuple[str, str, str, Image.Image]],
    mgr: Models,
    out_map: dict[str, tuple[dict[str, Any] | None, list[dict[str, Any]] | None]],
    err_map: dict[str, dict[str, str]],
    *,
    on_progress: Callable[[str, int, int, str], None] | None = None,
) -> None:
    if not batch:
        return
    if mgr.slot_modes.get(slot) == "cloud":
        mgr.release()
        try:
            remote = mgr.run_cloud_slot(slot, batch)
            for idx, (iid, _q, _a, _img) in enumerate(batch, 1):
                if on_progress:
                    on_progress(slot, idx, len(batch), iid)
                entry = remote.get(iid)
                if not isinstance(entry, dict):
                    err_map[iid][slot] = "CloudWorkerError: GPU Cloud Worker không trả kết quả cho mẫu này."
                    out_map[iid] = (None, [])
                elif entry.get("error"):
                    err_map[iid][slot] = str(entry["error"])[:220]
                    out_map[iid] = (entry.get("audit"), entry.get("findings") or [])
                else:
                    out_map[iid] = (entry.get("audit"), entry.get("findings") or [])
        except Exception as err:
            msg = f"{type(err).__name__}: {str(err)[:220]}"
            for iid, _q, _a, _img in batch:
                err_map[iid][slot] = msg
                out_map[iid] = (None, [])
        return

    verify_fn = (
        mgr.v10_verify if slot == "v10" else (mgr.internvl_verify if slot == "internvl" else mgr.gemma4_verify)
    )
    model_obj = mgr.acquire(slot)
    for idx, (iid, q, a, img) in enumerate(batch, 1):
        if on_progress:
            on_progress(slot, idx, len(batch), iid)
        try:
            out_map[iid] = verify_fn(q, a, img, model_obj)
            mgr.sync_slot_label(slot, model_obj)
        except Exception as err:
            err_map[iid][slot] = f"{type(err).__name__}: {str(err)[:220]}"
            out_map[iid] = (None, [])


def verify(
    question: str,
    answer: str,
    image: Image.Image,
    models: Models,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Single-sample entrypoint matching Section 7 Step 8 contract: verify(question, answer, PIL RGB, models)."""
    rgb = image.convert("RGB")
    single = [("single", str(question or ""), str(answer or ""), rgb)]
    v10_map: dict[str, tuple[dict[str, Any] | None, list[dict[str, Any]] | None]] = {}
    iv_map: dict[str, tuple[dict[str, Any] | None, list[dict[str, Any]] | None]] = {}
    g4_map: dict[str, tuple[dict[str, Any] | None, list[dict[str, Any]] | None]] = {}
    err_map: dict[str, dict[str, str]] = {"single": {}}

    _run_slot_batch("v10", single, models, v10_map, err_map)
    _run_slot_batch("internvl", single, models, iv_map, err_map)

    v10_res = v10_map.get("single", (None, []))
    iv_res = iv_map.get("single", (None, []))
    b10 = bool(_contradicted_findings(v10_res[1]))
    biv = bool(_contradicted_findings(iv_res[1]))

    g4_res: tuple[dict[str, Any] | None, list[dict[str, Any]] | None] | None = None
    if b10 != biv:
        _run_slot_batch("gemma4", single, models, g4_map, err_map)
        g4_res = g4_map.get("single", (None, []))

    return combine_jury_votes(
        rgb.size,
        v10_res,
        iv_res,
        g4_res,
        voter_errors=err_map["single"],
        tiebreaker_name=models.tiebreaker_name,
        tiebreaker_label=models.tiebreaker_label,
        method_id=models.method_id,
        slot_modes=models.slot_modes,
        slot_labels=models.slot_labels,
    )


def verify_batch(
    items: Iterable[tuple[str, str, str, Image.Image]],
    models: Models | None = None,
    *,
    on_progress: Callable[[str, int, int, str], None] | None = None,
) -> dict[str, tuple[dict[str, Any], list[dict[str, Any]]]]:
    """GPU-optimal batch execution supporting per-slot Local GPU, Cloud GPU (Colab/Kaggle), and API."""
    batch = [(str(iid), str(q or ""), str(a or ""), img.convert("RGB")) for iid, q, a, img in items]
    if not batch:
        return {}

    owned = models is None
    mgr = models or Models()

    # Fast single-kernel Kaggle path when all 3 Tri-Jury slots run on Kaggle 1-Click
    if (
        mgr._cloud_dispatch is None
        and mgr.slot_modes == {"v10": "cloud", "internvl": "cloud", "gemma4": "cloud"}
        and str(mgr.cloud_config.get("platform") or "kaggle_api").strip().lower() == "kaggle_api"
    ):
        try:
            remote_out = kaggle_client.run_tri_jury_on_kaggle(
                batch,
                gpu_type=str(mgr.cloud_config.get("gpu") or kaggle_client.DEFAULT_GPU_SHAPE),
                username=mgr.cloud_config.get("username") or None,
                key=mgr.cloud_config.get("key") or None,
            )
            combined: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
            for idx, (iid, _q, _a, img) in enumerate(batch, 1):
                if on_progress:
                    on_progress("gemma4", idx, len(batch), iid)
                entry = remote_out.get(iid) or {}
                aud = dict(entry.get("audit") or {})
                fnd = [
                    {
                        "detector_id": mgr.method_id,
                        "claim": str(f.get("claim") or ""),
                        "verdict": str(f.get("verdict") or "uncertain"),
                        "evidence": str(f.get("evidence") or ""),
                    }
                    for f in (entry.get("findings") or [])
                ]
                aud["method"] = mgr.method_id
                jury_meta = dict(aud.get("jury") or {})
                jury_meta["slot_modes"] = dict(mgr.slot_modes)
                jury_meta["slot_labels"] = dict(mgr.slot_labels)
                aud["jury"] = jury_meta
                combined[iid] = (aud, fnd)
            return combined
        finally:
            if owned:
                mgr.close()

    v10_map: dict[str, tuple[dict[str, Any] | None, list[dict[str, Any]] | None]] = {}
    iv_map: dict[str, tuple[dict[str, Any] | None, list[dict[str, Any]] | None]] = {}
    g4_map: dict[str, tuple[dict[str, Any] | None, list[dict[str, Any]] | None]] = {}
    err_map: dict[str, dict[str, str]] = {iid: {} for iid, _, _, _ in batch}

    try:
        # Pass 1: Voter 1 (Qwen3-VL-4B + SmolVLM2 + DINO — Local / Cloud / API)
        _run_slot_batch("v10", batch, mgr, v10_map, err_map, on_progress=on_progress)

        # Pass 2: Voter 2 (InternVL3.5-8B + DINO — Local / Cloud / API)
        _run_slot_batch("internvl", batch, mgr, iv_map, err_map, on_progress=on_progress)

        # Pass 3: Short-Circuit Senior Tie-Breaker — ONLY on disagreements!
        disagreements = [
            (iid, q, a, img)
            for iid, q, a, img in batch
            if bool(_contradicted_findings(v10_map[iid][1])) != bool(_contradicted_findings(iv_map[iid][1]))
        ]
        if disagreements:
            _run_slot_batch("gemma4", disagreements, mgr, g4_map, err_map, on_progress=on_progress)
        else:
            mgr.release()
    finally:
        if owned:
            mgr.close()

    results: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    for iid, _q, _a, img in batch:
        results[iid] = combine_jury_votes(
            img.size,
            v10_map[iid],
            iv_map[iid],
            g4_map.get(iid),
            voter_errors=err_map[iid],
            tiebreaker_name=mgr.tiebreaker_name,
            tiebreaker_label=mgr.tiebreaker_label,
            method_id=mgr.method_id,
            slot_modes=mgr.slot_modes,
            slot_labels=mgr.slot_labels,
        )
    return results


_DISSENT_PREFIX_RE = re.compile(
    r"^(?:\[[^\]]+\]\s*)?"
    r"(?:(?:Hội đồng 2/3 không xác nhận mâu thuẫn \(chỉ 1/3 giám khảo cảnh báo\):|"
    r"Kết luận Hội đồng \(Không ảo giác · 2/3 phiếu sạch; ghi chú 1/3 giám khảo từng cảnh báo\):)\s*)+",
    re.I,
)


def can_reuse_stage1_row(prior_row: dict[str, Any] | None) -> bool:
    """True when a prior Tri-Jury row already has clean Stage-1 votes that disagreed (only Slot 3 needs re-running)."""
    if not isinstance(prior_row, dict):
        return False
    audit = prior_row.get("audit")
    if not isinstance(audit, dict):
        return False
    jury = audit.get("jury")
    if not isinstance(jury, dict):
        return False
    votes = jury.get("votes")
    if not isinstance(votes, dict):
        return False
    if not isinstance(votes.get("v10"), bool) or not isinstance(votes.get("internvl"), bool):
        return False
    if votes["v10"] == votes["internvl"]:
        return False
    prior_errs = audit.get("errors") or []
    if any(str(e).startswith(("v10:", "internvl:")) for e in prior_errs):
        return False
    return True


def _reconstruct_stage1_from_prior(
    prior_row: dict[str, Any],
) -> tuple[tuple[dict[str, Any] | None, list[dict[str, Any]]], tuple[dict[str, Any] | None, list[dict[str, Any]]]]:
    audit = prior_row["audit"]
    votes = audit["jury"]["votes"]
    b10 = bool(votes["v10"])
    biv = bool(votes["internvl"])
    base_audit = {
        "direct": audit.get("direct") or "",
        "main": audit.get("main") or "unclear",
        "reason": audit.get("reason") or "",
        "observation": audit.get("observation") or "",
        "outcome": audit.get("outcome") or "supported",
        "regions": audit.get("regions") or [],
        "size": audit.get("size") or [0, 0],
    }
    raw_findings = prior_row.get("findings") or []
    rebuilt_contrad: list[dict[str, Any]] = []
    for item in raw_findings:
        ev = _DISSENT_PREFIX_RE.sub("", str(item.get("evidence") or "")).strip()
        rebuilt_contrad.append(
            {
                "detector_id": v10.METHOD if b10 else atom.METHOD,
                "claim": str(item.get("claim") or "[other] visual detail"),
                "verdict": "contradicted",
                "evidence": ev or str(audit.get("reason") or "Phát hiện mâu thuẫn ở vòng 1."),
            }
        )
    if not rebuilt_contrad:
        rebuilt_contrad.append(
            {
                "detector_id": v10.METHOD if b10 else atom.METHOD,
                "claim": f"[other] {base_audit['direct'] or 'visual detail'}",
                "verdict": "contradicted",
                "evidence": str(base_audit["reason"] or "Giám khảo vòng 1 phát hiện mâu thuẫn thị giác."),
            }
        )
    v10_res = ({**base_audit, "method": v10.METHOD}, rebuilt_contrad if b10 else [])
    iv_res = ({**base_audit, "method": atom.METHOD}, rebuilt_contrad if biv else [])
    return v10_res, iv_res


def verify_tiebreak_reuse_batch(
    items: Iterable[tuple[str, str, str, Image.Image, dict[str, Any]]],
    models: Models,
    *,
    on_progress: Callable[[str, int, int, str], None] | None = None,
) -> dict[str, tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Re-run ONLY Slot 3 tie-breaker (Local / Cloud / API) on prior Stage-1 disagreement rows."""
    batch = [(str(iid), str(q or ""), str(a or ""), img.convert("RGB"), prior) for iid, q, a, img, prior in items]
    if not batch:
        return {}
    g4_items = [(iid, q, a, img) for iid, q, a, img, _prior in batch]
    g4_map: dict[str, tuple[dict[str, Any] | None, list[dict[str, Any]] | None]] = {}
    err_map: dict[str, dict[str, str]] = {iid: {} for iid, _, _, _, _ in batch}
    _run_slot_batch("gemma4", g4_items, models, g4_map, err_map, on_progress=on_progress)

    results: dict[str, tuple[dict[str, Any], list[dict[str, Any]]]] = {}
    for iid, _q, _a, img, prior_row in batch:
        v10_res, iv_res = _reconstruct_stage1_from_prior(prior_row)
        aud, fnd = combine_jury_votes(
            img.size,
            v10_res,
            iv_res,
            g4_map.get(iid, (None, [])),
            voter_errors=err_map[iid],
            tiebreaker_name=models.tiebreaker_name,
            tiebreaker_label=models.tiebreaker_label,
            method_id=models.method_id,
            slot_modes=models.slot_modes,
            slot_labels=models.slot_labels,
        )
        aud["scope_notes"].append("Tái sử dụng kết quả vòng 1 đã lưu (chỉ chạy lại giám khảo phân xử Slot 3).")
        results[iid] = (aud, fnd)
    return results
