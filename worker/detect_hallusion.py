"""HallusionBench Web Worker bridge: precomputed fast-path, degraded D1/OCR mode, and safe image serving."""

from __future__ import annotations

import argparse
import base64
from collections.abc import Mapping, Sequence
import json
from pathlib import Path, PurePosixPath
import re
import sys
import tempfile
from typing import Any

from worker.datasets import validate_run_bundle
from worker.hallusion.d1_invariance import detect_d1
from worker.hallusion.schemas import read_jsonl
from worker.hallusion.tier1 import analyze_record

HALLUSION_BACKENDS: dict[str, dict[str, str]] = {
    "single_sample": {
        "detector_id": "hallusion-detect-single-v1",
        "mode": "single_sample",
    },
    "paired_audit": {
        "detector_id": "hallusion-detect-paired-v1",
        "mode": "paired_audit",
    },
}

_VALID_VERDICTS = frozenset({"supported", "contradicted", "uncertain"})
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_MAX_IMAGE_BYTES = 12 * 1024 * 1024


class ImageUnavailable(ValueError):
    """Raised when a HallusionBench sample image cannot be located or safely verified."""


def _normalize_backend(backend: str | None) -> tuple[str, str]:
    key = (backend or "single_sample").strip().lower()
    if key not in HALLUSION_BACKENDS:
        raise ValueError(
            f"Unsupported HallusionBench backend {backend!r}; expected one of {sorted(HALLUSION_BACKENDS)}"
        )
    spec = HALLUSION_BACKENDS[key]
    return spec["mode"], spec["detector_id"]


def _contract_findings(findings: Sequence[Mapping[str, Any]] | None, default_detector_id: str) -> list[dict[str, str]]:
    cleaned: list[dict[str, str]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for item in findings or []:
        if not isinstance(item, Mapping):
            continue
        verdict = str(item.get("verdict") or "uncertain").strip()
        if verdict not in _VALID_VERDICTS:
            verdict = "uncertain"
        detector_id = str(item.get("detector_id") or default_detector_id).strip() or default_detector_id
        claim = str(item.get("claim") or "HallusionBench detection check.").strip() or "HallusionBench detection check."
        evidence = str(item.get("evidence") or "Checked via HallusionBench detector.").strip() or "Checked via HallusionBench detector."
        key = (detector_id, claim, verdict, evidence)
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(
            {
                "detector_id": detector_id,
                "claim": claim,
                "verdict": verdict,
                "evidence": evidence,
            }
        )
    return cleaned


def _safe_load_json(path: Path | None) -> Any | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _safe_load_jsonl_map(path: Path | None, key: str = "sample_id") -> dict[str, dict[str, Any]]:
    if path is None or not path.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        k = row.get(key)
        if isinstance(k, str) and k:
            out[k] = row
    return out


def _visual_input_of(sample: Mapping[str, Any]) -> int:
    meta = sample.get("metadata") if isinstance(sample.get("metadata"), Mapping) else {}
    raw_vis = meta.get("visual_input")
    if isinstance(raw_vis, int) and not isinstance(raw_vis, bool) and raw_vis in {0, 1, 2}:
        return raw_vis
    if isinstance(raw_vis, str) and raw_vis.strip() in {"0", "1", "2"}:
        return int(raw_vis.strip())
    return 0 if not sample.get("image_ref") else 1


def _bundle_sample_to_contract_a(bundle: Mapping[str, Any], sample: Mapping[str, Any]) -> dict[str, Any]:
    """Build an in-memory Contract A record strictly without reading sample['reference']."""
    meta = sample.get("metadata") if isinstance(sample.get("metadata"), Mapping) else {}
    sid = str(sample["sample_id"])
    vis = _visual_input_of(sample)
    cat = str(meta.get("category") or ("VS" if vis == 0 else "VD")).strip().upper()
    if cat not in {"VD", "VS"}:
        cat = "VS" if vis == 0 else "VD"
    sub = str(meta.get("subcategory") or "").strip().lower()
    set_id = str(meta.get("set_id") or "0").strip() or "0"
    pair_key = str(meta.get("pair_key") or f"{cat}-{sub or 'unknown'}-{set_id}-{sid}").strip()
    figure_key_raw = meta.get("figure_key")
    figure_key = (
        None
        if vis == 0
        else (str(figure_key_raw).strip() if figure_key_raw else f"{pair_key}-fig{vis}")
    )
    difficulty = meta.get("difficulty")
    if difficulty not in {"easy", "hard"}:
        difficulty = None
    dq_flag = meta.get("data_quality_flag")
    dq_flag = str(dq_flag).strip() if isinstance(dq_flag, str) and dq_flag.strip() else None

    status = "completed" if sample.get("status") == "completed" else "failed"
    raw_response = str(sample.get("response") or "") if status == "completed" else None
    error_val = None if status == "completed" else (str(sample.get("error") or "technical_error").strip() or "technical_error")
    model = bundle.get("model") if isinstance(bundle.get("model"), Mapping) else {}
    dataset = bundle.get("dataset") if isinstance(bundle.get("dataset"), Mapping) else {}

    rec: dict[str, Any] = {
        "run_id": str(bundle.get("run_id") or "hb-web-run"),
        "model_id": str(model.get("id") or "unknown-model"),
        "model_revision": str(model.get("revision") or "unknown-revision"),
        "dataset_revision": str(dataset.get("revision") or "unknown-dataset-revision"),
        "sample_id": sid,
        "pair_key": pair_key,
        "figure_key": figure_key,
        "set_id": set_id,
        "category": cat,
        "subcategory": sub,
        "visual_input": vis,
        "difficulty": difficulty,
        "question": str(sample.get("question") or ""),
        "image_ref": None if vis == 0 else (str(sample.get("image_ref")) if sample.get("image_ref") else None),
        "image_sha256": (
            None
            if vis == 0
            else (str(meta["image_sha256"]) if isinstance(meta.get("image_sha256"), str) and meta["image_sha256"].strip() else None)
        ),
        "data_quality_flag": dq_flag,
        "status": status,
        "error": error_val,
        "prompt": None,
        "raw_response": raw_response,
        "yes_no_probs": None,
        "runtime": {"env": "web-bridge", "gpu": None, "dtype": "unknown"},
        "elapsed_ms": 0.0,
        "mode": "baseline",
    }
    for opt_key in ("group_id", "figure_id", "question_id"):
        if isinstance(meta.get(opt_key), str) and meta[opt_key].strip():
            rec[opt_key] = meta[opt_key].strip()
    return rec


def _index_d1_by_sample(d1_rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    by_sid: dict[str, dict[str, Any]] = {}
    for row in d1_rows:
        comparisons = row.get("comparisons") or []
        verdict = row.get("verdict")
        raw_flag = row.get("invariant_flag") if "invariant_flag" in row else row.get("invariance_flag")
        status = row.get("status") or ("evaluated" if verdict in {"supported", "contradicted"} else "uncertain")
        reasons = list(row.get("reasons") or [])
        entry = {
            "pair_key": row.get("pair_key"),
            "status": status,
            "verdict": verdict,
            "invariant_flag": raw_flag,
            "reasons": reasons,
            "comparisons": comparisons,
            "finding": row.get("finding"),
        }
        for comp in comparisons:
            for sid in comp.get("sample_ids") or []:
                by_sid[str(sid)] = entry
        for sid in row.get("sample_ids") or []:
            by_sid.setdefault(str(sid), entry)
    return by_sid


def _ocr_audit_summary(ocr_row: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if ocr_row is None:
        return None
    return {
        "status": ocr_row.get("status"),
        "verdict": ocr_row.get("verdict"),
        "ocr_conflict_signal": ocr_row.get("ocr_conflict_signal"),
        "reasons": list(ocr_row.get("reasons") or []),
        "evidence_lines": list(ocr_row.get("evidence_lines") or []),
    }


def _d1_audit_summary(d1_entry: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if d1_entry is None:
        return None
    return {
        "pair_key": d1_entry.get("pair_key"),
        "status": d1_entry.get("status"),
        "verdict": d1_entry.get("verdict"),
        "invariant_flag": d1_entry.get("invariant_flag"),
        "reasons": list(d1_entry.get("reasons") or []),
        "comparisons": list(d1_entry.get("comparisons") or []),
    }


_STAGE2_ROUTED_CANDIDATES: tuple[str, ...] = (
    "routed_stage2_default.jsonl",
    "routed_stage2_P13_PA2_ocr_table.jsonl",
    "routed_stage2_P13_Esel_O_pos.jsonl",
)


def _load_stage2_routed_map(art: Path) -> tuple[str | None, dict[str, dict[str, Any]]]:
    for filename in _STAGE2_ROUTED_CANDIDATES:
        cand = art / filename
        if cand.is_file():
            return filename, _safe_load_jsonl_map(cand)
    return None, {}


def _stage2_audit_summary(routed_row: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(routed_row, Mapping):
        return None
    s2 = routed_row.get("stage2_routing")
    if not isinstance(s2, Mapping):
        return None
    return {
        "preset": s2.get("preset"),
        "action_source": s2.get("action_source"),
        "verified_decision": s2.get("verified_decision"),
        "baseline_pred": s2.get("baseline_pred"),
        "cal_score": s2.get("cal_score"),
        "risk_zone": s2.get("risk_zone"),
        "vcd_invoked": bool(s2.get("vcd_invoked")),
        "pa2_invoked": bool(s2.get("pa2_invoked")),
        "ocr_evidence_tier": s2.get("ocr_evidence_tier"),
        "guard_reason": s2.get("guard_reason"),
    }


def _verify_artifact_model_identity(
    bundle_model_id: str,
    bundle_model_revision: str,
    *,
    vcd_report: Mapping[str, Any] | None,
    mitigation_report: Mapping[str, Any] | None,
    routed_map: Mapping[str, Mapping[str, Any]],
    stage2_report: Mapping[str, Any] | None = None,
    stage2_routed_map: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    for label, report in (
        ("vcd_report.json", vcd_report),
        ("selective_mitigation", mitigation_report),
        ("stage2_mitigation_report.json", stage2_report),
    ):
        if not isinstance(report, Mapping):
            continue
        rmodel = report.get("model")
        if isinstance(rmodel, Mapping):
            rid = rmodel.get("id")
            rrev = rmodel.get("revision")
            if rid and str(rid) != bundle_model_id:
                raise ValueError(
                    f"model_id mismatch between bundle ({bundle_model_id!r}) and {label} ({rid!r})"
                )
            if rrev and bundle_model_revision != "unknown" and str(rrev) != bundle_model_revision:
                raise ValueError(
                    f"model_revision mismatch between bundle ({bundle_model_revision!r}) and {label} ({rrev!r})"
                )
    for label, r_map in (("routed artifact", routed_map), ("stage2 routed artifact", stage2_routed_map or {})):
        for row in r_map.values():
            rid = row.get("model_id")
            rrev = row.get("model_revision")
            if rid and str(rid) != bundle_model_id:
                raise ValueError(
                    f"model_id mismatch between bundle ({bundle_model_id!r}) and {label} ({rid!r})"
                )
            if rrev and bundle_model_revision != "unknown" and str(rrev) != bundle_model_revision:
                raise ValueError(
                    f"model_revision mismatch between bundle ({bundle_model_revision!r}) and {label} ({rrev!r})"
                )


def run_hallusion_detection(
    bundle: Mapping[str, Any],
    *,
    backend: str = "single_sample",
    sample_ids: Sequence[str] | None = None,
    artifacts_dir: Path | None = None,
    images_root: Path | None = None,
    ocr_backend: Any | None = None,
    enable_ocr: bool = True,
) -> dict[str, Any]:
    mode, detector_id = _normalize_backend(backend)
    samples = list(bundle.get("samples") or [])
    by_id = {str(s["sample_id"]): s for s in samples}
    selected = list(sample_ids) if sample_ids is not None else [str(s["sample_id"]) for s in samples]

    det_path = (Path(artifacts_dir) / f"detector_{mode}.jsonl") if artifacts_dir is not None else None
    has_precomputed = det_path is not None and det_path.is_file()

    model = bundle.get("model") if isinstance(bundle.get("model"), Mapping) else {}
    model_id = str(model.get("id") or "hallusionbench-detector")
    model_revision = str(model.get("revision") or "unknown")

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    missing_inference: list[str] = []

    if has_precomputed:
        art = Path(artifacts_dir)
        det_map = _safe_load_jsonl_map(det_path)
        ocr_map = _safe_load_jsonl_map(art / "ocr_results.jsonl")
        d1_rows = read_jsonl(art / "d1_results.jsonl") if (art / "d1_results.jsonl").is_file() else []
        d1_by_sid = _index_d1_by_sample(d1_rows)
        d2_map = _safe_load_jsonl_map(art / "d2_signals.jsonl")
        routed_map = _safe_load_jsonl_map(art / f"routed_hybrid_{mode}.jsonl")
        vcd_report = _safe_load_json(art / "vcd_report.json")
        mitigation_report = _safe_load_json(art / f"selective_mitigation_{mode}.json")
        stage2_report = _safe_load_json(art / "stage2_mitigation_report.json")
        stage2_routed_file, stage2_routed_map = _load_stage2_routed_map(art)
        _verify_artifact_model_identity(
            model_id,
            model_revision,
            vcd_report=vcd_report,
            mitigation_report=mitigation_report,
            routed_map=routed_map,
            stage2_report=stage2_report,
            stage2_routed_map=stage2_routed_map,
        )

        for sid in selected:
            sample = by_id.get(sid)
            if sample is None:
                continue
            if sample.get("status") != "completed" or not str(sample.get("response") or "").strip():
                if sample.get("status") != "failed":
                    missing_inference.append(sid)
                    continue
            meta = sample.get("metadata") if isinstance(sample.get("metadata"), Mapping) else {}
            vis = _visual_input_of(sample)
            det_row = det_map.get(sid)
            ocr_row = ocr_map.get(sid)
            d1_entry = d1_by_sid.get(sid)
            d2_row = d2_map.get(sid)
            routed_row = routed_map.get(sid)
            stage2_routed_row = stage2_routed_map.get(sid)

            if det_row is None:
                # Sample absent from precomputed artifact -> graceful excluded row.
                findings = _contract_findings(
                    [
                        {
                            "detector_id": detector_id,
                            "claim": "Precomputed HallusionBench detector row missing for sample.",
                            "verdict": "uncertain",
                            "evidence": f"sample_id={sid}; mode={mode}",
                        }
                    ],
                    detector_id,
                )
                audit = {
                    "detector_mode": mode,
                    "p_hallucination": None,
                    "p_language_hallucination": None,
                    "risk_band": "excluded",
                    "cause_prediction": "uncertain",
                    "degraded_mode": True,
                    "degraded_reason": "missing_precomputed_sample",
                    "v0_text_only": vis == 0,
                    "signals": {},
                    "ocr_evidence": _ocr_audit_summary(ocr_row),
                    "d1_pair": _d1_audit_summary(d1_entry),
                    "mitigation_routing": routed_row.get("routing_decision") if routed_row else None,
                    "stage2_mitigation": _stage2_audit_summary(stage2_routed_row),
                    "data_quality_flag": meta.get("data_quality_flag"),
                }
            else:
                raw_findings: list[dict[str, Any]] = []
                for f in det_row.get("findings") or []:
                    if isinstance(f, Mapping):
                        item = dict(f)
                        # Tag the primary HallusionBench probability finding with the active web detector_id.
                        if str(item.get("detector_id", "")).startswith("hb-prob-"):
                            item["detector_id"] = detector_id
                        raw_findings.append(item)
                existing_det_ids = {str(item.get("detector_id") or "") for item in raw_findings}
                if ocr_row and isinstance(ocr_row.get("finding"), Mapping):
                    ocr_fid = str(ocr_row["finding"].get("detector_id") or "")
                    if ocr_fid not in existing_det_ids:
                        raw_findings.append(dict(ocr_row["finding"]))
                        existing_det_ids.add(ocr_fid)
                if d1_entry and isinstance(d1_entry.get("finding"), Mapping):
                    d1_fid = str(d1_entry["finding"].get("detector_id") or "")
                    if d1_fid not in existing_det_ids:
                        raw_findings.append(dict(d1_entry["finding"]))
                        existing_det_ids.add(d1_fid)
                if not raw_findings:
                    raw_findings.append(
                        {
                            "detector_id": detector_id,
                            "claim": f"HallusionBench risk={det_row.get('risk_band', 'excluded')}.",
                            "verdict": det_row.get("verdict") or "uncertain",
                            "evidence": f"mode={mode}; p_hallucination={det_row.get('p_hallucination')}",
                        }
                    )
                findings = _contract_findings(raw_findings, detector_id)
                signals = dict(det_row.get("signals") or {})
                if d2_row is not None:
                    for k in ("delta_p_gray", "delta_p_swap", "delta_margin_gray", "delta_margin_swap"):
                        if k in d2_row and k not in signals:
                            signals[k] = d2_row[k]
                audit = {
                    "detector_mode": mode,
                    "p_hallucination": det_row.get("p_hallucination"),
                    "p_language_hallucination": det_row.get("p_language_hallucination"),
                    "risk_band": det_row.get("risk_band", "excluded"),
                    "cause_prediction": det_row.get("predicted_cause", "uncertain"),
                    "degraded_mode": False,
                    "degraded_reason": None,
                    "v0_text_only": vis == 0,
                    "signals": signals,
                    "ocr_evidence": _ocr_audit_summary(ocr_row),
                    "d1_pair": _d1_audit_summary(d1_entry),
                    "mitigation_routing": routed_row.get("routing_decision") if routed_row else None,
                    "stage2_mitigation": _stage2_audit_summary(stage2_routed_row),
                    "data_quality_flag": det_row.get("data_quality_flag") or meta.get("data_quality_flag"),
                }

            rows.append(
                {
                    "sample_id": sid,
                    "findings": findings,
                    "error": None,
                    "audit": audit,
                }
            )

        stage2_summary: dict[str, Any] | None = None
        if isinstance(stage2_report, Mapping):
            stage2_summary = dict(stage2_report)
            stage2_summary["active_routed_file"] = stage2_routed_file
        elif stage2_routed_file is not None:
            stage2_summary = {
                "stage": "stage2_option_a",
                "active_routed_file": stage2_routed_file,
            }

        run_summary: dict[str, Any] = {
            "detector_mode": mode,
            "degraded_mode": False,
            "vcd_report": vcd_report,
            "selective_mitigation": mitigation_report,
            "stage2_mitigation": stage2_summary,
        }
    else:
        # Degraded mode (Builder Call #3): run tier1 + d1 (+ optional OCR) without fabricating p_hallucination.
        contract_a_rows = [_bundle_sample_to_contract_a(bundle, s) for s in samples]
        # For unseen paired-binary datasets that provide pair_key + distinct image_refs without explicit
        # HallusionBench visual_input=1/2 tags, assign v=1 to the first image and v=2 to subsequent distinct
        # images within each pair_key so D1 cross-image invariance runs automatically.
        explicit_vis_pairs: set[str] = set()
        for s, rec in zip(samples, contract_a_rows):
            smeta = s.get("metadata") if isinstance(s.get("metadata"), Mapping) else {}
            if smeta.get("visual_input") is not None and str(smeta.get("visual_input")).strip() in {"0", "1", "2"}:
                explicit_vis_pairs.add(str(rec["pair_key"]))
        pair_seen_imgs: dict[str, list[str]] = {}
        for rec in contract_a_rows:
            pk = str(rec["pair_key"])
            if pk in explicit_vis_pairs or not rec.get("image_ref"):
                continue
            ref = str(rec["image_ref"])
            seen = pair_seen_imgs.setdefault(pk, [])
            if ref not in seen:
                seen.append(ref)
            idx = seen.index(ref)
            if idx >= 1:
                rec["visual_input"] = 2
                rec["figure_key"] = f"{pk}-fig{idx + 1}"
            else:
                rec["figure_key"] = f"{pk}-fig1"
        tier1_by_sid = {r["sample_id"]: analyze_record(r) for r in contract_a_rows}
        d1_rows = detect_d1(contract_a_rows)
        d1_by_sid = _index_d1_by_sample(d1_rows)

        ocr_map = {}
        active_ocr_backend = ocr_backend
        if active_ocr_backend is None and enable_ocr and images_root is not None and Path(images_root).is_dir():
            try:
                from worker.hallusion.ocr_check import OcrDependencyError, RapidOcrBackend

                active_ocr_backend = RapidOcrBackend()
            except (ImportError, OcrDependencyError):
                active_ocr_backend = None
        if active_ocr_backend is not None and images_root is not None and Path(images_root).is_dir():
            from worker.hallusion.ocr_check import OcrDependencyError, detect_ocr

            try:
                cache_dir = Path(tempfile.gettempdir()) / "vlm-hallusion-ocr-cache"
                ocr_results = detect_ocr(
                    contract_a_rows,
                    active_ocr_backend,
                    cache_dir,
                    image_root=Path(images_root),
                    align_sha_to_disk=True,
                )
                ocr_map = {r["sample_id"]: r for r in ocr_results}
            except OcrDependencyError:
                ocr_map = {}

        for sid in selected:
            sample = by_id.get(sid)
            if sample is None:
                continue
            if sample.get("status") != "completed" or not str(sample.get("response") or "").strip():
                if sample.get("status") != "failed":
                    missing_inference.append(sid)
                    continue
            meta = sample.get("metadata") if isinstance(sample.get("metadata"), Mapping) else {}
            vis = _visual_input_of(sample)
            t1 = tier1_by_sid[sid]
            d1_entry = d1_by_sid.get(sid)
            ocr_row = ocr_map.get(sid)

            raw_findings = []
            if d1_entry and isinstance(d1_entry.get("finding"), Mapping):
                raw_findings.append(dict(d1_entry["finding"]))
            if ocr_row and isinstance(ocr_row.get("finding"), Mapping):
                raw_findings.append(dict(ocr_row["finding"]))
            raw_findings.append(
                {
                    "detector_id": detector_id,
                    "claim": (
                        "Text-only v=0 HallusionBench sample preserved (degraded mode)."
                        if vis == 0
                        else "Degraded HallusionBench check (perturb/probs unavailable; p_hallucination excluded)."
                    ),
                    "verdict": "uncertain",
                    "evidence": (
                        f"degraded_reason=missing_perturb_or_probs; v0_text_only={vis == 0}; "
                        f"parsed_pred={t1['parsed_pred']}"
                    ),
                }
            )
            findings = _contract_findings(raw_findings, detector_id)
            cause_pred = (
                "technical_error"
                if t1["is_technical_error"]
                else ("format_violation" if t1["is_format_violation"] else "uncertain")
            )
            audit = {
                "detector_mode": mode,
                "p_hallucination": None,
                "p_language_hallucination": None,
                "risk_band": "excluded",
                "cause_prediction": cause_pred,
                "degraded_mode": True,
                "degraded_reason": "missing_perturb_or_probs",
                "v0_text_only": vis == 0,
                "signals": {
                    "parsed_pred": t1["parsed_pred"],
                    "d1_invariant_flag": d1_entry.get("invariant_flag") if d1_entry else None,
                    "ocr_conflict_signal": ocr_row.get("ocr_conflict_signal") if ocr_row else 0,
                },
                "ocr_evidence": _ocr_audit_summary(ocr_row),
                "d1_pair": _d1_audit_summary(d1_entry),
                "mitigation_routing": None,
                "stage2_mitigation": None,
                "data_quality_flag": t1["data_quality_flag"] or meta.get("data_quality_flag"),
            }
            rows.append(
                {
                    "sample_id": sid,
                    "findings": findings,
                    "error": None,
                    "audit": audit,
                }
            )

        run_summary = {
            "detector_mode": mode,
            "degraded_mode": True,
            "degraded_reason": "missing_perturb_or_probs",
            "vcd_report": None,
            "selective_mitigation": None,
            "stage2_mitigation": None,
        }

    return {
        "detector_id": detector_id,
        "model_id": model_id,
        "model_revision": model_revision,
        "hallusion_backend": mode,
        "rows": rows,
        "errors": errors,
        "missing_inference_sample_ids": missing_inference,
        "run_summary": run_summary,
    }


def _sanitize_relative_ref(raw_ref: str) -> list[PurePosixPath]:
    text = raw_ref.replace("\\", "/").strip()
    if not text or "\x00" in text or text.startswith("/") or _DRIVE_PREFIX_RE.match(text):
        raise ImageUnavailable("Invalid or unsafe HallusionBench image reference.")
    parts = [p for p in text.split("/") if p]
    if not parts or any(p in {".", ".."} for p in parts):
        raise ImageUnavailable("Path traversal rejected in HallusionBench image reference.")
    full = PurePosixPath(*parts)
    candidates = [full]
    if parts[0] == "hub-images" and len(parts) > 1:
        candidates.insert(0, PurePosixPath(*parts[1:]))
    prefix = ("datasets", "hallusionbench", "images")
    if tuple(parts[: len(prefix)]) == prefix and len(parts) > len(prefix):
        candidates.insert(0, PurePosixPath(*parts[len(prefix) :]))
    return candidates


def _resolve_contained_image(images_root: Path, raw_ref: str) -> Path:
    root_resolved = Path(images_root).resolve()
    if not root_resolved.is_dir():
        raise ImageUnavailable("HallusionBench images root directory does not exist.")
    for rel in _sanitize_relative_ref(raw_ref):
        candidate = root_resolved.joinpath(*rel.parts)
        if candidate.is_file():
            resolved = candidate.resolve()
            if not resolved.is_relative_to(root_resolved):
                raise ImageUnavailable("Resolved image escapes images root.")
            return resolved
        parent = candidate.parent
        if parent.is_dir():
            target_lower = candidate.name.lower()
            matches = [
                entry
                for entry in parent.iterdir()
                if entry.is_file() and entry.name.lower() == target_lower
            ]
            if len(matches) == 1:
                resolved = matches[0].resolve()
                if not resolved.is_relative_to(root_resolved):
                    raise ImageUnavailable("Resolved image escapes images root.")
                return resolved
    raise ImageUnavailable("HallusionBench sample image not found on disk.")


def read_verified_hallusion_image(
    bundle: Mapping[str, Any],
    sample_id: str,
    images_root: Path,
) -> dict[str, str]:
    sample = next((s for s in bundle.get("samples") or [] if s.get("sample_id") == sample_id), None)
    if sample is None or not sample.get("image_ref"):
        raise ImageUnavailable("Sample not found or has no image_ref.")
    path = _resolve_contained_image(images_root, str(sample["image_ref"]))
    with path.open("rb") as handle:
        data = handle.read(_MAX_IMAGE_BYTES + 1)
    if len(data) > _MAX_IMAGE_BYTES:
        raise ImageUnavailable("Image exceeds preview size limit.")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif data.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        raise ImageUnavailable("Unsupported image format.")
    return {"content_type": mime, "data": base64.b64encode(data).decode("ascii")}


def _discover_sidecar_paths(base_dir: Path) -> tuple[Path | None, Path | None]:
    manifest = base_dir / "hallusion-artifacts.json"
    artifacts_dir: Path | None = None
    images_root: Path | None = None
    if manifest.is_file():
        meta = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if isinstance(meta.get("artifacts_dir"), str) and meta["artifacts_dir"].strip():
            cand = Path(meta["artifacts_dir"])
            if not cand.is_absolute():
                cand = (base_dir / cand).resolve()
            artifacts_dir = cand
        if isinstance(meta.get("images_root"), str) and meta["images_root"].strip():
            cand_img = Path(meta["images_root"])
            if not cand_img.is_absolute():
                cand_img = (base_dir / cand_img).resolve()
            images_root = cand_img
    if images_root is None and (base_dir / "images").is_dir():
        images_root = base_dir / "images"
    elif images_root is None and (base_dir / "hub-images").is_dir():
        images_root = base_dir / "hub-images"
    return artifacts_dir, images_root


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--backend", default="single_sample", choices=("single_sample", "paired_audit"))
    parser.add_argument("--artifacts-dir", type=Path, default=None)
    parser.add_argument("--images-root", type=Path, default=None)
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--selection", type=Path, default=None)
    mode_group.add_argument("--image", default=None)
    args = parser.parse_args(argv)

    try:
        bundle = validate_run_bundle(json.loads(args.bundle.read_bytes()))
        discover_root = args.run_dir if args.run_dir is not None else args.bundle.parent
        auto_artifacts, auto_images = _discover_sidecar_paths(discover_root)
        artifacts_dir = args.artifacts_dir if args.artifacts_dir is not None else auto_artifacts
        images_root = args.images_root if args.images_root is not None else auto_images

        if args.image:
            if images_root is None:
                raise ImageUnavailable("No images_root available for HallusionBench run.")
            result: Any = read_verified_hallusion_image(bundle, args.image, images_root)
        else:
            sample_ids = json.loads(args.selection.read_bytes()) if args.selection else None
            result = run_hallusion_detection(
                bundle,
                backend=args.backend,
                sample_ids=sample_ids,
                artifacts_dir=artifacts_dir,
                images_root=images_root,
            )
        print(json.dumps(result, ensure_ascii=True, allow_nan=False))
    except ImageUnavailable:
        print("ImageUnavailable", file=sys.stderr)
        raise SystemExit(3) from None
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
