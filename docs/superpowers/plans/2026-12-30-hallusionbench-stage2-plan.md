# HallusionBench Stage 2 (Option A + U5 Risk Gate) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement the Group 2 HallusionBench Stage 2 mitigation & risk-gating system (Option A: `P08_C0_O_pos`, `P10_C1_O_pos`, `P13_Esel_O_pos` default, `P13_PA2_ocr_table` opt-in + `U5` 3-Zone Risk Gate), end-to-end `PA-2`/Selective-VCD runtime support, U5 review audit tools, and backwards-compatible Web Worker sidecar exposure strictly within Group 2's owned files.

**Architecture:** Extend `worker/hallusion/schemas.py` with dual-format `PA-2` validation, export a pure OCR evidence tier classifier in `worker/hallusion/ocr_check.py` (Vũ), implement the single-pass Stage 2 router & dev-only fitter in `worker/hallusion/mitigation_router.py` (Trung), add full-image unscaled `PA-2` prompt/runner + selective `--sample-ids-file` support in `worker/hallusion/{model_runtime,runner}.py` (Trường), extend `worker/hallusion/review_pack.py` (Vũ) for `pa2_ocr_grounded` and U5 zone summaries, and surface Stage 2 summaries through `worker/detect_hallusion.py` + `worker/hallusion/register_web_runs.py` (Trung) with zero edits outside Group 2.

**Tech Stack:** Python 3.11+ standard library (`unittest`, `argparse`, `json`, `math`, `pathlib`), RapidOCR CPU (`rapidocr-onnxruntime`, mocked in unit tests), existing HallusionBench Contract A–E & `splits_v1.json`.

**Spec:** [docs/superpowers/specs/2026-12-30-hallusionbench-stage2-design.md](../../specs/2026-12-30-hallusionbench-stage2-design.md)

## Global Constraints

- **Group 2 File Scope Only:** Modify ONLY `worker/hallusion/*`, `worker/detect_hallusion.py`, `worker/tests/test_hallusion_{core,runtime,detect}.py`, and `docs/HALLUSIONBENCH_*.md`. Zero edits to `apps/web/*`, `apps/api/*`, `shared/*`, `worker/hub_benchmark.py`, or `contracts/*`.
- **3-Member Ownership Boundaries on `feat/hallusionbench`:**
  - **Trung:** `schemas.py`, `mitigation_router.py`, `detect_hallusion.py`, `register_web_runs.py`, `test_hallusion_core.py`, `docs/HALLUSIONBENCH_WEB_CONTRACT.md`, `docs/HALLUSIONBENCH_FINAL_REPORT.md`.
  - **Trường:** `model_runtime.py`, `runner.py`, `test_hallusion_runtime.py`, `docs/HALLUSIONBENCH_QWEN3_SUMMARY.md`.
  - **Vũ:** `ocr_check.py`, `review_pack.py`, `test_hallusion_detect.py`, `docs/HALLUSIONBENCH_PHI4_DETECT_SUMMARY.md`.
- **Zero Ground-Truth Leakage:** Never pass or read `FORBIDDEN_INFERENCE_KEYS` (`gt_answer`, `reference`, `label`, etc.) in `build_pa2_ocr_grounded_prompt`, `classify_ocr_evidence_tier`, `validate_pa2_record`, `route_stage2_records`, or `detect_hallusion.py`. Fit `(b_base, b_vcd, delta, b_pa2)` strictly on `dev` (`splits_v1.json`, `49 group_id`, `overlap == 0`) excluding `data_quality_flag == "source_label_conflict"`.
- **Two Unbreakable Safety Invariants:** `178/178` `v=0` samples stay 100% Baseline (`vcd_invoked=False`, `pa2_invoked=False`, `risk_zone="GUARD_UNTOUCHED"`); `0` `subcategory == "chart"` samples are ever touched by OCR `O_pos` or `PA-2`.
- **100% Stage 1 Backwards Compatibility:** Existing Stage 1 CLI flags, `detect_ocr()` `reasons == []` behavior, `routed_hybrid_*.jsonl`, and all existing tests must keep passing unchanged.
- **No Private Artifacts in Git:** Never `git add` files under `artifacts/`, `.env`, images, `.jsonl` real runs, or OCR caches. Always `git pull --rebase origin feat/hallusionbench` before pushing; never `git push --force`.
- **CPU-Only CI Verification:** All tests (`worker/tests`, `d05/tests`, `d03.test_mmhal_jury`, `python -m worker contracts/examples/premise-demo.json`, `npm test`, `npm run build`) must pass on CPU without GPU or real `artifacts/`.

## Review Focus

1. **Legacy Kaggle `pa2_records.jsonl` missing `model_revision`/`run_id` OR carrying an unknown/mismatched `model` slug:** `validate_pa2_record` must accept valid legacy Kaggle rows whose `model` slug resolves via `models.json` to the baseline `model_id`, while rejecting unknown slugs, mismatched models, `chart`, `v=0`, or any forbidden GT key. *(Pinned in Task 1)*
2. **Upstream `finding.claim` wording drift in `ocr_check.py`:** `classify_ocr_evidence_tier` relies on `detect_ocr()`'s emitted `finding.claim` phrasing; a cross-lock test must feed real `detect_ocr()` outputs (table row pair, numeric range, comparison, positive entity match, and negative absence / Shawshank fineprint trap) directly into `classify_ocr_evidence_tier()` so any wording drift fails CI immediately. *(Pinned in Task 2)*
3. **Partial or completely omitted `vcd_records` / `pa2_records` / `perturb_records` in Stage 2:** `fit_stage2_params_on_dev` and `route_stage2_records` must degrade gracefully (`P13` → `P10` when VCD is absent; `P13_PA2_ocr_table` → `P13_Esel_O_pos` when a `pa2_record` is missing/failed; `P08` uses `b0 = 0.0` when `perturb_records` is omitted) without raising `KeyError`/`ValueError`, while rejecting non-finite `margin` (`NaN`/`Inf`). *(Pinned in Task 3)*
4. **2× upscaled `ocr-cache` distortion on small images (`min(W, H) < 400`) & empty/low-confidence OCR output in `PA-2`:** `runner.py --mode pa2` must cache unscaled full-image `(width, height, lines)` separately from `ocr_check`'s 2× cache, and `build_pa2_ocr_grounded_prompt` must still produce a valid, deterministic `Yes or No` prompt when `ocr_lines` is empty or all lines fall below `min_confidence`. *(Pinned in Task 4)*
5. **Web `detect_hallusion.py` running against Stage 1-only artifacts OR mismatched `model_id` Stage 2 files:** Must return `stage2_mitigation: None` without error when Stage 2 files are absent, and raise `ValueError` if a Stage 2 report/routed file in `artifacts_dir` belongs to a different `model_id`. *(Pinned in Task 6)*

---

## File Structure & Commit Map

| Task | Owner | Files Touched | Deliverable |
|---|---|---|---|
| **Task 0** | All (run first) | *(git rebase only)* | Sync local `feat/hallusionbench` with `origin/feat/hallusionbench` (`5ff75a6`) |
| **Task 1** | Trung | `worker/hallusion/schemas.py`, `worker/tests/test_hallusion_core.py` | `validate_pa2_record` (canonical + legacy Kaggle) |
| **Task 2** | Vũ | `worker/hallusion/ocr_check.py`, `worker/tests/test_hallusion_detect.py` | `classify_ocr_evidence_tier` + cross-lock tests |
| **Task 3** | Trung | `worker/hallusion/mitigation_router.py`, `worker/tests/test_hallusion_core.py` | Stage 2 Option A engine (`P08/P10/P13/P13+PA2`, `U5`, Dev fitter, OOF audit, CLI `--stage2`) |
| **Task 4** | Trường | `worker/hallusion/model_runtime.py`, `worker/hallusion/runner.py`, `worker/tests/test_hallusion_runtime.py` | `build_pa2_ocr_grounded_prompt`, `runner.py --mode pa2`, `--sample-ids-file` |
| **Task 5** | Vũ | `worker/hallusion/review_pack.py`, `worker/tests/test_hallusion_detect.py` | `pa2_ocr_grounded` safety check + `summarize_u5_risk_zones` CLI |
| **Task 6** | Trung | `worker/detect_hallusion.py`, `worker/hallusion/register_web_runs.py`, `worker/tests/test_hallusion_core.py` | Backwards-compatible Stage 2 Web Worker sidecar exposure |
| **Task 7** | Trung + Trường + Vũ | `docs/HALLUSIONBENCH_{WEB_CONTRACT,FINAL_REPORT,QWEN3_SUMMARY,PHI4_DETECT_SUMMARY}.md` (+ local `artifacts/` outside Git) | Generate 3-model Stage 2 artifacts locally, re-register `hb-web-*`, update docs & run full CI check |

---

### Task 0: Sync Branch with Remote Teammate Commits (`5ff75a6`)

**Files:** None (Git sync + baseline verification)

- [ ] **Step 1: Rebase local `feat/hallusionbench` onto `origin/feat/hallusionbench`**

Run: `git fetch origin feat/hallusionbench; git pull --rebase origin feat/hallusionbench; git log --oneline -n 6`
Expected: HEAD moves cleanly to `5ff75a6` (including Trường's `5fd898a`, `c61911d` and Vũ's `e0ac3be`, `5ff75a6`) with zero conflicts.

- [ ] **Step 2: Verify baseline test suite is green before editing**

Run: `python -m unittest discover -s worker/tests -v`
Expected: All existing tests PASS (`0` failures, `0` errors).

---

### Task 1: Add Dual-Format `validate_pa2_record` to `schemas.py` (Owner: Trung)

**Files:**
- Modify: `worker/hallusion/schemas.py:390-450` (add `validate_pa2_record` beside `validate_contract_a_record` / `validate_contract_d_record`)
- Test: `worker/tests/test_hallusion_core.py`

**Interfaces:**
- Consumes: `get_model_spec(slug)`, `_validate_inference_base`, `_validate_yes_no_probs`, `_assert_no_forbidden_keys`, `FORBIDDEN_INFERENCE_KEYS` in `worker/hallusion/schemas.py`.
- Produces: `validate_pa2_record(record: Mapping[str, Any], *, expected_model_id: str | None = None) -> dict[str, Any]` exported from `worker/hallusion/schemas.py`.

- [ ] **Step 1: Write failing tests in `worker/tests/test_hallusion_core.py`**

Add `TestValidatePa2Record` testing:
1. Canonical `mode="pa2_ocr_grounded"` record (full Contract A fields + `ocr_lines_count=12`, `ocr_tags=["LARGE_TITLE", "BODY"]`) passes validation.
2. Legacy Kaggle `method="pa2_ocr_grounded_prompt"` record (`sample_id`, `model="qwen3-vl-4b-instruct"`, `subcategory="table"`, `visual_input=1`, `status="completed"`, `raw_response="Yes"`, `yes_no_probs={...}`, `elapsed_ms=1200.0`, no `run_id`/`model_revision`) passes when `expected_model_id="Qwen/Qwen3-VL-4B-Instruct"`.
3. Rejects (`HallusionSchemaError`) when: `visual_input == 0`, `subcategory == "chart"`, `subcategory == "illusion"`, forbidden key `"gt_answer"` present, unknown legacy `model` slug `"unknown-model-99b"`, or legacy `model` slug resolves to a different `repo_id` than `expected_model_id` *(Review Focus #1)*.

- [ ] **Step 2: Run new tests to verify they fail**

Run: `python -m unittest worker.tests.test_hallusion_core.TestValidatePa2Record -v`
Expected: FAIL with `ImportError` (`cannot import name 'validate_pa2_record'`).

- [ ] **Step 3: Implement `validate_pa2_record` in `worker/hallusion/schemas.py`**

Signature: `validate_pa2_record(record: Mapping[str, Any], *, expected_model_id: str | None = None) -> dict[str, Any]`.
- Reject any key in `FORBIDDEN_INFERENCE_KEYS` via `_assert_no_forbidden_keys` and non-finite floats via `_assert_finite_numbers`.
- Enforce `visual_input in {1, 2}` and `str(subcategory).strip().lower() in {"ocr", "table"}` (explicitly rejecting `v=0` and `chart`).
- Branch on `"mode"`:
  - If `record.get("mode") == "pa2_ocr_grounded"`: validate via `_validate_inference_base(..., required_keys=_CONTRACT_A_REQUIRED, expected_mode="pa2_ocr_grounded")`, check optional/present `ocr_lines_count` (`int >= 0`) and `ocr_tags` (`list[str]`), and verify `data["model_id"] == expected_model_id` when `expected_model_id` is provided.
  - Else if `record.get("method") == "pa2_ocr_grounded_prompt"`: validate required legacy keys (`sample_id`, `model`, `method`, `subcategory`, `visual_input`, `status`, `error`, `raw_response`, `yes_no_probs`, `elapsed_ms`), resolve `spec = get_model_spec(data["model"])`, attach normalized `resolved_model_id` check against `expected_model_id` if given, and validate `yes_no_probs` via `_validate_yes_no_probs(..., require_raw_and_logits=False)` when non-null.
  - Otherwise raise `HallusionSchemaError`.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m unittest worker.tests.test_hallusion_core.TestValidatePa2Record -v`
Expected: All tests PASS.

- [ ] **Step 5: Commit**

Run: `git add worker/hallusion/schemas.py worker/tests/test_hallusion_core.py; git commit -m "trung(schemas): add dual-format validate_pa2_record with anti-leakage guards"`

---

### Task 2: Export Pure `classify_ocr_evidence_tier` in `ocr_check.py` (Owner: Vũ)

**Files:**
- Modify: `worker/hallusion/ocr_check.py:1040-1078` (add `classify_ocr_evidence_tier` without changing `detect_ocr()`)
- Test: `worker/tests/test_hallusion_detect.py`

**Interfaces:**
- Consumes: `OCR_DETECTOR_ID`, `ALLOWED_SUBCATEGORIES`, `detect_ocr()` output schema in `worker/hallusion/ocr_check.py`.
- Produces: `classify_ocr_evidence_tier(ocr_row: Mapping[str, Any] | None, parsed_base: str | None) -> tuple[str, str | None, dict[str, Any] | None]` exported from `worker/hallusion/ocr_check.py`. Return tiers are strictly `{"structural_positive", "entity_positive", "negative_absence", "none"}`.

- [ ] **Step 1: Write failing unit & cross-lock tests in `worker/tests/test_hallusion_detect.py`**

Add `TestClassifyOcrEvidenceTier` testing:
1. Guards return `("none", None, None)` for `ocr_row=None`, `parsed_base=None`, `subcategory="chart"`, `visual_input=0`, `status="uncertain"`, or empty `evidence_lines`.
2. **Cross-lock test directly chaining `detect_ocr()` → `classify_ocr_evidence_tier()`** *(Review Focus #2)* using a stub OCR backend on synthetic PNGs:
   - Table row pair (`truth=True` and `truth=False`) → `"structural_positive"` with exact inferred `"yes"` / `"no"`.
   - Numeric range (`truth=True` and `truth=False`) and comparison (`> / < / =`) → `"structural_positive"`.
   - Explicit entity/text found (`truth=True`, e.g. Shawshank fineprint matched) → `"entity_positive"`, `inferred="yes"`.
   - Explicit entity/text NOT found (`truth=False`, e.g. target absent from OCR lines) → `"negative_absence"`, `inferred=None` (even though `detect_ocr()` populates `evidence_lines` with all confident lines!).
3. Anti-leakage test: passing a `_StrictNoGtMapping` (raising `AssertionError` on any GT key lookup) into `classify_ocr_evidence_tier` passes cleanly.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest worker.tests.test_hallusion_detect.TestClassifyOcrEvidenceTier -v`
Expected: FAIL with `ImportError`.

- [ ] **Step 3: Implement `classify_ocr_evidence_tier` in `worker/hallusion/ocr_check.py`**

Signature:
```python
def classify_ocr_evidence_tier(
    ocr_row: Mapping[str, Any] | None,
    parsed_base: str | None,
) -> tuple[str, str | None, dict[str, Any] | None]:
```
- Never modify `detect_ocr()`'s existing `reasons == []` behavior.
- Guard invalid/out-of-scope inputs (`chart`, `v not in {1, 2}`, `status != "evaluated"`, `verdict not in {"supported", "contradicted"}`, `parsed_base not in {"yes", "no"}`, empty `evidence_lines`) → `("none", None, None)`.
- Compute `inferred = parsed_base if verdict == "supported" else ("no" if parsed_base == "yes" else "yes")`.
- Inspect `claim_lower = str((ocr_row.get("finding") or {}).get("claim") or "").lower()`:
  - If any of `("explicit entity ", "explicit target ", "explicit numeric target ")` appears in `claim_lower` → `is_struct = False` (avoids false positives on entity strings containing `"equal"` or `>`).
  - Otherwise `is_struct = ("numeric range" in claim_lower) or ("table row pair" in claim_lower) or bool(re.search(r"\s(?:>|<|==|=)\s", claim_lower))` (matches `ocr_check.py`'s emitted `" == "`, `" > "`, `" < "` comparison operators).
  - Structural match → `("structural_positive", inferred, {"ocr_verdict": verdict, "rule": "structural_numeric_table", "claim": claim[:180], "evidence_lines": list(ev)[:4]})`.
  - Non-structural with `inferred == "yes"` → `("entity_positive", "yes", {"ocr_verdict": verdict, "rule": "positive_presence", "claim": claim[:180], "evidence_lines": list(ev)[:4]})`.
  - Non-structural with `inferred == "no"` → `("negative_absence", None, None)`.

- [ ] **Step 4: Run tests to verify pass (including all existing OCR/detect tests)**

Run: `python -m unittest worker.tests.test_hallusion_detect -v`
Expected: All existing + new tests PASS.

- [ ] **Step 5: Commit**

Run: `git add worker/hallusion/ocr_check.py worker/tests/test_hallusion_detect.py; git commit -m "vu(ocr): export classify_ocr_evidence_tier with detect_ocr cross-lock tests"`

---

### Task 3: Implement Stage 2 Option A Engine & U5 Risk Gate in `mitigation_router.py` (Owner: Trung)

**Files:**
- Modify: `worker/hallusion/mitigation_router.py:1-830` (append Stage 2 constants, dev fitter, single-pass router, OOF + Test evaluator, markdown renderer, and `--stage2` CLI branch without breaking Stage 1 CLI)
- Test: `worker/tests/test_hallusion_core.py`

**Interfaces:**
- Consumes: `validate_pa2_record` (Task 1), `classify_ocr_evidence_tier` (Task 2 — import from `.ocr_check` with an identical local fallback helper so Task 3 stays non-blocking if implemented before Vũ merges Task 2), `classify_contract_a`, `load_splits_json`, `parse_yes_no`, `FORBIDDEN_INFERENCE_KEYS`.
- Produces (exported from `worker/hallusion/mitigation_router.py`):
  - `STAGE2_PRESETS = ("P08_C0_O_pos", "P10_C1_O_pos", "P13_Esel_O_pos", "P13_PA2_ocr_table")`
  - `U5_DEFAULT_GREEN_MIN = 1.5`, `U5_DEFAULT_YELLOW_MIN = 0.5`
  - `risk_zone_from_score(abs_score: float | None, *, is_guard: bool = False, is_ocr_verified: bool = False, green_min: float = 1.5, yellow_min: float = 0.5) -> str`
  - `fit_stage2_params_on_dev(baseline_records, dataset_samples, splits, *, vcd_records=None, ocr_results=None, pa2_records=None, perturb_records=None) -> dict[str, Any]`
  - `route_stage2_records(baseline_records, params, *, preset="P13_Esel_O_pos", vcd_records=None, ocr_results=None, pa2_records=None, green_min=1.5, yellow_min=0.5) -> list[dict[str, Any]]`
  - `export_selective_vcd_candidate_ids(baseline_records, params, *, ocr_results=None, splits=None, target_split="test") -> list[str]`
  - `build_stage2_mitigation_report(baseline_records, dataset_samples, splits, *, vcd_records=None, ocr_results=None, pa2_records=None, perturb_records=None, include_dev_oof=True, oof_folds=5, green_min=1.5, yellow_min=0.5) -> dict[str, Any]`
  - `render_stage2_mitigation_markdown(report: Mapping[str, Any]) -> str`

- [ ] **Step 1: Write failing tests in `worker/tests/test_hallusion_core.py`**

Add `TestStage2OptionARouter` covering:
1. **Priority order & invariants across all 4 presets:** `v=0` always stays `guard_passthrough` + `GUARD_UNTOUCHED` + `vcd_invoked=False` + `pa2_invoked=False`; `chart` never triggers OCR or `PA-2`; `technical_error` and `format_violation` stay `guard_passthrough` + `RED_NEEDS_REVIEW`.
2. **Shawshank trap behavior (`P13_Esel_O_pos` vs `P13_PA2_ocr_table`):** On an `ocr` sample where `classify_ocr_evidence_tier` returns `"entity_positive"` (`inferred="yes"`) and `pa2_record` has negative calibrated margin (`sc < 0`), `P13_Esel_O_pos` takes `ocr_u4_positive_evidence` (`yes`) whereas `P13_PA2_ocr_table` takes `pa2_ocr_grounded_prompt` (`no`); on `"structural_positive"` table sample, both stay `GREEN_VERIFIED` (`ocr_u4_structural` / `ocr_u4_positive_evidence`).
3. **Raw response preservation & Stage 1 alignment (Builder Call #3):** Routed records keep `baseline_raw_response`, update `raw_response` to `"Yes"|"No"` for `verified_decision`, clear `yes_no_probs = None` when decision flipped/overridden, and populate both `stage2_routing` and backwards-compatible `routing_decision` (`selected_source in {"baseline", "vcd", "ocr_override", "pa2_ocr_grounded"}`).
4. **Zero GT & Test leakage:** Mutating all `test` split GT labels leaves `fit_stage2_params_on_dev()` outputs (`b0`, `b_base`, `b_vcd`, `delta`, `b_pa2`) 100% identical; passing `_StrictNoGtMapping` into `route_stage2_records()` succeeds; `source_label_conflict` samples are excluded from `dev` fitting.
5. **Graceful degradation on missing/partial/NaN inputs** *(Review Focus #3)*:
   - `vcd_records=None` → `b_vcd=0.0, delta=0.0`, `P13_Esel_O_pos` degrades cleanly to `P10_C1_O_pos` (`vcd_invoked=False`).
   - Missing/failed `pa2_record` on an `"entity_positive"` sample under `P13_PA2_ocr_table` → falls back to `ocr_u4_positive_evidence` (`GREEN_VERIFIED`).
   - `perturb_records=None` → `b0=0.0`.
   - Non-finite `margin` (`float("nan")`) → `degraded_passthrough` + `RED_NEEDS_REVIEW`.
6. **Custom `U5` thresholds & Selective VCD ID export:** Verify `green_min`/`yellow_min` overrides and `export_selective_vcd_candidate_ids` excludes `v=0`, `O_pos`-resolved rows, and `|m_cal| > delta` rows.
7. **CLI `--stage2` end-to-end test** (without `--detector`, with optional `--vcd`/`--pa2`/`--export-selective-vcd-ids`) + verify existing Stage 1 CLI tests still pass untouched.

- [ ] **Step 2: Run new tests to verify they fail**

Run: `python -m unittest worker.tests.test_hallusion_core.TestStage2OptionARouter -v`
Expected: FAIL with `ImportError`.

- [ ] **Step 3: Implement Stage 2 Option A engine in `worker/hallusion/mitigation_router.py`**

Implement the exported functions matching the exact algorithms in Spec Section 4.1–4.5:
- Bias grid `BIAS_GRID = tuple(round(-2.5 + 0.25 * i, 2) for i in range(25))`, delta grid `DELTA_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)`.
- `fit_stage2_params_on_dev`: fit `b0 = max(0.0, median(gray_margin_dev))`, `b_base`, `b_vcd`, `delta` (evaluating full `P13_Esel_O_pos` on `dev` maximizing `clean_qAcc`, tie-break smallest `delta`, then highest `clean_aAcc`), and `b_pa2` on `dev` `ocr`/`table` rows (excluding `source_label_conflict`).
- `route_stage2_records`: strict 5-tier priority flow (Guard → OCR/PA-2 with `P13_PA2_ocr_table` fallback to `O_pos` → missing margin guard → `P08` zero-label → `C1`/`Esel` → `U5` risk zone); validate partial `vcd_records` (`set <= base_ids`) and `pa2_records` via `validate_pa2_record(..., expected_model_id=...)`.
- `build_stage2_mitigation_report`: compute Frozen Test metrics (`aAcc`, `fAcc`, `qAcc`, `clean_qAcc`, `bal_acc`, `mcc`, `fixed`, `broken`, `net`, exact two-sided `mcnemar_p`, `vcd_invoked_count`, `pa2_invoked_count`, `extra_gpu_ms`, `risk_zones_test_visual`) + optional 5-fold deterministic group OOF on `dev` merged with Test (`full_honest_1129`).
- Extend `main()` with `--stage2` flag: keep Stage 1 flags unchanged when `--stage2` is omitted; when `--stage2` is set, make `--vcd`, `--detector`, `--ocr`, `--pa2`, `--perturb` optional and support `--preset`, `--routed-out`, `--export-selective-vcd-ids`, `--u5-green-min`, `--u5-yellow-min`.

- [ ] **Step 4: Run core tests to verify pass**

Run: `python -m unittest worker.tests.test_hallusion_core -v`
Expected: All Stage 1 + Stage 2 core tests PASS.

- [ ] **Step 5: Commit**

Run: `git add worker/hallusion/mitigation_router.py worker/tests/test_hallusion_core.py; git commit -m "trung(router): implement Stage 2 Option A presets, Dev fitter, and U5 risk gate"`

---

### Task 4: Add `PA-2` Prompt Builder, `--mode pa2`, and `--sample-ids-file` (Owner: Trường)

**Files:**
- Modify: `worker/hallusion/model_runtime.py` (add `build_pa2_ocr_grounded_prompt`)
- Modify: `worker/hallusion/runner.py` (add unscaled `pa2_ocr_cache`, `--mode pa2`, `--sample-ids-file`, partial-total `audit_outputs` support)
- Test: `worker/tests/test_hallusion_runtime.py`

**Interfaces:**
- Consumes: `validate_pa2_record` (Task 1), `RapidOcrBackend` / `OcrLine` from `worker/hallusion/ocr_check.py`, `HallusionModelRuntime.generate_yesno()`.
- Produces:
  - `build_pa2_ocr_grounded_prompt(question: str, ocr_lines: Sequence[Mapping[str, Any] | Any], image_size: tuple[int, int], *, max_lines: int = 20, min_confidence: float = 0.55) -> tuple[str, list[str], int]` in `worker/hallusion/model_runtime.py` (returns `(prompt_text, ocr_tags, ocr_lines_count)`).
  - `runner.py run --mode pa2 --ocr-cache-dir <dir>` and `runner.py run --sample-ids-file <path>` (accepts JSON array or newline-delimited text).

- [ ] **Step 1: Write failing tests in `worker/tests/test_hallusion_runtime.py`**

Add `TestPa2PromptAndSelectiveRunner` covering:
1. `build_pa2_ocr_grounded_prompt`: normalizes raw pixel bboxes against `(W, H)` without 2× inflation, filters `conf < 0.55` (keeping `conf=0.61`), tags `[LARGE_TITLE]` (`h_rel >= 0.08`), `[BODY]` (`0.03 <= h_rel < 0.08`), `[SMALL_FINEPRINT]` (`h_rel < 0.03`), sorts descending by `(area_rel, h_rel, conf)`, caps at `max_lines=20`, ends with `Answer with Yes or No only.`, and handles empty/all-low-conf `ocr_lines` cleanly *(Review Focus #4)*.
2. `runner.py --mode pa2` with fake runtime & fake OCR backend on a small synthetic dataset (containing `v=0`, `VS/chart`, `VS/table`, `VD/ocr`, `VD/illusion`, and a small `200×150` PNG):
   - Runs **ONLY** on `v in {1, 2}` and `subcategory in {"ocr", "table"}` (`0` `v=0`, `0` `chart`, `0` `illusion`).
   - Emits records passing `validate_pa2_record(..., expected_model_id=...)` with `mode="pa2_ocr_grounded"`, `0` forbidden GT keys.
   - Writes unscaled `pa2_ocr_cache/<sha256>.json` containing original `{"width": 200, "height": 150, "lines": [...]}` so `SMALL_FINEPRINT` bbox height is NOT doubled *(Review Focus #4)*.
   - Supports `--resume` without duplicating records.
3. `--sample-ids-file` (both JSON list format and plain newline text format): intersects with `--split`, applies before `--offset`/`--limit`, supports `--resume`, and updates `expected_total` in `summary` / `audit_outputs` when partial VCD is audited.

- [ ] **Step 2: Run new tests to verify they fail**

Run: `python -m unittest worker.tests.test_hallusion_runtime.TestPa2PromptAndSelectiveRunner -v`
Expected: FAIL with `ImportError` / unsupported `--mode pa2`.

- [ ] **Step 3: Implement `build_pa2_ocr_grounded_prompt` in `model_runtime.py` and `--mode pa2` + `--sample-ids-file` in `runner.py`**

- In `worker/hallusion/model_runtime.py`: implement `build_pa2_ocr_grounded_prompt` returning `(prompt_text, tags, kept_count)` using the exact Kaggle PA-2 header (`"Detected text in the image (sorted by visual size/prominence; LARGE_TITLE is main text, SMALL_FINEPRINT is tiny credit/background text):"`), bullet format `- [{TAG}] "{text}" (bbox=[x1, y1, x2, y2], conf={conf:.2f})`, fallback note when 0 lines pass threshold (`"- (no confident text detected)"`), and suffix `"Use BOTH the image visual layout and the detected text above to answer accurately.\nQuestion: {question}\nAnswer with Yes or No only."`.
- In `worker/hallusion/runner.py`:
  - Add `_load_sample_ids_file(path: Path) -> set[str]` (auto-detect JSON list vs newline text).
  - Add `_extract_pa2_ocr_lines(image_path: Path, backend: Any, cache_dir: Path) -> tuple[list[dict[str, Any]], tuple[int, int]]` storing unscaled `(W, H, lines)` in `cache_dir/<sha256>.json`.
  - Add `"pa2"` to `--mode` choices (and `"pa2_ocr_grounded": validate_pa2_record` to `_MODE_VALIDATORS`), filtering samples strictly to `visual_input in {1, 2}` and `subcategory in {"ocr", "table"}`.
  - Wire `--sample-ids-file` and `--ocr-cache-dir` in `_build_parser()` and `run_inference()`, intersecting before `--offset`/`--limit`, and allow optional `expected_vcd` override / partial mode in `audit_outputs()`.

- [ ] **Step 4: Run runtime tests to verify pass**

Run: `python -m unittest worker.tests.test_hallusion_runtime -v`
Expected: All existing + new runtime tests PASS.

- [ ] **Step 5: Commit**

Run: `git add worker/hallusion/model_runtime.py worker/hallusion/runner.py worker/tests/test_hallusion_runtime.py; git commit -m "truong(runtime): add PA-2 OCR-grounded prompt mode and selective sample-ids runner"`

---

### Task 5: Extend `review_pack.py` for Stage 2 Actions & `U5` Risk-Zone Audit (Owner: Vũ)

**Files:**
- Modify: `worker/hallusion/review_pack.py` (update `VALID_MITIGATION_ACTIONS` & safety checks + add `summarize_u5_risk_zones` & `summarize-u5-risk-zones` CLI subcommand)
- Test: `worker/tests/test_hallusion_detect.py`

**Interfaces:**
- Consumes: `routed_stage2_*.jsonl` records (`stage2_routing.risk_zone`, `stage2_routing.verified_decision`, `visual_input`, `subcategory`, `data_quality_flag`) produced by Task 3.
- Produces:
  - `summarize_u5_risk_zones(routed_records: Sequence[Mapping[str, Any]], *, eval_map: Mapping[str, Any] | None = None, splits: SplitAssignment | None = None) -> dict[str, Any]` exported from `worker/hallusion/review_pack.py`.
  - CLI subcommand `python -m worker.hallusion.review_pack summarize-u5-risk-zones --routed <jsonl> --output-dir <dir> [--dataset <HallusionBench.json> --splits <splits_v1.json>]`.

- [ ] **Step 1: Write failing tests in `worker/tests/test_hallusion_detect.py`**

Add `TestStage2ReviewPackU5` covering:
1. `summarize_mitigation_checks`: accepts `"pa2_ocr_grounded"` in manual check CSVs, increments `v0_violations` if `"pa2_ocr_grounded"` appears on `v=0`, and increments `chart_ocr_action_violations` if `"pa2_ocr_grounded"` appears on `subcategory == "chart"`.
2. `summarize_u5_risk_zones` without `eval_map` (detection-only / 0% GT): counts all 5 zones (`GREEN_VERIFIED`, `GREEN_AUTO_ACCEPT`, `YELLOW_MITIGATE`, `RED_NEEDS_REVIEW`, `GUARD_UNTOUCHED`), asserts `v0_non_guard_violations == 0` and `chart_ocr_or_pa2_violations == 0`, returns `accuracy = None`.
3. `summarize_u5_risk_zones` with `eval_map` + `splits` (eval-only): computes per-zone visual accuracy on `dev` / `test` / `overall` (excluding `source_label_conflict`) and checks monotonicity indicator `is_monotonic_green_ge_yellow_ge_red`.
4. CLI `summarize-u5-risk-zones` writes `u5_risk_zone_summary.json` and `u5_risk_zone_summary.md` cleanly.

- [ ] **Step 2: Run new tests to verify they fail**

Run: `python -m unittest worker.tests.test_hallusion_detect.TestStage2ReviewPackU5 -v`
Expected: FAIL with `ImportError` / invalid action `"pa2_ocr_grounded"`.

- [ ] **Step 3: Implement `pa2_ocr_grounded` support & `summarize_u5_risk_zones` in `worker/hallusion/review_pack.py`**

- Add `"pa2_ocr_grounded"` to `VALID_MITIGATION_ACTIONS` and include `"pa2_ocr_grounded"` in the `chart_ocr_action_violations` check (while `v0_violations` already checks `!= "baseline"`).
- Implement `summarize_u5_risk_zones(...)` and Markdown renderer + `summarize-u5-risk-zones` CLI subcommand using `atomic_write_json` / `atomic_write_text` and `guard_distinct_paths`.

- [ ] **Step 4: Run detect/review tests to verify pass**

Run: `python -m unittest worker.tests.test_hallusion_detect -v`
Expected: All existing + new tests PASS.

- [ ] **Step 5: Commit**

Run: `git add worker/hallusion/review_pack.py worker/tests/test_hallusion_detect.py; git commit -m "vu(review): support pa2_ocr_grounded guard checks and U5 risk-zone summary CLI"`

---

### Task 6: Surface Stage 2 Sidecars in `detect_hallusion.py` & `register_web_runs.py` (Owner: Trung)

**Files:**
- Modify: `worker/detect_hallusion.py:225-395` (auto-discover optional `stage2_mitigation_report.json` + `routed_stage2_*.jsonl` in `artifacts_dir`, verify `model_id` match, attach `audit["stage2_mitigation"]` and `run_summary["stage2_mitigation"]`)
- Modify: `worker/hallusion/register_web_runs.py:100-130` (record optional `stage2_artifacts` presence map in `hallusion-artifacts.json` without changing `run-bundle.json`)
- Test: `worker/tests/test_hallusion_core.py`

**Interfaces:**
- Consumes: `stage2_mitigation_report.json` and `routed_stage2_{default,P13_PA2_ocr_table,P13_Esel_O_pos}.jsonl` produced by Task 3.
- Produces: Optional `audit["stage2_mitigation"]` (per sample) and `run_summary["stage2_mitigation"]` (per run) in `run_hallusion_detection()` output; optional `stage2_artifacts` metadata in `hallusion-artifacts.json`.

- [ ] **Step 1: Write failing tests in `worker/tests/test_hallusion_core.py`**

Add `TestStage2WebBridge` covering:
1. When `artifacts_dir` contains Stage 1 files + `stage2_mitigation_report.json` + `routed_stage2_P13_PA2_ocr_table.jsonl`: `run_hallusion_detection()` populates `run_summary["stage2_mitigation"]` AND `row["audit"]["stage2_mitigation"]` (`preset`, `action_source`, `verified_decision`, `cal_score`, `risk_zone`, `vcd_invoked`, `pa2_invoked`), while keeping `findings[]` strictly 4-key Run Bundle compliant and keeping Stage 1 `audit["mitigation_routing"]` intact.
2. When `artifacts_dir` has Stage 1 files only (no Stage 2 files) OR runs in degraded mode *(Review Focus #5)*: returns `stage2_mitigation: None` in both `audit` and `run_summary` with zero errors.
3. When `stage2_mitigation_report.json` or `routed_stage2_*.jsonl` has a mismatched `model_id` *(Review Focus #5)*: raises `ValueError`.
4. `register_hallusion_web_run()` writes `stage2_artifacts` presence flags into `hallusion-artifacts.json` and produces a `run-bundle.json` that still passes `validate_run_bundle()`.

- [ ] **Step 2: Run new tests to verify they fail**

Run: `python -m unittest worker.tests.test_hallusion_core.TestStage2WebBridge -v`
Expected: FAIL (`KeyError: 'stage2_mitigation'` or `AssertionError`).

- [ ] **Step 3: Implement Stage 2 sidecar discovery in `worker/detect_hallusion.py` and `worker/hallusion/register_web_runs.py`**

- In `worker/detect_hallusion.py`:
  - Add helper `_load_stage2_routed_map(art: Path) -> tuple[str | None, dict[str, dict[str, Any]]]` checking priority order: `routed_stage2_default.jsonl`, `routed_stage2_P13_PA2_ocr_table.jsonl`, `routed_stage2_P13_Esel_O_pos.jsonl`.
  - Load optional `stage2_report = _safe_load_json(art / "stage2_mitigation_report.json")`.
  - Extend `_verify_artifact_model_identity` to check `stage2_report` and `stage2_routed_map` `model_id` against `bundle_model_id` (raise `ValueError` on mismatch).
  - Attach `stage2_mitigation` to each sample's `audit` and to `run_summary` (and `None` in degraded mode).
- In `worker/hallusion/register_web_runs.py`:
  - Add `stage2_artifacts` dict to `hallusion-artifacts.json` listing booleans for `stage2_mitigation_report.json`, `routed_stage2_P13_Esel_O_pos.jsonl`, `routed_stage2_P13_PA2_ocr_table.jsonl`, and `pa2_records.jsonl` in `src_dir`.

- [ ] **Step 4: Run core + web bridge tests to verify pass**

Run: `python -m unittest worker.tests.test_hallusion_core -v`
Expected: All tests PASS.

- [ ] **Step 5: Commit**

Run: `git add worker/detect_hallusion.py worker/hallusion/register_web_runs.py worker/tests/test_hallusion_core.py; git commit -m "trung(web-bridge): surface optional Stage 2 mitigation and U5 risk zones in detect_hallusion"`

---

### Task 7: Materialize Real 3-Model Stage 2 Artifacts (Local), Update Docs & Full CI Verification (Owners: Trung + Trường + Vũ)

**Files:**
- Modify (Trung): `docs/HALLUSIONBENCH_WEB_CONTRACT.md`, `docs/HALLUSIONBENCH_FINAL_REPORT.md`
- Modify (Trường): `docs/HALLUSIONBENCH_QWEN3_SUMMARY.md`
- Modify (Vũ): `docs/HALLUSIONBENCH_PHI4_DETECT_SUMMARY.md`
- Local-only (NOT in Git): `artifacts/hallusion/<model>/{stage2_mitigation_report.{json,md},routed_stage2_P13_Esel_O_pos.jsonl,routed_stage2_P13_PA2_ocr_table.jsonl}` and `artifacts/runs/hb-web-{smolvlm2,qwen3,phi4}/`

- [ ] **Step 1: Run `--stage2` on all 3 real models (reusing verified Kaggle `pa2_records.jsonl`, 0 GPU required)**

Run for each `<slug>` in `{smolvlm2-2.2b-instruct, qwen3-vl-4b-instruct, phi4-multimodal-instruct}`:
```powershell
python -m worker.hallusion.mitigation_router --stage2 `
  --baseline artifacts/hallusion/<slug>/baseline_records.jsonl `
  --vcd artifacts/hallusion/<slug>/vcd_records.jsonl `
  --ocr artifacts/hallusion/<slug>/ocr_results.jsonl `
  --perturb artifacts/hallusion/<slug>/perturb_records.jsonl `
  --pa2 artifacts/hallusion/stage2_kaggle_eval/<slug>/outputs/<slug>/pa2_records.jsonl `
  --dataset artifacts/datasets/hallusionbench/HallusionBench.json `
  --splits artifacts/hallusion/splits_v1.json `
  --output-json artifacts/hallusion/<slug>/stage2_mitigation_report.json `
  --output-md artifacts/hallusion/<slug>/stage2_mitigation_report.md `
  --preset P13_PA2_ocr_table `
  --routed-out artifacts/hallusion/<slug>/routed_stage2_P13_PA2_ocr_table.jsonl
```
(Also materialize `routed_stage2_P13_Esel_O_pos.jsonl` with `--preset P13_Esel_O_pos`.)
Expected: Reproduces Frozen Test Macro `P13_Esel_O_pos = 31.65%` (`+4.94 pp`) and `P13_PA2_ocr_table = 32.07%` (`+5.36 pp`), `178/178` `v=0` untouched, `0` `chart` touched, and monotonic `U5` risk zones across all 3 models.

- [ ] **Step 2: Run Vũ's `summarize-u5-risk-zones` and Trung's `register_web_runs.py --all` locally**

Run:
- `python -m worker.hallusion.review_pack summarize-u5-risk-zones --routed artifacts/hallusion/<slug>/routed_stage2_P13_PA2_ocr_table.jsonl --dataset artifacts/datasets/hallusionbench/HallusionBench.json --splits artifacts/hallusion/splits_v1.json --output-dir artifacts/hallusion/<slug>/u5_audit`
- `python -m worker.hallusion.register_web_runs --all`
Expected: All 3 `artifacts/runs/hb-web-{smolvlm2,qwen3,phi4}/hallusion-artifacts.json` updated with `stage2_artifacts` flags; `detect_hallusion.py` returns live `stage2_mitigation` payloads on all 3 runs.

- [ ] **Step 3: Update documentation by file ownership**

- **Trung:** Update `docs/HALLUSIONBENCH_WEB_CONTRACT.md` (document `audit.stage2_mitigation` and `run_summary.stage2_mitigation` schema for Frontend handoff) and `docs/HALLUSIONBENCH_FINAL_REPORT.md` (add Stage 2 Option A 4-preset ablation table, 5 falsified Stage 2B studies, 2B–4B Same-Answer Collapse ceiling, `U5` 3-Zone Risk Gate accuracy, and Stage 3 product roadmap options).
- **Trường:** Correct Stage 1 vs Stage 2A `P13` label and add verified `P13` + `P13+PA2` results in `docs/HALLUSIONBENCH_QWEN3_SUMMARY.md`.
- **Vũ:** Append Stage 2 `P13` / `P13+PA2` + `U5` risk-zone precision audit in `docs/HALLUSIONBENCH_PHI4_DETECT_SUMMARY.md`.

- [ ] **Step 4: Run full repo verification suite & verify Git cleanliness**

Run:
1. `python -m unittest discover -s worker/tests -v`
2. `python -m unittest discover -s d05/tests -v`
3. `python -m unittest d03.test_mmhal_jury -v`
4. `python -m worker contracts/examples/premise-demo.json`
5. `npm test`
6. `npm run build`
7. `git status -s`

Expected: All 6 test/build checks PASS (`0` failures); `git status -s` shows **zero** tracked changes in `artifacts/`, `apps/`, `shared/`, `contracts/`, or `worker/hub_benchmark.py`.

- [ ] **Step 5: Commit docs per owner & verify rebase before push**

Each owner stages only their own docs (`git add docs/HALLUSIONBENCH_*.md`), commits cleanly, runs `git pull --rebase origin feat/hallusionbench`, and pushes without `--force`.
