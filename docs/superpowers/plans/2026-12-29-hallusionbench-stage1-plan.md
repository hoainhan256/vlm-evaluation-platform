# HallusionBench Stage 1 (Core Selective Mitigation + Web Repo Bridge) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a verified, model-agnostic HallusionBench Stage 1 core upgrade — adding Dev-calibrated Selective VCD + OCR-Override routing (`mitigation_router.py`), a Web backend/worker bridge (`worker/detect_hallusion.py` + `apps/api/` + `shared/tasks.mjs`) that serves all 3 models without touching Frontend (`apps/web/`) or breaking MMHal `Tri-Jury v1`, plus a v1 Final Report and structured Stage 2–3 research gate for Trường and Vũ.

**Architecture:** Sync `feat/hallusionbench` with `origin/main`, keep all HallusionBench detection/mitigation state in dedicated sidecars (`d04-hallusion-detect-{single,paired}-v1.json`) and `metadata.hallusion_audit`, bypass `checkReferences()` for `isHallusionBench(run)` to preserve strict anti-leakage, and auto-discover disk-registered `artifacts/runs/hb-web-*` bundles in `pilot.js`/`app.js` so `STORAGE_MODE=fixture` and `mongo` both serve live multi-model HallusionBench runs.

**Tech Stack:** Python 3.11+ standard library (`unittest`, `json`, `csv`, `pathlib`), existing `worker.hallusion` modules, Node.js ESM (`apps/api`, `shared/tasks.mjs`, `node --test`).

**Spec:** `docs/superpowers/specs/2026-12-29-hallusionbench-core-evolution-design.md`

## Global Constraints

- **No Frontend edits:** Never modify any file under `apps/web/`.
- **Team file ownership:** Trung owns all Stage 1 files (`worker/hallusion/mitigation_router.py`, `worker/hallusion/register_web_runs.py`, `worker/detect_hallusion.py`, `worker/tests/test_hallusion_core.py`, `worker/tests/test_hallusion_web_bridge.py`, `shared/tasks.mjs`, `apps/api/src/{pilot-detect,pilot,app}.js`, `apps/api/test/tasks.test.js`, `docs/*`). Do NOT modify Trường's (`runner.py`, `model_runtime.py`, `vcd.py`, `perturb.py`, `probs.py`) or Vũ's (`tier1.py`, `d1_invariance.py`, `d2_sensitivity.py`, `auroc.py`, `ocr_check.py`, `prob_detector.py`, `review_pack.py`) files.
- **Anti-leakage:** Never pass `gt_answer`/`reference` into `mitigation_router` selection, `worker/detect_hallusion.py`, or `checkReferences()` on HallusionBench runs.
- **Dev-only calibration:** Threshold `τ` and subcategory policies are fitted strictly on `split == "dev"` (`49 group_id`, `vcd_call_rate_dev <= 0.60`), then evaluated once frozen on `split == "test"` (`118 group_id`, `overlap == 0`).
- **Scope & integrity:** Preserve 178/178 `v=0` samples untouched (`vcd_invoked = False`, no OCR), exclude `chart` from OCR, separate `technical_error`/`format_violation`/`source_label_conflict` (Kuroshio), keep `findings[]` strictly to 4 keys (`detector_id`, `claim`, `verdict`, `evidence`), never break MMHal `Tri-Jury v1`, and never commit `artifacts/`, real images, `.jsonl` outputs, OCR caches, weights, or `.env`.

## Review Focus

- **Fresh Hub/Web HallusionBench run missing `perturb`/`yes_no_probs`/`prob_model`:** `worker/detect_hallusion.py` must NOT crash or invent a heuristic probability; it must run degraded `tier1 + d1 + ocr_check` and return `p_hallucination: null`, `risk_band: "excluded"`, `degraded_reason: "missing_perturb_or_probs"` with valid 4-key `findings[]` (pinned in Task 4).
- **Path traversal or missing image on `/api/runs/hb-web-*/samples/:sampleId/image`:** Any `image_ref` escaping `artifacts/runs/<runId>/images/` (via `..` or symlink) or missing on disk must return `404` / `ImageUnavailable`, never leak host files (pinned in Task 4 & Task 5).
- **MMHal sidecar & route coexistence on `origin/main`:** Adding `isHallusionBench(run)` and `hb-web-*` discovery must leave `isMMHal(run)`, `d04-mmhal-tri-jury*.json`, `metadata.mmhal_audit`, and all existing `apps/api/test/tasks.test.js` assertions 100% unchanged (pinned in Task 5).
- **OCR override probability & `v=0` invariants in `mitigation_router.py`:** Flipping Yes↔No via `ocr_override` must clear `yes_no_probs = None` on the routed record (without mutating the raw baseline JSONL), never touch `v=0` or `chart` samples, and produce bit-identical routing decisions when `gt_answer` is deleted/inverted (pinned in Task 2).
- **No-candidate `τ` edge case on small Dev splits:** If no `τ ∈ {0.10..0.90}` satisfies `vcd_call_rate_dev <= 0.60` (e.g., all Dev samples have `p_hallucination == 1.0`), `select_tau_on_dev()` must fall back deterministically to `τ = 1.0` (`vcd_call_rate_dev = 0.0`, i.e., Baseline) with `budget_fallback_applied = True` instead of raising `ValueError` (pinned in Task 2).

---

### Task 1: Sync `origin/main` & Freeze 210-Case Gold Scoring Artifacts (Owner: Trung)

**Files:**
- Modify: Git branch `feat/hallusionbench` (merge `origin/main`, commit clean repo state)
- Generate (outside Git): `artifacts/hallusion/review/score_{smolvlm2,qwen3,phi4}/review_score.json`, `review_examples.{json,md}`

**Interfaces:**
- Consumes: `origin/main` (`6f9bc3f`), `worker/hallusion/review_pack.py` (`score` CLI), `artifacts/hallusion/review/manual_review_70_{smolvlm2,qwen3,phi4}_gold.csv`
- Produces: Synced `feat/hallusionbench` branch containing `Tri-Jury v1` + verified Gold score JSONs/examples outside Git

- [ ] **Step 1: Move root untracked scratch files into `artifacts/` so Git stays clean**

Move `manual_review_70_phi4_trung.csv` (duplicate already in `artifacts/hallusion/review/`), `vu_review_for_trung.zip`, and `Báo cáo MMHal-Bench (2).pdf` into `artifacts/hallusion/review/archive/` and `artifacts/reports/archive/`.

- [ ] **Step 2: Merge `origin/main` into `feat/hallusionbench` and verify baseline tests pass**

Run:
```powershell
git merge origin/main --no-edit
python -m unittest discover -s worker/tests -v
python -m unittest d03.test_mmhal_jury -v
npm test
```
Expected: Merge completes with 0 conflicts in `worker/hallusion/`; all Python and Node tests PASS.

- [ ] **Step 3: Run `review_pack score` for all 3 models (single_sample & paired_audit) into `artifacts/hallusion/review/score_<model>/`**

Run:
```powershell
python -m worker.hallusion.review_pack score --gold artifacts/hallusion/review/manual_review_70_smolvlm2_gold.csv --predictions artifacts/hallusion/smolvlm2-2.2b-instruct/detector_paired_audit.jsonl --output-dir artifacts/hallusion/review/score_smolvlm2_paired
python -m worker.hallusion.review_pack score --gold artifacts/hallusion/review/manual_review_70_qwen3_gold.csv --predictions artifacts/hallusion/qwen3-vl-4b-instruct/detector_paired_audit.jsonl --output-dir artifacts/hallusion/review/score_qwen3_paired
python -m worker.hallusion.review_pack score --gold artifacts/hallusion/review/manual_review_70_phi4_gold.csv --predictions artifacts/hallusion/phi4-multimodal-instruct/detector_paired_audit.jsonl --output-dir artifacts/hallusion/review/score_phi4_paired
```
*(Repeat for `detector_single_sample.jsonl` into `score_<model>_single`.)*
Expected: 6 directories each containing `review_score.json`, `review_examples.json`, `review_examples.md`.

- [ ] **Step 4: Commit `docs/HALLUSIONBENCH_SMOLVLM2_SUMMARY.md` and the Spec/Plan docs**

```powershell
git add docs/HALLUSIONBENCH_SMOLVLM2_SUMMARY.md docs/superpowers/specs/2026-12-29-hallusionbench-core-evolution-design.md docs/superpowers/plans/2026-12-29-hallusionbench-stage1-plan.md
git commit -m "trung(docs): add SmolVLM2 summary, Stage 1-3 design spec, and Stage 1 implementation plan"
```

---

### Task 2: Build `worker/hallusion/mitigation_router.py` (Owner: Trung)

**Files:**
- Create: `worker/hallusion/mitigation_router.py`
- Modify: `worker/hallusion/__init__.py` (export public router symbols)
- Test: `worker/tests/test_hallusion_core.py` (add `TestMitigationRouter`)

**Interfaces:**
- Consumes: `worker.hallusion.schemas` (`read_jsonl`, `write_jsonl`, `atomic_write_json`, `atomic_write_text`, `guard_distinct_paths`, `assert_no_ground_truth_leakage`), `worker.hallusion.splits` (`load_splits_json`), `worker.hallusion.decision_tree` (`evaluate_hallusionbench_causes`), `worker.hallusion.vcd_report` (`build_vcd_comparison_report`), `worker.hallusion.fixtures` (`build_fixture_*`)
- Produces:
  - `TAU_GRID: tuple[float, ...] = tuple(round(0.10 + 0.05 * i, 2) for i in range(17))`
  - `PARETO_BUDGETS: tuple[float, ...] = (0.25, 0.40, 0.50, 0.60, 1.00)`
  - `select_tau_on_dev(baseline_records, vcd_records, detector_predictions, dataset_samples, splits, *, max_vcd_call_rate: float = 0.60) -> dict[str, Any]`
  - `route_records(baseline_records, vcd_records, detector_predictions, ocr_results, *, policy: str, tau: float | None = None, allowed_subcategories: set[str] | None = None, ocr_mode: str = "override", ocr_scope: str = "ocr_and_table") -> list[dict[str, Any]]` *(MUST NOT accept or read `gt_answer`/`reference`)*
  - `build_selective_mitigation_report(baseline_records, vcd_records, detector_predictions, ocr_results, dataset_samples, splits, *, detector_mode: str = "single_sample", max_vcd_call_rate: float = 0.60) -> dict[str, Any]`
  - `render_selective_mitigation_markdown(report: Mapping[str, Any]) -> str`
  - CLI: `python -m worker.hallusion.mitigation_router --baseline ... --vcd ... --detector ... --ocr ... --dataset ... --splits ... --output-json ... --output-md ... [--routed-out ...]`

- [ ] **Step 1: Write failing tests in `worker/tests/test_hallusion_core.py`**

Add `TestMitigationRouter` covering:
1. `test_router_anti_leakage_gt_invariance`: mutating/removing `gt_answer` in inputs does not change `route_records()` output by 1 bit.
2. `test_router_preserves_v0_and_excludes_chart_from_ocr_override`: all `visual_input == 0` rows get `vcd_invoked == False` and `selected_source == "baseline"`; `chart` rows never get `ocr_override`.
3. `test_router_ocr_override_clears_yes_no_probs`: when `ocr_mode == "override"` flips `Yes`↔`No` on an `evaluated` + `contradicted` `ocr`/`table` sample, `routed["yes_no_probs"] is None`, `routed["routing_decision"]["selected_source"] == "ocr_override"`, and the input baseline dict is NOT mutated.
4. `test_select_tau_on_dev_respects_budget_and_fallback`: on fixtures, selected `tau` achieves `vcd_call_rate_dev <= 0.60`; when all Dev `p_hallucination == 1.0`, falls back to `tau == 1.0` with `budget_fallback_applied is True` and `vcd_call_rate_dev == 0.0` (Review Focus item 5).
5. `test_report_includes_pareto_and_warning_only_comparison`: `build_selective_mitigation_report()` returns `dev` and `test` metrics for `baseline`, `always_vcd`, `prob_gated_vcd`, `hybrid_ocr_override` (`table_only` & `ocr_and_table`), `hybrid_ocr_warning_only`, plus `pareto_budgets` for `(0.25, 0.40, 0.50, 0.60, 1.00)` with `vcd_compute_saved` in `[0.0, 1.0]`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest worker.tests.test_hallusion_core.TestMitigationRouter -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'worker.hallusion.mitigation_router'`).

- [ ] **Step 3: Implement `worker/hallusion/mitigation_router.py` and export from `worker/hallusion/__init__.py`**

Implement the exact signatures above using pure stdlib + existing `decision_tree` / `vcd_report` helpers:
- `route_records()` calls `assert_no_ground_truth_leakage()` on incoming records, never mutates input dicts, flips normalized Yes/No deterministically on `ocr_override` (`"Yes"` ↔ `"No"`) with `yes_no_probs = None`, and attaches `routing_decision = {"selected_source", "vcd_invoked", "reason_code", "policy"}`.
- `select_tau_on_dev()` evaluates `TAU_GRID` strictly on `dev` samples, maximizes `dev_qAcc` subject to `vcd_call_rate_dev <= max_vcd_call_rate`, tie-breaks by `(lower broken_dev, lower vcd_call_rate_dev, higher tau)`, and falls back cleanly to `tau = 1.0` with `budget_fallback_applied = True` if no candidate meets budget.
- `build_selective_mitigation_report()` computes both `dev` and frozen `test` metrics (`qAcc`, `fAcc`, `aAcc`, `fixed`, `broken`, `vcd_call_rate`, `vcd_compute_saved`) for all policies + Pareto sweep + `render_selective_mitigation_markdown()`.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m unittest worker.tests.test_hallusion_core -v`
Expected: All tests PASS.

- [ ] **Step 5: Commit**

```powershell
git add worker/hallusion/mitigation_router.py worker/hallusion/__init__.py worker/tests/test_hallusion_core.py
git commit -m "trung(stage1): add Dev-calibrated Selective VCD and OCR mitigation router"
```

---

### Task 3: Run Stage 1 Selective Mitigation Across All 3 Real Models (Owner: Trung)

**Files:**
- Generate (outside Git):
  - `artifacts/hallusion/{smolvlm2-2.2b-instruct,qwen3-vl-4b-instruct,phi4-multimodal-instruct}/selective_mitigation_{single_sample,paired_audit}.{json,md}`
  - `artifacts/hallusion/comparison/selective_mitigation_3models.{json,md}`

**Interfaces:**
- Consumes: `python -m worker.hallusion.mitigation_router` (from Task 2) and all 3 real model directories in `artifacts/hallusion/`
- Produces: Real Stage 1 Selective Mitigation & Pareto compute-saving reports for `SmolVLM2`, `Qwen3`, and `Phi-4`

- [ ] **Step 1: Execute `mitigation_router` for all 3 models (both `single_sample` and `paired_audit`)**

Run `python -m worker.hallusion.mitigation_router` for each of `smolvlm2-2.2b-instruct`, `qwen3-vl-4b-instruct`, and `phi4-multimodal-instruct` against `artifacts/datasets/hallusionbench/HallusionBench.json` and `artifacts/hallusion/splits_v1.json`.
Expected: Exit code 0 for all 6 runs; `vcd_call_rate_dev <= 0.60` verified; JSON/Markdown outputs generated with finite numbers (`allow_nan=False`).

- [ ] **Step 2: Verify `v=0` integrity and summarize 3-model Stage 1 results into `artifacts/hallusion/comparison/selective_mitigation_3models.{json,md}`**

Confirm `v0_vcd_invoked == 0` across all 3 models and record exact `Test qAcc`, `fixed`/`broken`, and `vcd_compute_saved (%)` for the Final Report in Task 7.

---

### Task 4: Build `worker/detect_hallusion.py` Web Worker Bridge (Owner: Trung)

**Files:**
- Create: `worker/detect_hallusion.py`
- Test: `worker/tests/test_hallusion_web_bridge.py`

**Interfaces:**
- Consumes: `worker.hallusion.{tier1,d1_invariance,ocr_check,schemas}`, `worker.datasets.validate_run_bundle`
- Produces:
  - `HALLUSION_BACKENDS: dict[str, dict[str, str]]` (`single_sample` → `hallusion-detect-single-v1`, `paired_audit` → `hallusion-detect-paired-v1`)
  - `run_hallusion_detection(bundle: Mapping[str, Any], *, backend: str = "single_sample", sample_ids: Sequence[str] | None = None, artifacts_dir: Path | None = None, images_root: Path | None = None) -> dict[str, Any]`
  - `read_verified_hallusion_image(bundle: Mapping[str, Any], sample_id: str, images_root: Path) -> dict[str, str]` (returns `{"content_type", "data"}` base64; rejects `..`/symlinks escaping `images_root`)
  - CLI: `python -m worker.detect_hallusion --bundle <path> --backend single_sample|paired_audit [--selection <json>] [--artifacts-dir <dir>] [--images-root <dir>] [--image=<sample_id>]` printing single JSON payload to stdout matching `pilot-detect.js` (`detector_id`, `model_id`, `model_revision`, `hallusion_backend`, `rows`, `errors`, `run_summary`)

- [ ] **Step 1: Write failing tests in `worker/tests/test_hallusion_web_bridge.py`**

Cover:
1. `test_precomputed_artifacts_fast_path`: loads `detector_single_sample.jsonl` / `detector_paired_audit.jsonl`, `ocr_results.jsonl`, `d1_results.jsonl`, `d2_signals.jsonl`, `vcd_report.json`, `selective_mitigation_*.json` from a fixture pack and returns valid 4-key `findings[]`, rich `audit` (`p_hallucination`, `risk_band`, `cause_prediction`, `signals`, `ocr_evidence`, `d1_pair`, `mitigation_routing`, `data_quality_flag`), and `run_summary`.
2. `test_degraded_mode_without_precomputed_artifacts`: on a fresh HallusionBench `run-bundle.json` with NO `perturb`/`yes_no_probs`/`prob_model`, runs `tier1 + d1` (+ mocked OCR) cleanly and returns `p_hallucination: None`, `risk_band: "excluded"`, `degraded_reason: "missing_perturb_or_probs"` (Review Focus item 1).
3. `test_v0_sample_passes_through_without_visual_error`: `visual_input == 0` (`image_ref: None`) produces `v0_text_only: True` and 0 `errors[]`.
4. `test_image_serving_blocks_path_traversal`: `image_ref = "../secret.png"` or symlink outside `images_root` raises `ImageUnavailable` (Review Focus item 2).
5. `test_anti_leakage_ignores_reference_field`: mutating `sample["reference"]` in `run-bundle.json` produces identical `findings` and `audit`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest worker.tests.test_hallusion_web_bridge -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'worker.detect_hallusion'`).

- [ ] **Step 3: Implement `worker/detect_hallusion.py`**

Implement `run_hallusion_detection()`, `read_verified_hallusion_image()`, and `main()` CLI. Enforce strict 4-key `findings[]` projection, strip `reference`/`gt_answer` before any detector call, enforce `Path.resolve().is_relative_to(images_root.resolve())` for image serving, and check `hallusion-artifacts.json` next to `--bundle` automatically when `--artifacts-dir` is omitted.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m unittest worker.tests.test_hallusion_web_bridge -v`
Expected: All 5 tests PASS.

- [ ] **Step 5: Commit**

```powershell
git add worker/detect_hallusion.py worker/tests/test_hallusion_web_bridge.py
git commit -m "trung(stage1): add worker.detect_hallusion web bridge with degraded mode and safe image serving"
```

---

### Task 5: Wire HallusionBench into Node API (`shared/tasks.mjs` + `apps/api/src/*`) — Zero Frontend Edits (Owner: Trung)

**Files:**
- Modify: `shared/tasks.mjs`
- Modify: `apps/api/src/pilot-detect.js`
- Modify: `apps/api/src/pilot.js`
- Modify: `apps/api/src/app.js`
- Test: `apps/api/test/tasks.test.js`

**Interfaces:**
- Consumes: `worker/detect_hallusion.py` CLI contract (from Task 4)
- Produces:
  - `shared/tasks.mjs`: `isHallusionBench(run)`, `HALLUSION_BACKENDS`, updated `runPlan(run, sample)` returning `{ mode: 'hallusion', tasks: ['hallusion'] }` for HallusionBench
  - `apps/api/src/pilot-detect.js`: `normalizeHallusionBackend(backend)`, `HALLUSION_SIDECARS` (`single_sample` → `d04-hallusion-detect-single-v1.json`, `paired_audit` → `d04-hallusion-detect-paired-v1.json`), `decorate(run)` attaching `metadata.hallusion_audit`, `image()` routing `isHallusionBench` / `hb-web-*` to `worker.detect_hallusion`
  - `apps/api/src/pilot.js` & `apps/api/src/app.js`: accept `/^(?:web-[0-9a-f-]{36}|hb-web-[a-z0-9._-]+)$/`, auto-discover `artifacts/runs/hb-web-*/run-bundle.json` in `listRuns()`, expose `can_detect: true`, allow `GET/POST /api/runs/:id/detect` without a MongoDB inference job for disk-registered `hb-web-*` bundles, and expose `hallusion_backends` + `hallusion_summary` on `GET /api/runs/:id/detect`

- [ ] **Step 1: Write failing Node API tests in `apps/api/test/tasks.test.js`**

Add tests verifying:
1. `isHallusionBench` recognizes `hallusionbench`, `lmms-lab-encoder/HallusionBench`, `rayguan/HallusionBench` and returns `false` for `mmhal` and `pope`; `runPlan` returns `{ mode: 'hallusion', tasks: ['hallusion'] }` so `checkReferences()` is NEVER called.
2. `eligibleSample` returns `true` for HallusionBench `v=0` samples (`image_ref: null`).
3. `createPilotDetector` writes/reads `d04-hallusion-detect-single-v1.json` and `d04-hallusion-detect-paired-v1.json` without touching `d04-mmhal-tri-jury*.json`, and `decorate()` attaches `metadata.hallusion_audit` without touching `metadata.mmhal_audit`.
4. `GET /api/runs`, `GET /api/runs/hb-web-test`, `GET/POST /api/runs/hb-web-test/detect`, and `GET /api/runs/hb-web-test/samples/:sampleId/image` work in `STORAGE_MODE=fixture` (no MongoDB job required) and reject path traversal with `404`.
5. All existing MMHal `Tri-Jury v1` tests remain untouched and green (Review Focus item 3).

- [ ] **Step 2: Run Node tests to verify new tests fail**

Run: `npm test`
Expected: New HallusionBench tests FAIL; existing MMHal tests PASS.

- [ ] **Step 3: Implement the minimal API wiring in `shared/tasks.mjs`, `pilot-detect.js`, `pilot.js`, and `app.js`**

Keep MMHal code paths untouched. Only branch on `isHallusionBench(run)` / `hbWebRunId` so `apps/web/` and existing MMHal tests have zero regressions.

- [ ] **Step 4: Run `npm test` and `npm run build` to verify pass**

Run: `npm test; npm run build`
Expected: All API tests PASS and Vite frontend build succeeds cleanly.

- [ ] **Step 5: Commit**

```powershell
git add shared/tasks.mjs apps/api/src/pilot-detect.js apps/api/src/pilot.js apps/api/src/app.js apps/api/test/tasks.test.js
git commit -m "trung(stage1): wire HallusionBench worker bridge and hb-web run discovery in API"
```

---

### Task 6: Build `worker/hallusion/register_web_runs.py` & Verify Live API Locally (Owner: Trung)

**Files:**
- Create: `worker/hallusion/register_web_runs.py`
- Test: `worker/tests/test_hallusion_web_bridge.py` (add registration test)
- Generate (outside Git): `artifacts/runs/hb-web-{smolvlm2,qwen3,phi4}/`

**Interfaces:**
- Consumes: `worker.hallusion.bundle_export`, `artifacts/hallusion/<model>/`, `artifacts/datasets/hallusionbench/images/`
- Produces: `register_hallusion_web_run(model_dir: Path, images_src: Path, output_root: Path, *, slug: str) -> Path` + CLI `python -m worker.hallusion.register_web_runs --all`

- [ ] **Step 1: Write failing registration test in `worker/tests/test_hallusion_web_bridge.py`**

Verify `register_hallusion_web_run()` writes valid `run-bundle.json` (passing `validate_run_bundle`), `hallusion-artifacts.json`, and safe local `images/` copies for a fixture pack.

- [ ] **Step 2: Run test to verify it fails, implement `register_web_runs.py`, re-run test to verify PASS**

Run: `python -m unittest worker.tests.test_hallusion_web_bridge -v`
Expected: PASS.

- [ ] **Step 3: Register all 3 real models into `artifacts/runs/hb-web-{smolvlm2,qwen3,phi4}/` and probe the live API in one command**

Run `python -m worker.hallusion.register_web_runs --all`, then start the API server (`STORAGE_MODE=fixture`) and probe `GET /api/runs`, `GET /api/runs/hb-web-qwen3/detect`, and `GET /api/runs/hb-web-qwen3/samples/hb-VD-ocr-10-0-0-v1/image` in the same command and stop the server.
Expected: HTTP 200 on all 3 endpoints; all 3 HallusionBench models appear in `/api/runs` with `can_detect: true`; image bytes returned as `image/png`.

- [ ] **Step 4: Commit `register_web_runs.py` and test**

```powershell
git add worker/hallusion/register_web_runs.py worker/tests/test_hallusion_web_bridge.py
git commit -m "trung(stage1): add local Web run registration helper for HallusionBench models"
```

---

### Task 7: Frontend API Contract Doc, Final Report v1 & Full CI Gate (Owner: Trung; Review: Trường & Vũ)

**Files:**
- Create: `docs/HALLUSIONBENCH_WEB_CONTRACT.md`
- Create: `docs/HALLUSIONBENCH_FINAL_REPORT.md`
- Update (outside Git): `artifacts/reports/checklist-tien-do-hallusionbench-nhom2.md`

**Interfaces:**
- Consumes: All verified metrics from Tasks 1–6 (`models_comparison.json`, `pooled_210_agreement.json`, `review_score.json`, `selective_mitigation_3models.json`, `worker/detect_hallusion.py` JSON schema)
- Produces: Complete public Frontend integration contract + v1 Final Report containing ONLY aggregated metrics (0 real images, 0 raw records, 0 GT answers)

- [ ] **Step 1: Write `docs/HALLUSIONBENCH_WEB_CONTRACT.md`**

Document exact endpoints (`GET /api/runs`, `GET/POST /api/runs/:id/detect`, `GET /api/runs/:id/samples/:sampleId/image`), `HALLUSION_BACKENDS` (`single_sample`, `paired_audit`), JSON schema for `metadata.hallusion_audit` and `hallusion_summary`, degraded mode payload, and local setup commands for Frontend teammates.

- [ ] **Step 2: Write `docs/HALLUSIONBENCH_FINAL_REPORT.md` (v1)**

Include only verified aggregate tables: 3-model Baseline/Cause breakdown, D1/D2/OCR v2/`p_hallucination`, 210-case manual review & Kappa (`0.9397` pooled) + Gold Detector F1, Always-VCD vs Stage 1 Selective VCD + OCR-Override (Pareto compute-saved vs accuracy), failure analysis & fallback strategy per subcategory, and Web API contract summary.

- [ ] **Step 3: Run full CI verification suite and check `git status`**

Run:
```powershell
python -m unittest discover -s worker/tests -v
python -m unittest discover -s d05/tests -v
python -m worker contracts/examples/premise-demo.json
npm test
npm run build
git status -s
```
Expected: 100% PASS; `git status -s` shows zero files from `artifacts/`, no `.jsonl`, no images, no `.env`.

- [ ] **Step 4: Commit docs**

```powershell
git add docs/HALLUSIONBENCH_WEB_CONTRACT.md docs/HALLUSIONBENCH_FINAL_REPORT.md
git commit -m "trung(stage1): add Frontend API contract and Stage 1 HallusionBench final report"
```

---

### Task 8 (Parallel — 2–3 Day Research Gate for Stage 2 & Stage 3): Team Assignments for Trường & Vũ

> **Important:** Task 8 is a **research & small `dev`-only pilot** (NO edits to core production code or `test` split until Go/No-Go decision).

- [ ] **Trường (Research Track R1 — GPU & Runtime, 2–3 ngày):**
  1. Khảo sát độ nhạy `vcd_alpha ∈ {0.3, 0.5, 0.7, 1.0}` và `noise_step ∈ {300, 500}` trên **tập `dev` (334 mẫu)** của `SmolVLM2-2.2B` bằng CLI `--alpha` có sẵn → ghi bảng `dev_qAcc`, `fixed`/`broken` để kiểm chứng xem hạ `α` có thật sự chữa được lỗi `43 fixed / 42 broken` không.
  2. Khảo sát kỹ thuật cắt khung `video` montage (thử nghiệm trên 5–10 ảnh `video` thuộc `dev`): đánh giá tỷ lệ ảnh chia lưới đều vs không đều và khả năng multi-image của `Qwen3-VL-4B` / `Phi-4`.
  3. Bàn giao 1 bản ghi chú ngắn (`artifacts/reports/research_stage2_truong.md`): khuyến nghị **Go / No-Go** cho từng kỹ thuật.
- [ ] **Vũ (Research Track R2 — OCR Prompting & Error Taxonomy, 2–3 ngày):**
  1. Phân tích định lượng 14 ca `claim_disagreements` của `OCR v2` + chất lượng box `confidence >= 0.75` trên **tập `dev` của `ocr` + `table`** để xác định bộ lọc văn bản sạch trước khi quyết định có chạy `OCR-Augmented Prompting` trên GPU hay không.
  2. Tổng hợp 6–8 ví dụ minh họa có bằng chứng từ 3 bộ Gold (`review_examples.md`) chia rõ 4 nhóm (`TP`, `FP`, `FN`, `unclear` chữ Nga/Hàn) để đưa thẳng vào Báo cáo Word cuối kỳ.
  3. Bàn giao 1 bản ghi chú ngắn (`artifacts/reports/research_stage2_vu.md`): khuyến nghị **Go / No-Go** cho `OCR-Augmented Prompting` + bộ ví dụ minh họa cho báo cáo.
- [ ] **Họp chốt 15 phút (Trung + Trường + Vũ sau 2–3 ngày):** Dựa trên kết quả thật trên `dev` của R1 & R2 để chốt chọn/bỏ Stage 2 (và Stage 3), sau đó mới viết Spec & Plan riêng cho Stage 2 nếu Go.
