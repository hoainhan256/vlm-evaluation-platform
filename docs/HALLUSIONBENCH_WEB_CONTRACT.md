# HallusionBench Web API & Worker Integration Contract (Frontend Handoff)

- **Phạm vi:** Hợp đồng tích hợp Backend/Worker cho **HallusionBench** trên `vlm-evaluation-platform` (nhánh `feat/hallusionbench`).
- **Ranh giới:** Tài liệu này mô tả đầy đủ endpoint, schema sidecar và trường `metadata.hallusion_audit` để đội Frontend (`apps/web/`) hiển thị dữ liệu đa mô hình mà **không ảnh hưởng** tới luồng MMHal `Tri-Jury v1`.
- **Nguyên tắc chống rò rỉ (Anti-leakage):** Mọi tuyến `detect` của HallusionBench đều bỏ qua `checkReferences()`, không đọc `sample.reference`/`gt_answer`, giữ nguyên mẫu `v=0` (`image_ref: null`) và tách lỗi kỹ thuật/định dạng/Kuroshio.

---

## 1. Khởi chạy & Nạp 3 mô hình cục bộ (`STORAGE_MODE=fixture` hoặc `mongo`)

```powershell
# 1. Đăng ký 3 bộ kết quả đã chạy thật vào artifacts/runs/hb-web-{smolvlm2,qwen3,phi4}/
python -m worker.hallusion.register_web_runs --all

# 2. Khởi chạy Backend + Frontend cục bộ (không bắt buộc MongoDB)
npm run dev
```

Backend tự động phát hiện mọi thư mục `artifacts/runs/hb-web-<slug>/run-bundle.json` (khớp regex `/^hb-web-[a-z0-9._-]+$/`) và trả về trong `GET /api/runs` với `"can_detect": true`.

---

## 2. Danh sách API Endpoints

### 2.1. Danh sách lượt chạy
- **`GET /api/runs`**
  - Trả về danh sách run gồm cả lượt `hb-web-smolvlm2`, `hb-web-qwen3`, `hb-web-phi4` (mỗi lượt có `dataset.id === "hallusionbench"`, `can_detect: true`).
- **`GET /api/runs/:runId`**
  - Trả về toàn bộ Run Bundle v1.0 đã được `decorate()` gắn thêm `sample.metadata.hallusion_audit` và `sample.findings` từ sidecar mới nhất.

### 2.2. Trạng thái & Kích hoạt Detector HallusionBench
- **`GET /api/runs/:runId/detect?backend=single_sample|paired_audit`**
  - Trả về JSON:
    ```json
    {
      "job": { "job_id": "...", "status": "completed", "result": { "...": "..." } },
      "remaining_count": 0,
      "detector": {
        "id": "hallusion-detect-paired-v1",
        "model_id": "Qwen/Qwen3-VL-4B-Instruct",
        "revision": "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        "backend": "paired_audit"
      },
      "hallusion_backends": [
        {
          "id": "single_sample",
          "detector_id": "hallusion-detect-single-v1",
          "label": "HallusionBench · Xác suất đơn lẻ (single_sample)",
          "description": "..."
        },
        {
          "id": "paired_audit",
          "detector_id": "hallusion-detect-paired-v1",
          "label": "HallusionBench · Kiểm toán cặp ảnh (paired_audit)",
          "description": "..."
        }
      ],
      "hallusion_summary": {
        "detector_mode": "paired_audit",
        "degraded_mode": false,
        "vcd_report": { "...": "Baseline vs Always-VCD qAcc/fAcc/aAcc & LH/VI/Mix" },
        "selective_mitigation": { "...": "Stage 1 Dev-calibrated tau, Pareto sweep & Hybrid OCR+VCD" },
        "stage2_mitigation": {
          "schema_version": "2.0",
          "stage": "stage2_option_a",
          "default_preset": "P13_Esel_O_pos",
          "opt_in_preset": "P13_PA2_ocr_table",
          "active_routed_file": "routed_stage2_P13_PA2_ocr_table.jsonl",
          "u5_thresholds": { "green_min": 1.5, "yellow_min": 0.5 },
          "dev_params": { "b0": 0.0, "b_base": 0.25, "b_vcd": 0.5, "delta": 1.5, "b_pa2": 0.0 },
          "presets": { "...": "baseline, P08_C0_O_pos, P10_C1_O_pos, P13_Esel_O_pos, P13_PA2_ocr_table" }
        }
      },
      "errors": []
    }
    ```
- **`POST /api/runs/:runId/detect`**
  - Body JSON:
    ```json
    {
      "backend": "single_sample",
      "scope": "all"
    }
    ```
    *(Hỗ trợ `backend`: `"single_sample"` | `"paired_audit"`; chọn mẫu qua `scope: "all" | "next"` kèm `count`, hoặc `sample_ids: [...]`.)*
  - Phản hồi: HTTP `201` trả về đối tượng `job` (lưu kết quả vào sidecar tách biệt `d04-hallusion-detect-single-v1.json` hoặc `d04-hallusion-detect-paired-v1.json`, không chạm vào `d04-mmhal-tri-jury*.json`).

### 2.3. Xem ảnh gốc của mẫu
- **`GET /api/runs/:runId/samples/:sampleId/image`**
  - Phục vụ ảnh từ `artifacts/runs/<runId>/images/` thông qua `worker.detect_hallusion --image=<sampleId>`.
  - Có kiểm tra chống path traversal (`..`, đường dẫn tuyệt đối, symlink thoát thư mục) và kiểm tra magic bytes (`image/png`, `image/jpeg`, `image/webp`); trả `404` nếu mẫu là `v=0`, thiếu ảnh hoặc đường dẫn không hợp lệ.

---

## 3. Schema `sample.metadata.hallusion_audit` & `sample.findings`

### 3.1. `sample.findings[]` (giữ đúng 4 khóa hợp đồng Run Bundle v1.0)
Mỗi phần tử chỉ gồm 4 khóa chuẩn:
```json
{
  "detector_id": "hallusion-detect-paired-v1",
  "claim": "Estimated hallucination risk=high (p=0.7210).",
  "verdict": "contradicted",
  "evidence": "p_hallucination=0.7210; p_language_hallucination=0.4120; mode=paired_audit"
}
```
*(Có thể đi kèm finding từ `hb-ocr-evidence` và `hb-d1-edit-invariance`.)*

### 3.2. `sample.metadata.hallusion_audit`
```json
{
  "detector_mode": "paired_audit",
  "p_hallucination": 0.721,
  "p_language_hallucination": 0.412,
  "risk_band": "high",
  "cause_prediction": "LH",
  "degraded_mode": false,
  "degraded_reason": null,
  "v0_text_only": false,
  "signals": {
    "conf_orig": 0.91,
    "delta_p_gray": 0.04,
    "delta_p_swap": 0.03,
    "ocr_conflict_signal": 1
  },
  "ocr_evidence": {
    "status": "evaluated",
    "verdict": "contradicted",
    "ocr_conflict_signal": 1,
    "reasons": [],
    "evidence_lines": [{ "text": "42%", "confidence": 0.96, "bbox": [[0, 0], [10, 0], [10, 10], [0, 10]] }]
  },
  "d1_pair": {
    "pair_key": "VS-ocr-1-0",
    "status": "evaluated",
    "verdict": "contradicted",
    "invariant_flag": 1,
    "reasons": [],
    "comparisons": []
  },
  "mitigation_routing": {
    "policy": "hybrid_ocr_selective_vcd",
    "selected_source": "ocr_override",
    "vcd_invoked": false,
    "reason_code": "ocr_contradicted_override",
    "ocr_warning": true,
    "tau": 0.35
  },
  "stage2_mitigation": {
    "preset": "P13_PA2_ocr_table",
    "action_source": "pa2_ocr_grounded_prompt",
    "verified_decision": "no",
    "baseline_pred": "yes",
    "cal_score": -2.41,
    "risk_zone": "GREEN_AUTO_ACCEPT",
    "vcd_invoked": false,
    "pa2_invoked": true,
    "ocr_evidence_tier": "entity_positive",
    "guard_reason": null
  },
  "data_quality_flag": null
}
```

### 3.3. Sidecar Stage 2 tùy chọn & Phân vùng rủi ro `U5`
- Trong `artifacts_dir` của mỗi mô hình, `worker/detect_hallusion.py` tự động nạp (nếu tồn tại) `stage2_mitigation_report.json` và tệp định tuyến ưu tiên theo thứ tự: `routed_stage2_default.jsonl` → `routed_stage2_P13_PA2_ocr_table.jsonl` → `routed_stage2_P13_Esel_O_pos.jsonl`.
- Nếu thư mục artifact chỉ có dữ liệu Stage 1 (hoặc chạy ở chế độ suy giảm), cả `run_summary.stage2_mitigation` và `audit.stage2_mitigation` đều trả về `null` (tương thích ngược 100%, không gây lỗi). Nếu file Stage 2 không khớp `model_id` hoặc `model_revision` với `run-bundle.json`, Worker từ chối rõ bằng `ValueError`.
- `worker/hallusion/register_web_runs.py` giữ nguyên schema `run-bundle.json` v1.0 và bổ sung mục thông tin `stage2_artifacts` trong `hallusion-artifacts.json` cho biết các tệp Stage 2 hiện có trên máy cục bộ.
- **5 nhãn phân vùng `audit.stage2_mitigation.risk_zone` (Cổng rủi ro `U5`):**
  - `GREEN_VERIFIED`: chốt bằng bằng chứng OCR dương tính có cấu trúc (`100.0%` độ chính xác trên Frozen Test ở cả 3 mô hình).
  - `GREEN_AUTO_ACCEPT`: `|cal_score| >= 1.5` (`68.6% – 72.3%` Test visual).
  - `YELLOW_MITIGATE`: `0.5 <= |cal_score| < 1.5` (vùng trung gian, ưu tiên VCD chọn lọc / hiển thị ghi chú độ tin cậy).
  - `RED_NEEDS_REVIEW`: `|cal_score| < 0.5`, thiếu `margin`, hoặc `technical_error` / `format_violation` (chuyển người kiểm duyệt).
  - `GUARD_UNTOUCHED`: mẫu `v=0` (chỉ văn bản, giữ nguyên Baseline 100%).

### 3.4. Chế độ suy giảm an toàn (Degraded Mode) cho lượt Web/Hub mới
Khi chạy `POST /api/runs/:id/detect` trên một lượt HallusionBench mới chưa có sẵn `perturb_records.jsonl` / `yes_no_probs`:
- Worker chạy trực tiếp `tier1 + d1_invariance` (+ OCR nếu có ảnh và RapidOCR), **không bịa xác suất heuristic**.
- Trả về `degraded_mode: true`, `degraded_reason: "missing_perturb_or_probs"`, `p_hallucination: null`, `risk_band: "excluded"`, `stage2_mitigation: null`.
- Mẫu `v=0` (`image_ref: null`) đi qua an toàn với `v0_text_only: true`, `errors: []`.
- Ca nhãn gốc mâu thuẫn Kuroshio (`VS/map/set 10/figure 2/question 1`) giữ nguyên cờ `data_quality_flag: "source_label_conflict"`.

---

## 4. Khuyến nghị hiển thị cho đội Frontend (`apps/web/`)

1. Dùng `isHallusionBench(run)` từ `shared/tasks.mjs` để nhận diện lượt HallusionBench (tách biệt với `isMMHal(run)`).
2. Hiển thị bộ chọn chế độ từ `hallusion_backends` (`single_sample` / `paired_audit`).
3. Trên chi tiết mẫu (`sample.metadata.hallusion_audit`):
   - Thanh xác suất `p_hallucination` (ẩn hoặc hiện badge *"Chưa có xác suất"* khi `p_hallucination === null` / `degraded_mode === true`).
   - Badge `risk_band` (`low`/`medium`/`high`/`excluded`), `cause_prediction` (`LH`/`VI`/`Mix`/`Correct`), `v0_text_only` và `data_quality_flag`.
   - Bằng chứng OCR (`ocr_evidence.evidence_lines`), cặp đối chứng D1 (`d1_pair`), hành động Stage 1 (`mitigation_routing.selected_source`) và **hành động + vùng rủi ro Stage 2** (`stage2_mitigation.action_source`, `stage2_mitigation.verified_decision`, badge màu `stage2_mitigation.risk_zone` khi `stage2_mitigation !== null`).
4. Trên phần tổng quan lượt chạy (`hallusion_summary`): hiển thị bảng so sánh `vcd_report`, `selective_mitigation` (Stage 1) và `stage2_mitigation` (Stage 2 Option A 4 preset + độ chính xác 4 vùng `U5` trên Frozen Test).
