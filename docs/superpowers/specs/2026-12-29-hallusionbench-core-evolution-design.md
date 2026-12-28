# Thiết kế nâng cấp Core HallusionBench — Lộ trình 3 Stage (Khóa triển khai Stage 1; Stage 2–3 mở cổng nghiên cứu)

- **Ngày:** 2026-12-29
- **Chủ đề đề tài:** *Xây dựng pipeline dữ liệu đa phương thức phục vụ kiểm chứng thông tin và giảm ảo giác trong hệ thống trí tuệ nhân tạo*
- **Nhóm phụ trách:** Nhóm 2 — HallusionBench (Nguyễn Thành Trung · Lê Huy Trường · Nguyễn Tấn Vũ)
- **Nhánh làm việc:** `feat/hallusionbench` (đồng bộ với `origin/main` chứa `Tri-Jury v1` của Nhóm MMHal)
- **Trạng thái phạm vi:**
  - **Stage 1 (ĐÃ KHÓA THIẾT KẾ — xây dựng ngay):** Toàn bộ dựa trên dữ liệu đã chạy thật & kiểm toán xong trên 3 mô hình (0 chạy thêm GPU).
  - **Stage 2 & Stage 3 (CỔNG NGHIÊN CỨU — chưa khóa thiết kế chi tiết):** Nhóm dành 2–3 ngày nghiên cứu & chạy pilot nhỏ kiểm chứng giả thuyết trên `dev` sau khi xong Stage 1 rồi mới chốt phương án đi tiếp.

---

## 1. Mục đích & Mốc đầu vào (29/12/2026)

Nhóm 2 đã hoàn tất **6/6 hạng mục lõi** trên 3 mô hình dùng chung (`SmolVLM2-2.2B-Instruct`, `Qwen3-VL-4B-Instruct`, `Phi-4-multimodal-instruct` × 1.129 mẫu × 3 chế độ = 9.627 bản ghi, `0 failed`, `v=0` giữ nguyên `178/178`):
- **Hợp đồng dữ liệu & chia tập:** Contract A–E (`schemas.py`), chia cứng `splits_v1.json` theo `group_id` (`49 dev / 118 test`, `overlap = 0`), tách riêng `technical_error`, `format_violation`, cờ Kuroshio `source_label_conflict`.
- **Chẩn đoán & Phát hiện (0% GT, 0% VLM-as-judge):** Cây quyết định Figure 3 (`LH`/`VI`/`Mix`/`Correct`), D1 (`F1 0.837–0.905`), D2 (`LH vs VI` AUROC tới `0.775`), xác suất hiệu chuẩn `p_hallucination` (`paired_audit` AUROC tới `0.747`, ECE `0.040`), OCR v2 (`table` 100%, `ocr` 83.1%, `0 chart`, `FN = 0` trên Gold).
- **Rà tay độc lập 210 ca (3 bộ Gold thống nhất 1 quy ước):** `SmolVLM2` (`κ = 1.0000`), `Qwen3` (`κ = 0.9247`), `Phi-4` (`κ = 0.8951`), gộp 210 ca **`κ_pooled = 0.9397`** (`204/210`).
- **Giảm ảo giác mốc 1 (Always-VCD Sigmoid):** Cả 3 model đều tăng `qAcc` (`Phi-4 +3.98 pp`, `Qwen3 +1.11 pp`, `SmolVLM2 +0.44 pp`), nhưng tốn gấp ~2x chi phí GPU và còn ca `broken` (`Smol 42`, `Qwen3 28`, `Phi-4 26`).

**Vấn đề Stage 1 giải quyết ngay:**
1. Biến các tín hiệu đã có (`p_hallucination`, `D1`, `D2`, `OCR v2`) thành **bộ định tuyến giảm tải & giảm ảo giác chọn lọc** (`mitigation_router.py`), cắt chi phí gọi VCD và hạn chế ca `broken` trên đúng dữ liệu đã kiểm chứng.
2. Xây dựng **cầu nối Worker & API chuẩn cho Web Repo** (`worker/detect_hallusion.py` + `apps/api/src/pilot-detect.js` / `pilot.js` / `app.js` / `shared/tasks.mjs`) để đội Frontend cắm vào chạy đa mô hình mà **Trung không phải sửa Frontend (`apps/web/`)** và **không phá vỡ nhánh MMHal `Tri-Jury v1` trên `main`**.
3. Khóa sẵn nền tảng báo cáo & PR sạch trước khi dành 2–3 ngày nghiên cứu chuyên sâu cho Stage 2 & Stage 3.

---

## 2. Mục tiêu, Phi mục tiêu & Anti-goals (Stage 1)

### Mục tiêu (Goals)
- **Giảm tải tính toán có kiểm chứng:** Định tuyến Selective VCD với ngân sách `vcd_call_rate_dev <= 0.60` (tiết kiệm **≥ 40% lượt gọi VCD**) kèm đường cong Pareto đầy đủ ở nhiều mức ngân sách (`25% / 40% / 50% / 60% / 100%`), fit **100% trên `dev`**, đo cố định trên `test`.
- **Tối đa hóa giảm ảo giác không tốn GPU:** Kết hợp Selective VCD + **OCR-Override bảo thủ** (`ocr` + `table`, lọc ngưỡng/quy tắc trên `dev`, xuất song song chế độ `warning-only` để so sánh minh bạch cả mặt lợi và `FP`).
- **Tích hợp Web Repo sạch sẽ (Backend/Worker Contract):** Hỗ trợ đa mô hình (`models.json`), tự động nhận diện 3 lượt chạy đã nạp sẵn (`artifacts/runs/hb-web-*`) ở cả `STORAGE_MODE=fixture` lẫn `mongo`, và hỗ trợ chạy degraded an toàn trên lượt HallusionBench mới chưa có sẵn `perturb`/`probs`.
- **Sẵn sàng báo cáo:** Xuất báo cáo tổng hợp Stage 1 (`selective_mitigation_report.{json,md}`, Gold score 210 ca, `docs/HALLUSIONBENCH_FINAL_REPORT.md` bản v1 + tài liệu contract bàn giao đội Frontend).

### Phi mục tiêu (Non-goals)
- **Không sửa giao diện Frontend (`apps/web/`)** — thuộc quyền sở hữu đội Frontend.
- **Không chạy thêm GPU Kaggle ở Stage 1** — để dành sang bước nghiên cứu & đánh giá Stage 2/3.
- **Không dùng VLM chấm VLM (Tầng 4)** và **không áp OCR cho `chart`**.

### Anti-goals
- Phá vỡ bất kỳ test hay luồng nào của `MMHal Tri-Jury v1` trên `main`.
- Đọc `gt_answer`/`reference` trong `mitigation_router.py` hoặc `worker/detect_hallusion.py` (kể cả qua `checkReferences()` của `pilot-detect.js`).
- Chọn ngưỡng `τ` hoặc quy tắc định tuyến dựa trên tập `test`.
- Commit ảnh thật, `.jsonl` chạy GPU, cache OCR, trọng số hoặc `.env` lên Git.
- Sửa file thuộc sở hữu của Trường (`runner.py`, `model_runtime.py`, `vcd.py`, `perturb.py`, `probs.py`) hoặc Vũ (`tier1.py`, `d1_invariance.py`, `d2_sensitivity.py`, `auroc.py`, `ocr_check.py`, `prob_detector.py`, `review_pack.py`).

---

## 3. Ràng buộc kỹ thuật toàn hệ thống (Global Constraints)

- **Mô hình dùng chung:** Đọc danh sách & commit SHA cố định từ `worker/hallusion/models.json`.
- **Chia tập chống rò rỉ:** Mọi tham số định tuyến chỉ fit trên `dev` (`49 group_id`, 334 mẫu) và đánh giá một lần trên `test` (`118 group_id`, 795 mẫu) theo `splits_v1.json`.
- **Bảo toàn `v=0` & tách lỗi:** 178 ca `v=0` không qua VCD/OCR (`vcd_invoked = False`); luôn tách `technical_error`, `format_violation`, `source_label_conflict` (Kuroshio) khỏi mẫu số ảo giác.
- **Chuẩn Run Bundle v1.0:** `findings[]` giữ đúng 4 khóa (`detector_id`, `claim`, `verdict`, `evidence`); payload chi tiết nằm trong `audit` của sidecar và gắn lên `sample.metadata.hallusion_audit`.
- **CI không cần GPU:** Toàn bộ `worker/tests`, `d05/tests`, `npm test`, `npm run build` và `python -m worker contracts/examples/premise-demo.json` phải PASS trên CPU/Windows/Linux.

---

## 4. Các hướng đã cân nhắc & Quyết định

- **Hướng làm 1 mạch cả 3 Stage cùng lúc:** Bị loại vì Stage 2 & Stage 3 chưa có kiểm chứng thực nghiệm ban đầu; chốt thiết kế mù cho Stage 2/3 dễ chọn sai hướng và tốn GPU vô ích.
- **Hướng chỉ làm Stage 1 (đã chốt làm ngay) + mở cổng nghiên cứu 2–3 ngày cho Stage 2 & Stage 3 (ĐÃ CHỌN):** Mọi thành phần của Stage 1 đều đứng trên số liệu thật đã kiểm toán; hoàn thành Stage 1 đảm bảo chắc chắn có Core giảm tải + Cầu nối Web Repo + Báo cáo nền tảng đúng hạn, sau đó nhóm có 2–3 ngày nghiên cứu có căn cứ để quyết định chọn/bỏ từng phương án ở Stage 2 và Stage 3.

---

## 5. Thiết kế chi tiết STAGE 1 (ĐÃ KHÓA ĐỂ LẬP PLAN & TRIỂN KHAI)

### 5.1. Đồng bộ `origin/main` & Khóa hồ sơ 210 ca Gold
- Merge `origin/main` (`6f9bc3f`, `Tri-Jury v1`) vào `feat/hallusionbench` và chạy full test đảm bảo cả MMHal + HallusionBench đều xanh.
- Đóng gói đầu ra chấm Gold 210 ca (`score_{smolvlm2,qwen3,phi4}/review_score.json` + 6–8 ví dụ minh họa có bằng chứng) bằng đúng quy ước `review_pack.py`.

### 5.2. Bộ định tuyến giảm tải & giảm ảo giác chọn lọc (`worker/hallusion/mitigation_router.py`)
Module mới thuộc quyền sở hữu của Trung (thuần thư viện chuẩn Python, 0% đọc GT trong bước định tuyến):
- **Đầu vào:** `baseline_records.jsonl` (Contract A), `vcd_records.jsonl` (Contract D), `detector_single_sample.jsonl` & `detector_paired_audit.jsonl` (Contract E), `ocr_results.jsonl`, `splits_v1.json` (và chỉ đọc `dataset.json` ở bước chấm điểm sau cùng).
- **4 chính sách đánh giá song song trên `dev` và `test`:**
  1. `baseline`: 0% VCD.
  2. `always_vcd`: 100% VCD trên `v=1,2` (chi phí 100%).
  3. `prob_gated_vcd`: Chọn ngưỡng `τ ∈ {0.10, 0.15, ..., 0.90}` trên **`dev`** theo luật ràng buộc rõ ràng *(quyết định kỹ thuật — Builder Call #1)*:
     - **Mục tiêu:** tối đa hóa `dev_qAcc` trong tập ứng viên thỏa **`vcd_call_rate_dev <= 0.60`** (bắt buộc tiết kiệm ≥ 40% lượt VCD trên Dev).
     - **Thứ tự phá hòa (tie-break):** (1) ít ca `broken` trên `dev` hơn, (2) `vcd_call_rate_dev` thấp hơn, (3) `τ` cao hơn.
     - Ngoài mốc chính `budget = 0.60`, xuất thêm bảng **Pareto sweep** ở các mức ngân sách `{0.25, 0.40, 0.50, 0.60, 1.00}` cho cả 2 chế độ `single_sample` và `paired_audit` để báo cáo rõ đường cong đánh đổi *Accuracy vs Compute*.
  4. `hybrid_ocr_selective_vcd`:
     - Với mẫu `ocr`/`table` (`v ∈ {1, 2}`) có `OCR v2` trạng thái `evaluated` và `verdict == "contradicted"`:
       - **Chế độ chính (`ocr_mode = "override"`):** Đảo trực tiếp câu trả lời chuẩn hóa `Yes ↔ No` (0 GPU), ghi `selected_source = "ocr_override"`, **đặt `yes_no_probs = None`** trên bản ghi định tuyến để không làm sai lệch tương quan logit gốc *(quyết định kỹ thuật — Builder Call #2)*; xuất đánh giá cho cả phạm vi `table_only` lẫn `ocr_and_table` để thấy rõ hiệu quả thực (`+4` đến `+8` câu ròng ở 0 GPU) và rủi ro `FP`.
       - **Chế độ đối chứng (`ocr_mode = "warning_only"`):** Giữ nguyên câu trả lời VLM, chỉ gắn cờ cảnh báo OCR (hoặc đẩy sang VCD) để báo cáo đối chứng trung thực.
     - Với mẫu visual còn lại: áp dụng `prob_gated_vcd` (hoặc `subcategory_dev` chỉ bật VCD ở các `subcategory` có `ΔqAcc_dev > 0` trên `dev`).
     - Mẫu `v=0`, `technical_error`, `format_violation`: luôn giữ `baseline`, `vcd_invoked = False`.
- **Đầu ra:** `routed_records.jsonl` (mở rộng metadata `routing_decision` tách riêng khỏi Contract A/D thô) + `selective_mitigation_report.{json,md}` + bảng tổng hợp 3 mô hình + unit test chống rò rỉ GT/Test trong `worker/tests/test_hallusion_core.py`.

### 5.3. Cầu nối Web Repo (`worker/detect_hallusion.py` + API Bridge — KHÔNG sửa `apps/web/`)
Mọi điểm tích hợp đã đối chiếu khớp 100% với mã nguồn `origin/main`:
- **`shared/tasks.mjs`:**
  - Thêm `isHallusionBench(run)` nhận diện `dataset.id` thuộc `{"hallusionbench", "lmms-lab-encoder/hallusionbench", "rayguan/hallusionbench"}`.
  - Khai báo `HALLUSION_BACKENDS`:
    - `single_sample` (mặc định — `hallusion-detect-single-v1`, sidecar `d04-hallusion-detect-single-v1.json`)
    - `paired_audit` (`hallusion-detect-paired-v1`, sidecar `d04-hallusion-detect-paired-v1.json`)
  - Cập nhật `runPlan(run, sample)`: với `isHallusionBench(run)`, trả `{ mode: 'hallusion', tasks: ['hallusion'] }` để **tuyệt đối không đi qua `checkReferences()`** (chặn rò rỉ `reference`!).
- **`worker/detect_hallusion.py` (file mới của Trung):**
  - CLI nhận `--bundle`, `--backend single_sample|paired_audit`, `--sample-ids` (tùy chọn), `--artifacts-dir` (tùy chọn), `--images-root` (tùy chọn).
  - **Đường chạy đủ artifact (3 bộ chạy sẵn & lượt có đủ `perturb`/`probs`):** Đọc/xác thực `detector_{single_sample,paired_audit}.jsonl`, `ocr_results.jsonl`, `d1_results.jsonl`, `d2_signals.jsonl`, `vcd_report.json`, `selective_mitigation_report.json` và đối chiếu `sample_id` + `run_id`.
  - **Đường chạy degraded cho lượt Web/Hub HallusionBench mới chưa có `perturb`/`probs` *(Builder Call #3)*:** Chạy `tier1` + `d1_invariance` + `ocr_check` (nếu có ảnh) trực tiếp trên `run-bundle.json`, **không bịa xác suất heuristic** — trả `p_hallucination: null`, `risk_band: "excluded"`, `degraded_reason: "missing_perturb_or_probs"` trong `audit`, vẫn xuất đầy đủ `findings[]` của D1 và OCR!
  - **Xử lý `v=0` *(Builder Call #4)*:** Cho phép `v=0` đi qua `detect_hallusion.py` (không bị `eligibleSample` loại bỏ); `tier1` chuẩn hóa bình thường và đánh dấu `v0_text_only: true`, không chạy OCR/VCD.
  - Xuất JSON đúng format `pilot-detect.js` (`rows[]` chứa `sample_id`, `findings[]` đúng 4 khóa, `audit` chi tiết; `errors[]`; `run_summary` chứa tổng hợp VCD & Selective Mitigation).
- **`apps/api/src/pilot-detect.js`, `apps/api/src/pilot.js`, `apps/api/src/app.js` *(Builder Call #5)*:**
  - `pilot-detect.js`: thêm `HALLUSION_SIDECARS`, rẽ nhánh `isHallusionBench(run)` gọi `-m worker.detect_hallusion`, gắn `metadata.hallusion_audit` khi `decorate(run)` (giữ nguyên 100% nhánh `isMMHal(run)` và `d04-tasks-v1.json`).
  - `pilot.js` & `app.js`: mở rộng nhận diện run ID cho phép cả `/^web-[0-9a-f-]{36}$/` lẫn `/^hb-web-[a-z0-9._-]+$/`; tự động khám phá các thư mục `artifacts/runs/hb-web-*/run-bundle.json` trên đĩa trong `listRuns()`, bật `can_detect: true`, cho phép `GET/POST /api/runs/:id/detect` không bắt buộc có inference job trong MongoDB (hoạt động trơn tru ở cả `STORAGE_MODE=fixture` lẫn `mongo`), và phục vụ ảnh mẫu từ `artifacts/runs/hb-web-*/images/` (có kiểm tra chống path traversal) tại `GET /api/runs/:id/samples/:sampleId/image`.
- **Script nạp demo cục bộ (`worker/hallusion/register_web_runs.py`):**
  - Xuất 3 thư mục `artifacts/runs/hb-web-{smolvlm2,qwen3,phi4}/` (ngoài Git) gồm `run-bundle.json`, bản sao/liên kết an toàn 346 ảnh gốc, và `hallusion-artifacts.json` trỏ sang thư mục hậu kỳ tương ứng để bật `npm run dev` là API phục vụ đủ 3 mô hình tức thì.
- **Tài liệu bàn giao Frontend & Báo cáo v1:**
  - `docs/HALLUSIONBENCH_WEB_CONTRACT.md`: mô tả chi tiết API endpoints, schema `metadata.hallusion_audit` và `hallusion_summary` để đội Frontend chỉ việc đọc và vẽ UI.
  - `docs/HALLUSIONBENCH_FINAL_REPORT.md` (v1): tổng hợp đầy đủ số liệu Baseline, Cause, D1/D2/OCR, 210 ca Kappa & Gold F1, VCD và Stage 1 Selective Mitigation.

---

## 6. STAGE 2 & STAGE 3 — CỔNG NGHIÊN CỨU (Chưa khóa thiết kế chi tiết)

Sau khi hoàn tất Stage 1, nhóm dành **2–3 ngày nghiên cứu & chạy thử nhỏ trên tập `dev`** để có số liệu thực nghiệm trước khi quyết định chọn hay bỏ từng phương án:

### Stage 2 (Trung bình — Nghiên cứu & Kiểm chứng trên `dev` trong 2–3 ngày)
Các giả thuyết cần kiểm tra bằng pilot nhỏ trên `dev` (không đụng `test` trước khi chốt):
1. **OCR-Augmented Prompting (`ocr` + `table`, 0 `chart`, 0 `v=0`):** Đo xem chèn text RapidOCR (`conf >= 0.75`) vào prompt có thực sự giảm `LH` trên tập `dev` của `ocr`/`table` không, hay gây nhiễu trên ca OCR lỗi.
2. **Tinh chỉnh siêu tham số VCD `α` / `noise_step` theo mô hình:** Đo trên `dev` của `SmolVLM2` (và đánh giá xem có đáng chạy cho model khác không) xem hạ `α` có giảm rõ tỷ lệ `broken` không.
3. **Ranh giới triển khai:** Nếu chốt làm Stage 2, ưu tiên runner độc lập thuộc quyền sở hữu của Trung (import `HallusionModelRuntime`, không sửa `runner.py` của Trường) — quyết định cuối sẽ viết thành Spec Stage 2 riêng sau bước nghiên cứu.

### Stage 3 (Khó — Tùy chọn sau khi Stage 2 + Báo cáo đã an toàn tiến độ)
Các hướng nghiên cứu sâu cho nhóm lỗi thị giác `VI`/`Mix` (`video`, `illusion`, `math`):
1. **Visual CoT 2 bước (`Observe-then-Answer`)** cho nhóm `VD` (kèm đánh giá xem có làm tăng `format_violation` không).
2. **Tách khung hình `video` montage** thành chuỗi đa ảnh cho `Qwen3-VL` / `Phi-4`.
3. **Cổng quyết định:** Chỉ triển khai nếu pilot trên `dev` cải thiện rõ ràng và quỹ thời gian nộp bài còn dư ≥ 5 ngày; nếu không, đưa thẳng vào mục *"Thảo luận giới hạn & Hướng phát triển"* của báo cáo.

---

## 7. Danh sách các quyết định kỹ thuật mặc định (Builder Calls) đã chốt trong Stage 1
1. **Luật chọn ngưỡng `τ` trên `dev`:** Tối đa hóa `dev_qAcc` với ràng buộc ngân sách `vcd_call_rate_dev <= 0.60` (kèm Pareto sweep 5 mức ngân sách `{0.25, 0.40, 0.50, 0.60, 1.00}`).
2. **Xử lý `yes_no_probs` khi `ocr_override` đảo đáp án:** Xóa `yes_no_probs = None` trên bản ghi định tuyến (giữ nguyên Contract A gốc không sửa) để không làm sai lệch tính nhất quán logit.
3. **Lượt Web/Hub HallusionBench mới thiếu `perturb`/`probs`:** Chạy degraded `tier1 + d1 + ocr_check`, xuất `p_hallucination: null` & `risk_band: "excluded"` thay vì bịa xác suất heuristic.
4. **Mẫu `v=0` trên Web API:** Cho phép đi qua `worker/detect_hallusion.py` (không bị loại bởi `eligibleSample`), đánh dấu `v0_text_only: true`, tuyệt đối không qua `checkReferences()` / OCR / VCD.
5. **Khám phá lượt `hb-web-*` trên đĩa:** `pilot.js` + `app.js` tự đọc trực tiếp `artifacts/runs/hb-web-*/run-bundle.json` và phục vụ ảnh từ `artifacts/runs/hb-web-*/images/` nên chạy được ngay ở cả `STORAGE_MODE=fixture` (không cần MongoDB) lẫn `mongo`.
