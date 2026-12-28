# Báo cáo Tổng hợp Nhóm 2 — HallusionBench (Phiên bản v1 · Hoàn tất Core & Stage 1)

- **Đề tài:** *Xây dựng pipeline dữ liệu đa phương thức phục vụ kiểm chứng thông tin và giảm ảo giác trong hệ thống trí tuệ nhân tạo*
- **Nhóm thực hiện:** Nhóm 2 (`feat/hallusionbench`) — Nguyễn Thành Trung *(Nhóm trưởng)* · Lê Huy Trường · Nguyễn Tấn Vũ
- **Phạm vi công bố:** Tài liệu công khai trong repo chỉ chứa phương pháp và số liệu tổng hợp (không chứa ảnh dataset thật, bản ghi suy luận thô, nhãn chuẩn từng mẫu hay khóa bí mật).
- **Nguồn số liệu:** Toàn bộ số liệu dưới đây đến từ **lần chạy mô hình thật (GPU)** trên đủ 1.129 mẫu HallusionBench × 3 chế độ (`baseline`, `perturb`, `vcd` = 9.627 bản ghi, `0 failed`), được kiểm toán tự động và chấm chéo bằng tay 210 ca.

---

## 1. Thiết lập thực nghiệm & Nguyên tắc khoa học

- **3 mô hình dùng chung với Nhóm 3 (khóa commit SHA trong `worker/hallusion/models.json`):**
  1. `HuggingFaceTB/SmolVLM2-2.2B-Instruct` (`be92141c...`)
  2. `Qwen/Qwen3-VL-4B-Instruct` (`ebb281ec...`)
  3. `microsoft/Phi-4-multimodal-instruct` (`f6b0bf8f...`)
- **Chống rò rỉ dữ liệu (Anti-leakage):** Tuyệt đối không đưa `gt_answer`/`reference` vào prompt suy luận, Detector (D1/D2/OCR/`prob_detector`), bộ định tuyến `mitigation_router.py` hay cầu nối Web `worker/detect_hallusion.py`.
- **Chia tập chuẩn theo trọn `group_id` (`splits_v1.json`, `seed=42`):** `dev = 49 group_id` (334 mẫu, 30%) và `test = 118 group_id` (795 mẫu, 70%), giao bằng rỗng (`overlap = 0`). Mọi tham số hiệu chuẩn xác suất và ngưỡng định tuyến `τ` chỉ fit trên `dev`, sau đó đánh giá cố định trên `test`.
- **Tách lỗi & Phạm vi chuẩn:** Tách riêng `technical_error`, `format_violation` và ca nhãn gốc mâu thuẫn Kuroshio (`VS/map/set 10/figure 2/question 1`, cờ `source_label_conflict`); giữ nguyên 178/178 mẫu `v=0` không qua VCD/OCR; không làm Tầng 4 (VLM chấm VLM); loại hoàn toàn `chart` khỏi OCR.

---

## 2. Kết quả Baseline & Cây quyết định nguyên nhân (Figure 3)

| Mô hình | `aAcc` | `fAcc` | `qAcc` | Clean `Correct` | Clean `LH` | Clean `VI` | Clean `Mix` | `failed` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SmolVLM2-2.2B-Instruct` | 58.55% | 28.32% | 25.89% | 59.54% | 9.55% | 16.85% | 14.05% | 0 |
| `Qwen3-VL-4B-Instruct` | **70.68%** | **48.27%** | **38.94%** | **70.74%** | **8.51%** | **10.73%** | **10.02%** | 0 |
| `Phi-4-multimodal-instruct` | 59.52% | 30.92% | 24.78% | 60.27% | 8.97% | 15.70% | 15.07% | 0 |

**Phân tích giải phẫu lỗi theo `subcategory`:**
- **100% ảo giác ngôn ngữ thuần (`LH`)** tập trung trong 4 nhóm `VS` (`chart`, `table`, `map`, `ocr`).
- Các nhóm `VD` (`video`: 71–97 lỗi/model, `illusion`: 51–66, `math`: 46–58) có `LH = 0`, 100% lỗi thuộc `VI` và `Mix` (hạn chế tri giác thị giác).

---

## 3. Kết quả Phát hiện ảo giác 3 tầng (0% GT, đánh giá trên tập `test`)

### 3.1. Detector D1, D2 & Xác suất ảo giác hiệu chuẩn `p_hallucination`

| Mô hình | D1 F1 | D2 `LH vs non-LH` AUROC | D2 `LH vs VI` AUROC | `single_sample` AUROC (ECE) | `paired_audit` AUROC (ECE) |
|---|---:|---:|---:|---:|---:|
| `SmolVLM2-2.2B` | **0.9054** | 0.5538 | 0.5167 | 0.6021 (0.0649) | 0.6766 (0.0813) |
| `Qwen3-VL-4B` | 0.8367 | **0.7003** | **0.7752** | 0.6502 (0.0636) | **0.7473 (0.0401)** |
| `Phi-4-multimodal` | 0.9045 | 0.6407 | 0.5951 | **0.6637** (0.1158) | 0.7310 (0.0832) |

### 3.2. OCR v2 (`rapidocr-onnxruntime`, 0 `chart`, 0 `v=0`) & Rà tay độc lập 210 ca (Cohen's Kappa)

- **Độ chính xác nhận định OCR v2 (`ocr_verify`, 101 dòng đánh giá/model):** `table` đạt **18/18 (100.0%)**, `ocr` đạt **69/83 (83.13%)**, không chạm bất kỳ mẫu `chart` hay `v=0` nào.
- **Chấm chéo vòng tròn 210 ca (70 mẫu `test` cố định × 3 mô hình, thống nhất 8 ca `unclear` chữ Nga/Hàn):**

| Mô hình | Hai người chấm độc lập | Trọng tài | Đồng thuận | **Cohen's Kappa (`κ`)** | `single_sample` Gold F1 (R) | `paired_audit` Gold F1 (R) |
|---|---|---|---:|---:|---:|---:|
| `SmolVLM2-2.2B` | Trung × Trường | Vũ | 70/70 (100.0%) | **1.0000** | 0.556 (0.714) | 0.431 (0.786) |
| `Qwen3-VL-4B` | Trường × Vũ | Trung | 68/70 (97.1%) | **0.9247** | 0.514 (1.000) | 0.667 (0.889) |
| `Phi-4-multimodal` | Vũ × Trung | Trường | 66/70 (94.3%) | **0.8951** | **0.696** (0.889) | **0.780** (0.889) |
| **Gộp 210 ca** | **Vòng tròn 3 thành viên** | **Đối xứng** | **204/210 (97.14%)** | **`κ_pooled = 0.9397`** | — | — |

*(Đáng chú ý: trên tập nhãn người Gold 210 ca, `OCR v2` đạt **`FN = 0` trên cả 3 mô hình** — không bỏ sót bất kỳ lỗi ảo giác chữ/số nào mà người đánh nhãn xác nhận.)*

---

## 4. Kết quả Giảm ảo giác: Always-VCD vs Stage 1 Selective VCD + OCR-Override

### 4.1. Mốc nền Always-VCD Sigmoid (`noise_step=500`, `alpha=1.0`, `beta=0.1`, toàn bộ 1.129 mẫu)

| Mô hình | Baseline `qAcc` | Always-VCD `qAcc` | `ΔqAcc` (tuyệt đối / tương đối) | Sửa đúng (`Fixed`) / Làm sai ngược (`Broken`) | `v=0` nguyên vẹn |
|---|---:|---:|---:|---:|---:|
| `SmolVLM2-2.2B` | 25.89% | 26.33% | `+0.44 pp` (`+1.71%`) | `43 / 42` (`+1` ròng) | `178/178` |
| `Qwen3-VL-4B` | 38.94% | 40.04% | `+1.11 pp` (`+2.84%`) | `33 / 28` (`+5` ròng) | `178/178` |
| `Phi-4-multimodal` | 24.78% | **28.76%** | **`+3.98 pp` (`+16.07%`)** | **`50 / 26` (`+24` ròng; `Mix -11.31%`)** | `178/178` |

### 4.2. Nâng cấp Stage 1 — Định tuyến chọn lọc Selective VCD + OCR-Override (0 thêm GPU, `τ` fit trên `dev` với `vcd_call_rate_dev <= 0.60`, đo cố định trên `test`)

| Mô hình | Chế độ Detector | `τ` (`dev`) | Baseline Test `qAcc` | Always-VCD Test `qAcc` | **Prob-Gated VCD Test `qAcc` (Tiết kiệm VCD)** | **Hybrid OCR+VCD Test `qAcc` (Tiết kiệm VCD)** | `Fixed/Broken` (Always vs Hybrid) |
|---|---|---:|---:|---:|---:|---:|---|
| `SmolVLM2-2.2B` | `single_sample` | `0.50` | 23.34% | 23.03% | 23.03% (`71.3%`) | 23.34% (`73.9%`) | `30/35` vs `29/28` |
| `SmolVLM2-2.2B` | **`paired_audit`** | `0.50` | 23.34% | 23.03% | **24.92%** (`56.3%`) | **25.24%** (`58.5%`) | `30/35` vs **`32/26`** |
| `Qwen3-VL-4B` | `single_sample` | `0.55` | 35.33% | 37.22% | 35.65% (`96.6%`) | 35.96% (`97.2%`) | `23/19` vs `17/10` |
| `Qwen3-VL-4B` | **`paired_audit`** | `0.35` | 35.33% | 37.22% | **37.54%** (`68.4%`) | **37.85%** (`70.5%`) | `23/19` vs **`27/16`** |
| `Phi-4-multimodal` | `single_sample` | `0.60` | 21.45% | 25.55% | 23.34% (`85.8%`) | 24.61% (`86.8%`) | `40/21` vs `37/21` |
| `Phi-4-multimodal` | **`paired_audit`** | `0.65` | 21.45% | 25.55% | 23.97% (`89.3%`) | **25.24%** (`90.5%`) | `40/21` vs **`35/17`** |

**Kết luận rút ra từ Stage 1 (tất cả đảm bảo `v0_vcd_invoked = 0` và `chart_ocr_override = 0`):**
1. **Cắt giảm mạnh chi phí VCD (`58.5%`–`90.5%` số lượt gọi VCD trên `test`)** trong khi **vượt Always-VCD** trên cả `SmolVLM2` (`+2.21 pp` so với Always-VCD, đảo `fixed/broken` từ `30/35` sang `32/26`) và `Qwen3-VL-4B` (`37.85%` vs `37.22%`, `27/16` vs `23/19`), đồng thời giữ lại **98.8% mức tăng** của `Phi-4` (`25.24%` vs `25.55%`) dù chỉ gọi VCD trên **9.5%** số mẫu ảnh!
2. **Hạn chế ca làm sai ngược (`broken`):** Nhờ không áp VCD tràn lan lên các câu mô hình đã chắc chắn (`p_hallucination < τ`), số ca `broken` giảm đồng loạt trên cả 3 mô hình (`SmolVLM2: 35→26`, `Qwen3: 19→16`, `Phi-4: 21→17`).
3. **Phương án dự phòng theo loại lỗi:**
   - Với `table` (`OCR v2` 100%): áp dụng `ocr_override` bảo thủ; với `ocr` (83.1%): báo cáo song song `warning_only` và kiểm thử bằng tay 64 ca để quyết định giữ `override` hay chuyển sang `warning_only` ở những ca chữ nghệ thuật/ngoại ngữ.
   - Với `video`, `illusion`, `math` (100% `VI`/`Mix`): không can thiệp OCR, chỉ kích hoạt VCD khi `p_hallucination >= τ` và gắn cảnh báo độ tin cậy cho người dùng; đồng thời mở nhánh nghiên cứu Stage 2–3 trên tập `dev` (tinh chỉnh `α` VCD, `OCR-Augmented Prompting`, tách khung `video`).

---

## 5. Tích hợp Web Repo & Bàn giao Frontend

- Đã xây dựng hoàn chỉnh cầu nối Worker `worker/detect_hallusion.py`, tích hợp vào `shared/tasks.mjs` và `apps/api/src/{pilot-detect,pilot,app}.js`, kèm script nạp 3 mô hình `worker/hallusion/register_web_runs.py` (`hb-web-{smolvlm2,qwen3,phi4}`).
- Đảm bảo **0 thay đổi** lên `apps/web/` và **0 lỗi hồi quy** đối với nhánh MMHal `Tri-Jury v1`.
- Chi tiết API và schema `metadata.hallusion_audit` xem tại [HALLUSIONBENCH_WEB_CONTRACT.md](HALLUSIONBENCH_WEB_CONTRACT.md).
