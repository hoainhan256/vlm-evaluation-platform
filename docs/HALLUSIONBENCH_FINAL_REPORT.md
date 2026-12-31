# Báo cáo Tổng hợp Nhóm 2 — HallusionBench (Phiên bản v2 · Hoàn tất Core, Stage 1 & Stage 2 Option A)

- **Đề tài:** *Xây dựng pipeline dữ liệu đa phương thức phục vụ kiểm chứng thông tin và giảm ảo giác trong hệ thống trí tuệ nhân tạo*
- **Nhóm thực hiện:** Nhóm 2 (`feat/hallusionbench`) — Nguyễn Thành Trung *(Nhóm trưởng)* · Lê Huy Trường · Nguyễn Tấn Vũ
- **Phạm vi công bố:** Tài liệu công khai trong repo chỉ chứa phương pháp và số liệu tổng hợp (không chứa ảnh dataset thật, bản ghi suy luận thô, nhãn chuẩn từng mẫu hay khóa bí mật).
- **Nguồn số liệu:** Toàn bộ số liệu dưới đây đến từ **lần chạy mô hình thật (GPU)** trên đủ 1.129 mẫu HallusionBench × các chế độ (`baseline`, `perturb`, `vcd`, `pa2` trên Kaggle/Local, `0 failed`), kiểm toán tự động bằng `worker/hallusion/mitigation_router.py --stage2` và chấm chéo bằng tay 210 ca.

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
3. **Phương án dự phòng theo loại lỗi & Kiểm thử tay 64 ca:**
   - Với `table` (`OCR v2` 100%): áp dụng `ocr_override` bảo thủ; với `ocr` (83.1%): báo cáo song song `warning_only` và kết hợp `PA-2` ở Stage 2 để triệt tiêu bẫy chữ nhỏ.
   - **Kiểm thử tay 64 ca toàn nhóm (`Trung 24 SmolVLM2 + Trường 20 Qwen3 + Vũ 20 Phi-4`, 0 trùng lặp):** tổng đạt **40 Positive** (`32 real_fix` + `8 prevented_regression`) so với **6 Negative** (`new_regression`), **Net `+34`**, `11 still_hallucinated`, `7 unclear`; an toàn **`2/2` ca `v=0` và `20/20` ca `chart` đạt `0` vi phạm** (`criteria.passed = true`).
   - Với `video`, `illusion`, `math` (100% `VI`/`Mix`): không can thiệp OCR, chỉ kích hoạt VCD chọn lọc và chuyển vùng rủi ro `YELLOW`/`RED` sang người kiểm duyệt.

---

## 5. Nâng cấp Stage 2 — Option A (`P08/P10/P13/P13+PA2_ocr_table`) & Cổng Rủi Ro `U5`

### 5.1. Kiến trúc 1 lượt ưu tiên & Fit 100% trên `dev` (0% Test leakage)
Để khắc phục 2 điểm nghẽn của Stage 1 (chưa hiệu chuẩn thiên kiến `Yes-bias` theo logit margin và định tuyến VCD theo `p_hallucination` chưa nhắm trúng vùng biên lưỡng lự), Stage 2 chuẩn hóa **4 preset** trong `worker/hallusion/mitigation_router.py --stage2` (fit tham số `(b0, b_base, b_vcd, delta, b_pa2)` **chỉ trên 49 `group_id` tập `dev`**, loại ca `source_label_conflict`, đảm bảo `v0_violations = 0` và `chart_ocr_or_pa2_violations = 0`):
- **`P08_C0_O_pos`** *(0 nhãn Dev, 0 GPU VCD)*: Bằng chứng OCR dương tính `O_pos` + hiệu chuẩn không nhãn `b0 = max(0, median(m_gray_dev))`.
- **`P10_C1_O_pos`** *(0 GPU VCD)*: `O_pos` + hiệu chuẩn logit 1 chiều `m_cal = m_base - b_base`.
- **`P13_Esel_O_pos`** *(mặc định)*: `O_pos` + `C1` + Selective VCD chỉ trên vùng biên lưỡng lự `|m_cal| <= delta` (tự động về `0` lượt VCD nếu `delta = 0` thắng trên `dev`).
- **`P13_PA2_ocr_table`** *(tùy chọn opt-in)*: Giữ ghi đè cứng `O_pos` cấu trúc (`100%` độ chính xác) + dùng `PA-2 (OCR-Grounded Prompt)` có kích thước chữ (`LARGE_TITLE`/`BODY`/`SMALL_FINEPRINT`) cho phần `ocr`/`table` còn lại để triệt tiêu bẫy chữ nhỏ (`hb-VD-ocr-2-1-0-v2`, giải đúng **3/3 mô hình**).

### 5.2. Kết quả kiểm chứng trên 3 mô hình thật (Frozen Test 795 & Full Honest 1.129 = 5-Fold Group Dev OOF + Test)

| Mô hình | Tham số Dev (`b0 / b_base / b_vcd / δ / b_pa2`) | Baseline Test `qAcc` | `P08` Test `qAcc` | `P10` Test `qAcc` | **`P13_Esel_O_pos` Test `qAcc` (VCD)** | **`P13_PA2_ocr_table` Test `qAcc` (`p` / Extra GPU)** | Full Honest `P13+PA2` |
|---|---|---:|---:|---:|---:|---:|---:|
| `SmolVLM2-2.2B` | `0.00 / +1.00 / +2.25 / 0.00 / +2.50` | 23.34% | 24.29% | 27.13% | **27.13%** (`0` VCD) | **29.34%** (`+6.00 pp`, `p=0.00112`, `+2.49m`) | 31.19% |
| `Qwen3-VL-4B` | `0.00 / +0.25 / +0.50 / 1.50 / +0.00` | 35.33% | 36.91% | 36.91% | **38.80%** (`106` VCD) | **38.80%** (`+3.47 pp`, `p=0.00132`, `+5.81m`) | **41.15%** |
| `Phi-4-multimodal` | `0.91 / +1.75 / +1.50 / 0.00 / +1.00` | 21.45% | 27.76% | 29.97% | **29.97%** (`0` VCD) | **30.91%** (`+9.46 pp`, `p=7.53e-5`, `+6.85m`) | 32.52% |
| **Trung bình 3 mô hình** | **0% Test leakage · 0 `v=0` / 0 `chart` vi phạm** | **26.71%** | **29.65%** (`+2.94 pp`) | **31.34%** (`+4.63 pp`) | **31.97%** (`+5.26 pp`, `+239/-138`, `+2.95m`) | **33.02%** (**`+6.31 pp`**, `+264/-145`, `+15.15m`) | **34.96%** |

*Cải thiện cân bằng lớp (`BalAcc` / `MCC` trên Test, Baseline → `P13_PA2_ocr_table`): `SmolVLM2` `59.13% → 61.31%` (`MCC 0.1804 → 0.2506`), `Qwen3-VL-4B` `68.29% → 70.48%` (`MCC 0.3697 → 0.4173`), `Phi-4` `61.15% → 64.44%` (`MCC 0.2338 → 0.2867`). So với Stage 1 (`single_sample` Macro `27.97%`), Stage 2 tăng thêm **`+4.00 pp`** (`P13_Esel_O_pos`) đến **`+5.05 pp`** (`P13_PA2_ocr_table`).*

### 5.3. Cổng Rủi Ro 3 Vùng `U5` (Frozen Test Visual, `P13_PA2_ocr_table`, `green_min=1.5`, `yellow_min=0.5`)

| Mô hình | `GREEN_VERIFIED` (OCR cấu trúc) | `GREEN_AUTO_ACCEPT` (`\|s\| >= 1.5`) | `YELLOW_MITIGATE` (`0.5..1.5`) | `RED_NEEDS_REVIEW` (`< 0.5`) |
|---|---:|---:|---:|---:|
| `SmolVLM2-2.2B` | **100.0%** (`36/36`) | **68.6%** (`199/290`) | 62.3% (`137/220`) | 52.5% (`63/120`) |
| `Qwen3-VL-4B` | **100.0%** (`36/36`) | **72.3%** (`399/552`) | 69.1% (`38/55`) | 59.4% (`19/32`) |
| `Phi-4-multimodal` | **100.0%** (`36/36`) | **70.6%** (`266/377`) | 50.3% (`79/157`) | 55.7% (`54/97`) |

*(Vùng Xanh tách biệt rành mạch `>= 68.6%` và `100.0%` trên cả 3 mô hình; trên `Phi-4`, vùng Vàng và Đỏ đều rơi về vùng cận ngẫu nhiên `50%–56%`, cho thấy cần chuyển người kiểm duyệt hoặc tăng ngưỡng `green_min` ở Stage 3.)*

### 5.4. Các hướng Stage 2B đã kiểm chứng và bác bỏ (Bằng chứng thực nghiệm)
1. **`PA-3 (Observe-then-Answer)` trên Vùng Đỏ `U5`:** Chạy đủ 3 mô hình Kaggle tốn `4.79×` GPU (`+244 phút`), không có ý nghĩa thống kê (`p = 0.275`), làm `Qwen3` giảm `-0.32 pp` Test / `-0.88 pp` Full do sinh 128 token tự do kích hoạt lại ảo giác ngôn ngữ.
2. **Cắt khung hình `VD/video` (`grid2x2` & `multi-image 512×512`):** Kiểm chứng GPU thật (RTX 3050, Phi-4, toàn bộ 46 mẫu `VD/video` `dev`): `grid2x2` làm tụt AUROC `0.575 → 0.497`; `multi-image` không đổi `qAcc` (`11.11% == 11.11%`, `+3/-2`, `p = 1.0`).
3. **Trừ ngữ cảnh `M3ID` (`m_vis - λ·m_v0`) & `gray/swap`:** 5-fold group OOF trên `dev` chồng lên `P13` cho `+8/-7` (`p = 1.0`); `gray/swap` làm Qwen3 dev AUROC giảm `0.7997 → 0.7893`.
4. **Heuristic tỷ lệ ảnh `W/H >= 2.2` / dò khe nối:** `6/8` ảnh `VS/ocr` trên `dev` trùng vùng tỷ lệ với `VD/video` (không tổng quát).
5. **Biểu quyết gộp 3 mô hình (`3-Model Majority Vote`):** Trên `dev`, chỉ tăng `+1.5 pp` so với `Qwen3`, làm giảm `VD/video` (`76.1% → 69.6%`), tốn `3×` GPU.

### 5.5. Giới hạn nhận thức của mô hình 2B–4B & Hướng mở Stage 3
- **Bản chất giới hạn:** Trên `dev` (các cặp có nhãn thật lật giữa 2 ảnh), ngay cả `Qwen3-VL-4B` vẫn bị **Same-Answer Collapse** (trả lời y hệt nhau cho cả hai ảnh) ở **`60%–86%` số cặp** trong 4 nhóm `VS/map` (`6/7 = 85.7%`), `VD/math` (`5/7 = 71.4%`), `VD/video` (`9/14 = 64.3%`), `VD/illusion` (`9/15 = 60.0%`). Do đó, **giảm ảo giác bằng hậu xử lý không thể vượt trần tri giác của backbone 2B–4B**, và lớp `U5` Risk Gate đóng vai trò thiết yếu để cảnh báo rủi ro thay vì ép sửa mù.
- **Hai hướng tiếp nối Stage 3 (chờ chốt cùng giảng viên):**
  1. *Hướng Product đa mô hình / đa tập dữ liệu:* Giữ lõi Option A + `U5` (đã hỗ trợ cấu hình ngưỡng `green_min`/`yellow_min` và `--export-selective-vcd-ids` / `--sample-ids-file`), hoàn thiện giao diện Web `apps/web/` và mở rộng đo kiểm trên mô hình lớn hơn (`7B+`) hoặc bộ dữ liệu mới.
  2. *Hướng nghiên cứu chuyên sâu 1 mô hình:* Thử nghiệm phương pháp can thiệp sâu tầng chú ý / công cụ thị giác đo đạc (Visual Tool-Use) cho 4 nhóm trần nhận thức `map`/`illusion`/`video`/`math`.

---

## 6. Tích hợp Web Repo & Bàn giao Frontend

- Cầu nối Worker `worker/detect_hallusion.py` và script `worker/hallusion/register_web_runs.py` (`hb-web-{smolvlm2,qwen3,phi4}`) đã phơi bày đầy đủ cả dữ liệu Stage 1 và **Stage 2 (`stage2_mitigation` + `U5` Risk Zones)** với 100% tương thích ngược.
- Đảm bảo **0 thay đổi** lên `apps/web/`, `apps/api/`, `shared/`, `contracts/` trong đợt phát triển Stage 2 và **0 lỗi hồi quy** đối với nhánh MMHal `Tri-Jury v1`.
- **Kiểm chứng CI toàn repo (CPU-only, không cần GPU):** `worker/tests` **318/318 PASS**, `d05/tests` **14/14 PASS**, `d03.test_mmhal_jury` **9/9 PASS**, `python -m worker contracts/examples/premise-demo.json` **PASS**, `npm test` (`@vlm/api` **29/29**, `@vlm/web` **33/33**) **PASS**, `npm run build` **PASS**.
- Chi tiết API và schema `metadata.hallusion_audit` (gồm `stage2_mitigation`) xem tại [HALLUSIONBENCH_WEB_CONTRACT.md](HALLUSIONBENCH_WEB_CONTRACT.md).
