# Thiết kế nâng cấp HallusionBench — Stage 2: Giảm Ảo Giác Tầng 1–2 (Option A) & Cổng Rủi Ro 3 Vùng U5

- **Ngày:** 2026-12-30
- **Chủ đề đề tài:** *Xây dựng pipeline dữ liệu đa phương thức phục vụ kiểm chứng thông tin và giảm ảo giác trong hệ thống trí tuệ nhân tạo*
- **Nhóm phụ trách:** Nhóm 2 — HallusionBench (Nguyễn Thành Trung · Lê Huy Trường · Nguyễn Tấn Vũ)
- **Nhánh làm việc:** `feat/hallusionbench` (đồng bộ thêm 4 commit Stage 1 từ Trường & Vũ tới `5ff75a6` trước khi triển khai)
- **Phạm vi file (ĐÃ CHỐT):** **100% nội bộ Nhóm 2** (`worker/hallusion/*`, `worker/detect_hallusion.py`, `worker/tests/test_hallusion_{core,runtime,detect}.py`, `docs/HALLUSIONBENCH_*.md`). **Không chỉnh sửa** các file dùng chung của Web/Nhóm 1/Nhóm 3 (`apps/web/*`, `apps/api/*`, `shared/*`, `worker/hub_benchmark.py`, `contracts/*`).

---

## 1. Mục đích & Bối cảnh (Vì sao cần Stage 2?)

### 1.1. Kết quả nền từ Stage 0 & Stage 1 (đã hoàn tất trên Git)
Trên 3 mô hình dùng chung (`SmolVLM2-2.2B-Instruct`, `Qwen3-VL-4B-Instruct`, `Phi-4-multimodal-instruct` × 1.129 mẫu, chia tập không rò rỉ `splits_v1.json`: `49 group_id / 334 dev` và `118 group_id / 795 test`, `overlap = 0`):
- **Stage 0 — Baseline:** Macro `qAcc` Test = **`26.71%`** (`Smol 23.34%`, `Qwen3 35.33%`, `Phi-4 21.45%`).
- **Stage 0 — Always-VCD (Sigmoid chuẩn bài gốc):** Macro `qAcc` Test = **`28.60%`** (`+1.89 pp`), tốn `2.86×` GPU.
- **Stage 1 — `mitigation_router.py` (`p_hallucination >= τ` + `O_all`):** Macro `qAcc` Test (`single_sample`) = **`27.97%`** (`+1.26 pp` vs Base), tốn `~1.26×` GPU.

### 1.2. Hai điểm nghẽn thực nghiệm khiến Stage 1 chỉ tăng `+1.26 pp`
1. **Thiên kiến trả lời `Yes` cố hữu (`Yes-bias`) không được hiệu chuẩn:** Trên 2/3 mô hình (`SmolVLM2` `b_base = +1.00`, `Phi-4` `b_base = +1.75`), điểm logit gốc lệch mạnh về `Yes` — VCD một mình không xóa được độ lệch ngưỡng quyết định này.
2. **Định tuyến bằng `p_hallucination` không nhắm đúng vùng VCD hữu ích & OCR `O_all` quá tay:**
   - Gọi VCD trên các ca mô hình đang rất tự tin sai (`|m_cal| >> 1.5`) hầu như không lật được đáp án mà còn dễ làm hỏng ca đúng; VCD chỉ hiệu quả nhất ở vùng **lưỡng lự biên** (`|m_cal| <= delta`).
   - Ghi đè OCR cho cả trường hợp phủ định âm tính (không tìm thấy từ khóa trong ảnh) tạo lỗi bẫy chữ nhỏ — điển hình là ca `hb-VD-ocr-2-1-0-v2` (poster *Forrest Gump* có dòng credit nhỏ *"The Shawshank Redemption"*).

### 1.3. Phát hiện khoa học về giới hạn mô hình 2B–4B (đã kiểm chứng thực nghiệm)
Kiểm toán sâu sau khi áp dụng `P13 + PA-2` trên Frozen Test (`675` mẫu có ảnh) cho thấy bức tranh 2 mảng rất rõ:
- **Mảng sửa được mạnh bằng công cụ khách quan + hiệu chuẩn:** `VS/ocr` nhảy vọt **`+24.6 pp`** (`59.6% → 84.2%`), `VD/math +9.0 pp`, `VS/chart +7.4 pp`, `VS/table +5.9 pp`.
- **Mảng đụng trần nhận thức của mô hình 2B–4B:** `VD/video` (`51.1%`), `VD/illusion` (`60.1%`), `VD/math` (`61.1%`), `VS/map` (`61.1%`). Trên `dev`, ngay cả mô hình mạnh nhất (`Qwen3-VL-4B`) vẫn xảy ra **Same-Answer Collapse** (trả lời y hệt nhau cho cả ảnh gốc và ảnh sửa dù đáp án thật đã lật) ở **`60%–86%` số cặp** trong 4 nhóm này (`VS/map 6/7`, `VD/math 5/7`, `VD/video 9/14`, `VD/illusion 9/15`).

Do đó, **mục tiêu kiến trúc của Stage 2** là kết hợp **2 lớp bổ trợ nhau**:
1. **Lớp 1 — Giảm ảo giác có bằng chứng (Option A):** Khai thác triệt để những gì sửa được khách quan và có ý nghĩa thống kê (`O_pos`, `PA-2 ocr/table`, `C1`, `Esel`), kéo `qAcc` lên **`31.65% – 32.07%`** (gấp **`4×`** Stage 1 với chi phí GPU tương đương hoặc thấp hơn Stage 1).
2. **Lớp 2 — Cổng rủi ro 3 vùng `U5`:** Thay vì ép sửa bừa ở 4 nhóm trần nhận thức gây `broken`, tự động khoanh vùng rành mạch giữa vùng an toàn (`GREEN_VERIFIED 100%`, `GREEN_AUTO_ACCEPT ~69%–72%`) và vùng mô hình tung đồng xu (`RED_NEEDS_REVIEW ~45%–50%`) để cảnh báo người dùng / chuyển rà soát thủ công.

---

## 2. Mục tiêu, Phi mục tiêu & Anti-goals

### Mục tiêu (Goals)
1. **Nâng cấp lõi định tuyến Stage 2 (`Option A`)** trong `worker/hallusion/mitigation_router.py` song song với các chính sách Stage 1 (tương thích ngược 100%, không phá vỡ test Stage 1).
2. **Cung cấp đúng 4 preset kiểm chứng thực nghiệm** (fit 100% trên `dev`, đánh giá độc lập trên Frozen `test` + tùy chọn 5-fold group OOF trên `dev`):
   - `P08_C0_O_pos` (0 nhãn Dev, 0 GPU VCD): `29.65%` Test (`+2.94 pp`, `+73/-33`).
   - `P10_C1_O_pos` (hiệu chuẩn Dev 1 chiều, 0 GPU VCD): `31.34%` Test (`+4.63 pp`, `+227/-133`).
   - `P13_Esel_O_pos` (**mặc định**): **`31.65%`** Test (`+4.94 pp` vs Base, `+3.68 pp` vs Stage 1, `+240/-140`, `McNemar p = 8.0e-5`, `+15.0m` GPU trên cả 3 model / `~1.23×`).
   - `P13_PA2_ocr_table` (**tùy chọn opt-in** khi có `pa2_records.jsonl`): **`32.07%`** Test (`+5.36 pp` vs Base, `+4.10 pp` vs Stage 1, `+247/-138`, giải đúng **`3/3` mô hình** ca bẫy chữ nhỏ `hb-VD-ocr-2-1-0-v2`, `+25.8m` GPU / `~1.39×`).
3. **Chuẩn hóa cổng rủi ro `U5`** gắn lên mọi bản ghi đầu ra Stage 2 với 5 nhãn phân vùng đơn điệu (`GREEN_VERIFIED`, `GREEN_AUTO_ACCEPT`, `YELLOW_MITIGATE`, `RED_NEEDS_REVIEW`, `GUARD_UNTOUCHED`) cùng bảng đo độ chính xác từng vùng.
4. **Hỗ trợ đầy đủ hạ tầng chạy `PA-2 (ocr/table)` & Selective VCD** trong `worker/hallusion/{model_runtime,runner,ocr_check,review_pack}.py` để tái lập toàn trình trên mọi mô hình mới mà không cần chạy `Always-VCD` 100%.
5. **Phơi bày kết quả Stage 2 ra Web API qua cầu nối sẵn có của Nhóm 2** (`worker/detect_hallusion.py`, `worker/hallusion/register_web_runs.py`) mà **không sửa bất kỳ file nào ngoài phạm vi Nhóm 2**.
6. **Phân chia sở hữu file và commit công bằng, không chồng chéo** giữa Trung – Trường – Vũ trên nhánh `feat/hallusionbench`.

### Phi mục tiêu (Non-goals)
- Không sửa `apps/web/*`, `apps/api/*`, `shared/*`, `worker/hub_benchmark.py`, hay `contracts/run-bundle.schema.json`.
- Không đưa `PA-3 (Observe-then-Answer)` vào pipeline chính (đã chứng minh đốt `4.79×` GPU và làm `Qwen3` tụt `-0.32 pp` Test / `-0.88 pp` Full).
- Không xây dựng Visual Tool-Use / Agent viết code đo pixel, không fine-tune mô hình, không thêm mô hình 7B–72B (đưa vào mục Giới hạn & Hướng phát triển trong báo cáo cuối kỳ).
- Không chạy lại GPU Kaggle nếu dữ liệu thật 3 mô hình đã có đủ (`baseline`, `vcd`, `pa2`, `ocr`, `perturb`).

### Anti-goals (Cấm tuyệt đối)
- **Rò rỉ nhãn chuẩn (`gt_answer`/`reference`):** Tuyệt đối không đưa vào prompt `PA-2`, `classify_ocr_evidence_tier`, hay hàm định tuyến `route_stage2_records`; mọi bước fit tham số (`b_base`, `b_vcd`, `delta`, `b_pa2`) chỉ được phép đọc tập `dev` (`splits_v1.json`) và loại trừ ca `data_quality_flag == "source_label_conflict"` (Kuroshio).
- **Vi phạm 2 bất biến cốt lõi:**
  - `178/178` mẫu `v=0` phải giữ nguyên 100% đáp án Baseline (`vcd_invoked = False`, `pa2_invoked = False`, `risk_zone = "GUARD_UNTOUCHED"`).
  - `0` mẫu `subcategory == "chart"` được đi qua OCR `O_pos` hay `PA-2`.
- **Dùng Tầng 4 (VLM chấm VLM)** hoặc viết luật quá khớp cho riêng HallusionBench (như map-compass hack, color probe, hay table regex riêng).
- **Commit dữ liệu nội bộ lên Git:** Giữ toàn bộ `artifacts/`, ảnh gốc, `.jsonl` chạy thật, cache OCR, và `.env` ngoài Git.
- **Một người gộp hết commit của cả nhóm:** Phải tách phần việc đúng ranh giới sở hữu file để Trung, Trường, Vũ đều có commit rõ ràng, có unit test tự chạy xanh.

---

## 3. Các hướng tiếp cận đã cân nhắc & Lý do chọn Option A

Trong giai đoạn nghiên cứu Stage 2, nhóm đã kiểm chứng định lượng (trên `dev` và Kaggle 3 mô hình) và **bác bỏ 5 hướng phụ** trước khi chốt **Option A**:

| Hướng cân nhắc | Bằng chứng kiểm chứng thực tế | Quyết định |
|---|---|---|
| **Option A — Single-Pass Priority Router (`P08/P10/P13/P13+PA2_ocr_table`) + `U5` Risk Gate** | Test 3 model: `P13` **`31.65%`** (`+4.94 pp`, `p = 8.0e-5`, `1.23×` GPU); `P13+PA2(ocr/table)` **`32.07%`** (`+5.36 pp`, `1.39×` GPU, giải `3/3` Shawshank); `U5` đơn điệu `100% -> 69–72% -> 52–66% -> 45–50%` trên cả 3/3 model. | **ĐÃ CHỌN** |
| **Hướng B1 — `PA-3 (Observe-then-Answer)` trên Vùng Đỏ `U5`** | Chạy Kaggle 3/3 model: tốn **`4.79×` GPU (`+244m`)**, `p = 0.275` không có ý nghĩa thống kê, làm **Qwen3 tụt `-0.32 pp` Test / `-0.88 pp` Full** do sinh text tự do 128 token kích hoạt lại ảo giác ngôn ngữ. | **LOẠI** (ghi đối chứng trong báo cáo) |
| **Hướng B2 — Cắt khung hình `VD/video` (`grid2x2` & `multi-image 512×512`)** | Chạy GPU thật (RTX 3050, Phi-4) toàn bộ 46 mẫu `VD/video` trên `dev`: `grid2x2` tụt AUROC `0.575 → 0.497`; `multi-image` không đổi `qAcc` (`11.11% == 11.11%`, `+3/-2`, `p = 1.0`). | **LOẠI** |
| **Hướng B3 — Trừ ngữ cảnh `M3ID` (`m_vis - λ·m_v0`) hoặc `gray/swap`** | 5-fold group OOF trên `dev` chồng lên `P13`: `M3ID` cho **`+8/-7` (`p = 1.0`)** vì `v=1` và `v=2` dùng chung `m_v0`; `gray/swap` làm Qwen3 dev AUROC giảm `0.7997 → 0.7893`. | **LOẠI** |
| **Hướng B4 — Luật tỷ lệ khung ảnh `W/H >= 2.2` / dò khe nối ảnh (`gutter`)** | `6/8` ảnh `VS/ocr` trên `dev` cũng có `W/H >= 2.2` (`VS/ocr/8_1.png` AR `4.85`, 4 khe nối chồng lấn `VD/video/10_1.png`). Không tổng quát. | **LOẠI** |
| **Hướng B5 — Biểu quyết gộp 3 mô hình (`3-Model Majority Vote`)** | Đo trên `dev`: tổng visual chỉ tăng `+1.5 pp` so với Qwen3, `VD/video` còn giảm (`76.1% → 69.6%`), `VD/illusion` đứng im (`76.3%`), tốn `3×` GPU và phá vỡ đánh giá độc lập từng mô hình. | **LOẠI** |

---

## 4. Kiến trúc chi tiết Option A (Phần đã chốt)

### 4.1. Luồng ưu tiên 1 lượt duy nhất (`route_stage2_sample`)
Với mỗi mẫu đầu vào (nhận `baseline_record`, tùy chọn `vcd_record`, `ocr_record`, `pa2_record`, bộ tham số `params` đã fit từ `dev`, và `preset`), router đi đúng **5 tầng ưu tiên từ trên xuống**, dừng ngay ở tầng khớp đầu tiên (0% đọc `gt_answer`):

```text
[Tầng 0: GUARD]  v == 0  HOẶC  status != "completed"  HOẶC  parse_yes_no(raw_response) is None
   ├─ v == 0             -> giữ nguyên baseline, action="guard_passthrough", risk_zone="GUARD_UNTOUCHED"
   └─ error / format_err -> giữ nguyên baseline, action="guard_passthrough", risk_zone="RED_NEEDS_REVIEW"

[Tầng 1: OCR / PA-2]  (chỉ khi v in {1, 2} và subcategory in {"ocr", "table"}; CẤM tuyệt đối "chart")
   ├─ Nếu preset == "P13_PA2_ocr_table":
   │   ├─ Nếu ocr_tier == "structural_positive" (O_pos cấu trúc số/bảng/so sánh/khoảng)
   │   │     -> quyết định theo OCR, action="ocr_u4_structural", risk_zone="GREEN_VERIFIED"
   │   ├─ Ngược lại nếu có pa2_record hợp lệ (status=="completed", có margin hữu hạn m_pa2)
   │   │     -> sc = m_pa2 - b_pa2; quyết định "yes" nếu sc >= 0 else "no",
   │   │        action="pa2_ocr_grounded_prompt", pa2_invoked=True, risk_zone=u5_zone(|sc|)
   │   └─ Ngược lại (thiếu/lỗi pa2_record — Builder Call #5) nếu ocr_tier == "entity_positive"
   │         -> rơi êm về O_pos: action="ocr_u4_positive_evidence", risk_zone="GREEN_VERIFIED"
   └─ Nếu preset in {"P08_C0_O_pos", "P10_C1_O_pos", "P13_Esel_O_pos"}:
       └─ Nếu ocr_tier in {"structural_positive", "entity_positive"} (bằng chứng dương O_pos)
             -> quyết định theo OCR, action="ocr_u4_positive_evidence", risk_zone="GREEN_VERIFIED"

[Tầng 2: FALLBACK THIẾU MARGIN]  Nếu baseline không có yes_no_probs.margin hữu hạn
   -> giữ nguyên baseline, action="degraded_passthrough", risk_zone="RED_NEEDS_REVIEW"

[Tầng 3: HIỆU CHUẨN 0-NHÃN (chỉ P08_C0_O_pos)]
   -> sc = m_base - b0 (với b0 = max(0.0, median(m_gray_dev)) từ perturb_records, mặc định 0.0 nếu thiếu)
   -> quyết định "yes" nếu sc >= 0 else "no", action="c0_zero_label_calib", risk_zone=u5_zone(|sc|)

[Tầng 4: HIỆU CHUẨN DEV C1 + SELECTIVE VCD ESEL (P10 / P13 / P13+PA2)]
   -> m_cal = m_base - b_base
   ├─ Nếu preset in {"P13_Esel_O_pos", "P13_PA2_ocr_table"} VÀ |m_cal| <= delta
   │  VÀ có vcd_record hợp lệ (status=="completed", có margin hữu hạn m_vcd):
   │     -> sc = 0.5 * m_cal + 0.5 * (m_vcd - b_vcd)
   │     -> quyết định "yes" nếu sc >= 0 else "no",
   │        action="esel_selective_vcd", vcd_invoked=True, risk_zone=u5_zone(|sc|)
   └─ Ngược lại:
         -> quyết định "yes" nếu m_cal >= 0 else "no",
            action="c1_dev_calibrated", vcd_invoked=False, risk_zone=u5_zone(|m_cal|)
```

### 4.2. Quy tắc phân loại bằng chứng dương OCR (`classify_ocr_evidence_tier` — file Vũ, Builder Call #1)
Trong `worker/hallusion/ocr_check.py` hiện tại, mọi dòng `status == "evaluated"` đều giữ `reasons == []` và điền `evidence_lines` kể cả khi không tìm thấy thực thể. Để tương thích 100% với `ocr_results.jsonl` đã chạy và không làm gãy bất kỳ unit test Stage 0/1 nào, Vũ thêm hàm thuần đọc `classify_ocr_evidence_tier(ocr_row, parsed_base)` trả về `(tier, inferred_answer, evidence_summary)` (0% GT, không sửa hành vi `detect_ocr()`):
- **Guard → `("none", None, None)`:** khi `ocr_row` rỗng, `parsed_base not in {"yes", "no"}`, `subcategory == "chart"`, `visual_input not in {1, 2}`, `status != "evaluated"`, `verdict not in {"supported", "contradicted"}`, hoặc `evidence_lines` rỗng.
- **Suy ra đáp án OCR (0% GT):** `inferred = parsed_base if verdict == "supported" else ("no" if parsed_base == "yes" else "yes")`.
- **Phân tầng dựa trên `finding.claim` (chuẩn hóa chữ thường) và `inferred`:**
  - Nếu `claim_lower` chứa bất kỳ tiền tố hiện diện thực thể/mục tiêu nào (`"explicit entity "`, `"explicit target "`, `"explicit numeric target "`) → `is_struct = False` (tránh false-positive khi chuỗi thực thể chứa từ `"equal"` hay ký hiệu `>`).
  - Ngược lại `is_struct = ("numeric range" in claim_lower) or ("table row pair" in claim_lower) or bool(re.search(r"\s(?:>|<|==|=)\s", claim_lower))` (khớp đúng toán tử `==`, `>`, `<` do `ocr_check.py` phát sinh).
  - Nếu `is_struct` → **`"structural_positive"`** (chấp nhận cả `Yes` lẫn `No` vì cả 2 vế/cặp hàng bảng đều được OCR định vị trực tiếp; độ chính xác thực nghiệm `100.0%` trên `36/36` mẫu Test cả 3 mô hình).
  - Ngược lại nếu `inferred == "yes"` → **`"entity_positive"`** (bằng chứng hiện diện dương tính của thực thể/chuỗi trong ảnh).
  - Ngược lại (`inferred == "no"` trên kiểm tra hiện diện không cấu trúc) → **`"negative_absence"`** (`inferred_answer = None` — bị `O_pos` bỏ qua để tránh lỗi bẫy bỏ sót chữ).
- Với `O_pos`: **chỉ kích hoạt** trên `"structural_positive"` và `"entity_positive"`.
- Với `P13_PA2_ocr_table`: chỉ ghi đè cứng trên `"structural_positive"`; `"entity_positive"` và `"negative_absence"` (bao gồm ca bẫy `hb-VD-ocr-2-1-0-v2`) được giao cho `PA-2` (và chỉ rơi về `O_pos` nếu thiếu/lỗi `pa2_record`).

### 4.3. Cổng rủi ro 3 vùng `U5` (`risk_zone_from_score`)
Áp dụng cho mọi mẫu có ảnh (`v in {1, 2}`), với 2 ngưỡng mặc định đã kiểm chứng trên 3 mô hình (`green_min = 1.5`, `yellow_min = 0.5`, cho phép ghi đè qua tham số hàm/CLI khi mở rộng sang mô hình mới ở Stage 3):
- `GREEN_VERIFIED`: quyết định đến từ bằng chứng OCR dương tính (`ocr_u4_positive_evidence` hoặc `ocr_u4_structural`) — thực nghiệm đạt **`100.0%`** trên Test cả 3 mô hình.
- `GREEN_AUTO_ACCEPT`: `|cal_score| >= green_min` (`1.5`) — thực nghiệm đạt **`68.9% – 72.3%`** trên Test.
- `YELLOW_MITIGATE`: `yellow_min <= |cal_score| < green_min` (`0.5 .. 1.5`) — thực nghiệm đạt **`52.1% – 66.2%`**.
- `RED_NEEDS_REVIEW`: `|cal_score| < yellow_min` (`0.5`), hoặc thiếu `margin`, hoặc `technical_error`/`format_violation` — thực nghiệm chỉ **`44.8% – 49.7%`** (vùng tung đồng xu → chặn tự động, chuyển người rà soát).
- `GUARD_UNTOUCHED`: riêng mẫu `v=0` (text-only control, giữ nguyên Baseline).

### 4.4. Quy trình fit tham số trên `dev` (0% Test Leakage)
Tất cả lưới tìm kiếm đều cố định, xác định 100% (`deterministic`), **chỉ chạy trên `dev` (`49 group_id`)** và loại trừ mẫu có `data_quality_flag == "source_label_conflict"`:
1. **`b0` (zero-label, cho `P08`):** `max(0.0, median(gray.margin))` trên các mẫu `dev` có `perturb_records` hoàn tất (nếu không cung cấp `perturb_records`, `b0 = 0.0`).
2. **`b_base` (cho `C1`):** Tìm trên lưới `[-2.50, +3.50]` bước `0.25` (25 điểm) tối đa hóa độ chính xác từng mẫu (`aAcc`) trên `dev` visual; phá hòa theo `|b_base|` nhỏ nhất.
3. **`b_vcd` (cho `Esel`, Builder Call #4):** Tìm trên cùng lưới `[-2.50, +3.50]` bước `0.25` trên các mẫu `dev` visual có `vcd_records` hoàn tất (nếu không cung cấp `vcd_records` hoặc có 0 mẫu `dev` VCD → mặc định `b_vcd = 0.0, delta = 0.0`, rơi êm về `P10_C1_O_pos`).
4. **`delta` (cho `Esel`, Builder Call #5):** Tìm trên lưới `{0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0}` bằng cách chạy **đầy đủ luồng `P13_Esel_O_pos` trên tập `dev`** (bảo toàn `v=0`, áp `O_pos` Tầng 1, mẫu `dev` nào thiếu VCD tự rơi về `C1`), tối đa hóa **`dev clean_qAcc`** (độ chính xác trọn cặp câu hỏi theo Figure 3, loại `source_label_conflict`), phá hòa theo **`delta` nhỏ nhất** (ưu tiên tiết kiệm GPU), sau đó `dev clean_aAcc` cao nhất.
   - *Lưu ý:* Nếu `delta == 0.0` thắng trên `dev` (ví dụ `SmolVLM2` trong chạy thật), `P13_Esel_O_pos` tự động gọi **0 lượt VCD** trên Test (tương đương `P10_C1_O_pos`) — bảo vệ tự nhiên chống gọi VCD vô ích.
5. **`b_pa2` (cho `P13_PA2_ocr_table`):** Tìm trên cùng lưới `[-2.50, +3.50]` bước `0.25` trên các mẫu `dev` thuộc `{"ocr", "table"}` có `pa2_records`; phá hòa theo `|b_pa2|` nhỏ nhất.
6. **Kiểm toán trung thực toàn bộ 1.129 mẫu (tùy chọn báo cáo):** Hỗ trợ hàm 5-fold Group OOF trên `dev` (chia theo `group_id`, không bao giờ xé cặp) ghép với Frozen `test` (`795`) để báo cáo đồng thời cả 2 bảng: **Frozen Test (795)** và **Full Honest (1.129 = Dev OOF + Test)**.

### 4.5. Hợp đồng dữ liệu `pa2_records.jsonl`, `routed_stage2_*.jsonl`, CLI & Web Bridge
- **Tương thích cả 2 nguồn `pa2_records.jsonl` (`validate_pa2_record`, Builder Call #6):**
  - *Định dạng chuẩn `runner.py --mode pa2`* (`mode == "pa2_ocr_grounded"`): bắt buộc đủ trường danh tính Contract A (`run_id`, `model_id`, `model_revision`, `dataset_revision`, `sample_id`, `pair_key`, `figure_key`, `set_id`, `category`, `subcategory in {"ocr", "table"}`, `visual_input in {1, 2}`, `status`, `raw_response`, `yes_no_probs`, `runtime`, `elapsed_ms`), kèm `ocr_lines_count >= 0`, `ocr_tags`, và cấm toàn bộ khóa trong `FORBIDDEN_INFERENCE_KEYS`.
  - *Định dạng Kaggle Stage 2B hiện có* (`method == "pa2_ocr_grounded_prompt"`, không có `mode`): cấm toàn bộ khóa GT, bắt buộc `sample_id`, `subcategory != "chart"` (tệp nghiên cứu Kaggle 380 dòng gồm thêm các nhóm visual phi-`chart` như `map`/`video`; router `P13_PA2_ocr_table` vẫn chỉ fit và định tuyến đúng `{"ocr", "table"}`), `visual_input in {1, 2}`, `status`, `raw_response`, `yes_no_probs` (có `margin` hữu hạn khi `completed`), `elapsed_ms >= 0`, và kiểm tra slug `model` khớp `models.json` (`get_model_spec(slug)["repo_id"] == baseline_model_id`); chỉ miễn kiểm `model_revision`/`dataset_revision`/`run_id` cho định dạng legacy Kaggle này.
- **Trích OCR toàn ảnh & Prompt `PA-2` chuẩn hóa (`model_runtime.py` + `runner.py`, Builder Call #2):**
  - Vì `ocr_results.jsonl` bỏ qua sớm nhiều câu hỏi bảng/chữ (`no_explicit_target`, `negated_question`, `multiple_targets`) và `ocr-cache` của `ocr_check.py` phóng to `2×` với ảnh có cạnh ngắn `< 400px`, `runner.py --mode pa2` **không đọc dòng OCR từ `ocr_results.jsonl`**, mà trích xuất toàn bộ dòng OCR nguyên tỷ lệ trên ảnh gốc bằng `RapidOcrBackend` (lưu cache riêng `pa2_ocr_cache/<sha256>.json` kèm kích thước gốc `{"width": W, "height": H, "lines": [...]}` để tọa độ chuẩn hóa chính xác 100%, không bị phồng `2×` làm hỏng phân biệt `SMALL_FINEPRINT`).
  - Hàm thuần `build_pa2_ocr_grounded_prompt(question, ocr_lines, image_size, max_lines=20, min_confidence=0.55)`:
    - Lọc `conf >= min_confidence` (`0.55` để giữ các ô bảng có `conf ~0.61` khớp dữ liệu Kaggle đã chạy), chuẩn hóa `bbox` về `[x1/W, y1/H, x2/W, y2/H]`, tính `h_rel = (y2 - y1) / H` và `area_rel = (x2 - x1) * (y2 - y1) / (W * H)`.
    - Gắn nhãn `[LARGE_TITLE]` (`h_rel >= 0.08`), `[BODY]` (`0.03 <= h_rel < 0.08`), `[SMALL_FINEPRINT]` (`h_rel < 0.03`), sắp xếp giảm dần theo `(area_rel, h_rel, confidence)` (khớp 100% với bản Kaggle `pa2_records.jsonl`), giới hạn tối đa `20` dòng, ép `Answer with Yes or No only.`, 0% GT.
- **Đầu ra `routed_stage2_<preset>.jsonl` & căn chỉnh với `review_pack.py` (Builder Call #3):**
  - Để `decision_tree.classify_contract_a()` chấm đúng quyết định đã hiệu chuẩn mà vẫn giữ câu trả lời thô theo `AGENTS.md`: lưu câu trả lời gốc vào `baseline_raw_response`, ghi đè `raw_response = "Yes" | "No"` theo `verified_decision` trên các mẫu visual đã qua định tuyến (giữ nguyên trên `guard_passthrough` / `degraded_passthrough`), và đặt `yes_no_probs = None` khi quyết định đã bị đổi/ghi đè (`ocr_u4_*`, `esel_selective_vcd`, `pa2_ocr_grounded_prompt`, hoặc lật nhãn bởi `C0`/`C1`).
  - Khóa `stage2_routing` chứa đầy đủ chi tiết (`preset`, `action_source`, `verified_decision`, `baseline_pred`, `cal_score`, `risk_zone`, `vcd_invoked`, `pa2_invoked`, `ocr_evidence_tier`, `guard_reason`).
  - Khóa tương thích ngược `routing_decision` ánh xạ `selected_source` về tập gọn `{"baseline", "vcd", "ocr_override", "pa2_ocr_grounded"}` (`guard`/`c0`/`c1`/`degraded` → `"baseline"`, `esel_selective_vcd` → `"vcd"`, `ocr_u4_*` → `"ocr_override"`, `pa2_ocr_grounded_prompt` → `"pa2_ocr_grounded"`).
  - Trong `review_pack.py` (Vũ): mở rộng `VALID_MITIGATION_ACTIONS` của `summarize_mitigation_checks` thêm `"pa2_ocr_grounded"` (đồng thời gắn vào kiểm tra `v0_violations` và `chart_ocr_action_violations`), và thêm hàm độc lập + subcommand CLI `summarize-u5-risk-zones` đọc trực tiếp `routed_stage2_*.jsonl` (đếm phân bố vùng `U5`; chỉ tính độ chính xác từng vùng khi truyền tùy chọn `--dataset` ở bước chấm điểm).
- **Hợp đồng CLI Stage 2 & chạy VCD chọn lọc từng phần (`mitigation_router.py` + `runner.py`, Builder Call #4):**
  - Giữ nguyên 100% các cờ CLI bắt buộc của Stage 1 khi không truyền `--stage2`.
  - Khi truyền `--stage2`: không cần `--detector`; các cờ `--vcd`, `--pa2`, `--perturb` đều **tùy chọn** (nhận đường dẫn file rõ ràng ngoài Git, không giả định thư mục cố định) và chấp nhận tập con `set(ids) <= set(baseline_ids)`. Bổ sung cờ `--export-selective-vcd-ids <path>` xuất danh sách JSON các `sample_id` cần chạy VCD (`|m_cal| <= delta`, loại `v=0` và ca đã chốt bằng `O_pos`) và tùy chọn `--u5-green-min` / `--u5-yellow-min`.
  - Trong `runner.py` (Trường): cờ `--sample-ids-file <path>` nhận danh sách JSON hoặc file text mỗi dòng 1 `sample_id`, giao với `--split`/`--splits` trước khi áp `--offset`/`--limit`, hỗ trợ `--resume`, và điều chỉnh `expected_total` trong `audit_outputs` bằng đúng số mẫu mục tiêu khi chạy `--mode pa2` hoặc `--sample-ids-file`.
- **Cầu nối Web Worker (`worker/detect_hallusion.py` + `register_web_runs.py` — CHỈ trong phạm vi Nhóm 2, Builder Call #6):**
  - `detect_hallusion.py` tự phát hiện trong `artifacts_dir` (nếu có): `stage2_mitigation_report.json` → `run_summary["stage2_mitigation"]` và `routed_stage2_default.jsonl` (ưu tiên `routed_stage2_P13_PA2_ocr_table.jsonl` → `routed_stage2_P13_Esel_O_pos.jsonl`) → `audit["stage2_mitigation"]`. Khi không có file Stage 2, trả `None` êm ái (0 lỗi, 100% tương thích ngược Stage 1).
  - `register_web_runs.py` **không đổi schema `run-bundle.json`**; chỉ ghi thêm mục thông tin `stage2_artifacts` (danh sách file Stage 2 hiện có trong `artifacts_dir`) vào `hallusion-artifacts.json`.

---

## 5. Phân chia sở hữu file & Commit cho 3 thành viên (trên `feat/hallusionbench`)

Mọi thay đổi tuân thủ nghiêm ngặt ranh giới sở hữu file trong `GEMINI.md`; trước khi code, cả 3 người đều `git pull --rebase origin feat/hallusionbench` (đồng bộ mốc `5ff75a6`):

| Thành viên | File sở hữu được phép sửa | Hạng mục triển khai Stage 2 | Unit test & kiểm chứng bắt buộc |
|---|---|---|---|
| **Nguyễn Thành Trung** *(Nhóm trưởng)* | `worker/hallusion/schemas.py`, `worker/hallusion/mitigation_router.py`, `worker/detect_hallusion.py`, `worker/hallusion/register_web_runs.py`, `worker/tests/test_hallusion_core.py`, `docs/HALLUSIONBENCH_WEB_CONTRACT.md`, `docs/HALLUSIONBENCH_FINAL_REPORT.md` | - Thêm `validate_pa2_record` vào `schemas.py`<br>- Xây dựng Stage 2 Option A engine (4 preset `P08/P10/P13/P13+PA2_ocr_table`, fit Dev 100%, 5-fold group OOF audit, `U5` Risk Gate, CLI `--stage2`) trong `mitigation_router.py`<br>- Phơi bày `stage2_mitigation` trong `detect_hallusion.py` và cập nhật `register_web_runs.py`<br>- Tái sinh artifact Stage 2 cho 3 model thật (ngoài Git) & cập nhật báo cáo tổng kết v2 + Web Contract | `python -m unittest worker/tests/test_hallusion_core.py -v` + full suite (`worker/tests`, `d05/tests`, `npm test`, `npm run build`, `python -m worker contracts/examples/premise-demo.json`) |
| **Lê Huy Trường** *(Runtime / VCD / Qwen3)* | `worker/hallusion/model_runtime.py`, `worker/hallusion/runner.py`, `worker/tests/test_hallusion_runtime.py`, `docs/HALLUSIONBENCH_QWEN3_SUMMARY.md` | - Thêm `build_pa2_ocr_grounded_prompt` (sắp xếp `LARGE_TITLE`/`BODY`/`SMALL_FINEPRINT`, max 20 dòng, 0 GT) vào `model_runtime.py`<br>- Thêm `--mode pa2` (chỉ `ocr`/`table`, `v in {1,2}`, `0 chart`, `0 v=0`, đọc OCR cache/JSONL) và cờ `--sample-ids-file` (hỗ trợ chạy Selective VCD chỉ trên tập ứng viên) vào `runner.py`<br>- Sửa nhãn Stage 1 vs Stage 2A (`P13`) & bổ sung bảng `P13 + PA-2` trong `docs/HALLUSIONBENCH_QWEN3_SUMMARY.md` | `python -m unittest worker/tests/test_hallusion_runtime.py -v` (test 0 chart, 0 v=0, 0 GT, resume, truncation, selective sample-id filtering) |
| **Nguyễn Tấn Vũ** *(Detector / OCR / Phi-4)* | `worker/hallusion/ocr_check.py`, `worker/hallusion/review_pack.py`, `worker/tests/test_hallusion_detect.py`, `docs/HALLUSIONBENCH_PHI4_DETECT_SUMMARY.md` | - Export hàm thuần `classify_ocr_evidence_tier(ocr_row, parsed_base)` (`structural_positive` / `entity_positive` / `negative_absence` / `none`, 0 GT, 0 chart, không sửa `detect_ocr()`) trong `ocr_check.py`<br>- Mở rộng `VALID_MITIGATION_ACTIONS` thêm `pa2_ocr_grounded` (với guard `v=0` & `chart`) + thêm `summarize_u5_risk_zones` và CLI `summarize-u5-risk-zones` trong `review_pack.py`<br>- Cập nhật bảng Stage 2 `P13` / `P13+PA2` + phân tích độ chính xác từng vùng `U5` cho Phi-4 trong `docs/HALLUSIONBENCH_PHI4_DETECT_SUMMARY.md` | `python -m unittest worker/tests/test_hallusion_detect.py -v` (test khóa chéo trực tiếp `detect_ocr()` → `classify_ocr_evidence_tier()` kể cả ca bẫy Shawshank, anti-leakage Stage 2, U5 summary) |

**Thứ tự tích hợp mượt giữa 3 thành viên (tránh xung đột):**
1. Vũ (hoặc định nghĩa trước giao diện hàm `classify_ocr_evidence_tier`) & Trường (`build_pa2_ocr_grounded_prompt` + `runner.py --mode pa2`) có thể code **song song ngay lập tức** vì nằm trên các file hoàn toàn tách biệt.
2. Trung triển khai `schemas.py` + `mitigation_router.py` (dùng `classify_ocr_evidence_tier` từ `ocr_check.py`, kèm fallback rõ ràng nếu import hoặc chạy độc lập) + `detect_hallusion.py` + cập nhật báo cáo sau khi cả 3 merge xong trên `feat/hallusionbench`.

---

## 6. Phần để lại cho bước lập kế hoạch & cài đặt (Left to the Builder)

- Chi tiết định dạng bảng Markdown trong `stage2_mitigation_report.md` và danh sách tên cờ CLI phụ (miễn giữ 100% tương thích ngược với các CLI flag Stage 1 của `mitigation_router.py`).
- Chi tiết cấu trúc hàm nội bộ (helper chia fold `5-fold group OOF`, helper tính `McNemar exact two-sided p`, `BalAcc`, `MCC`).
- Tổ chức test fixture nhẹ trên CPU cho toàn bộ test mới (không phụ thuộc GPU hay ảnh thật trong `artifacts/`).
