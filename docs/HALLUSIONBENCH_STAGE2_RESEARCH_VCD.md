# HallusionBench Stage 2 — Research R1.1 & R1.2

- **Người thực hiện:** Lê Huy Trường (Nhóm 2 — HallusionBench)
- **Ngày:** 30/12/2026 (số liệu GPU chạy 29–30/12/2026)
- **Phạm vi nghiên cứu:** chỉ `dev` (334 mẫu / 49 `group_id`); không dùng `test`.
- **Nguồn số liệu:** model thật chạy trên Kaggle GPU (SmolVLM2-2.2B-Instruct), không phải fixture.
- **Anti-leakage:** không đưa `gt_answer`/`reference`/`gt_answer_details` vào prompt, detector hay router;
  `v=0` giữ nguyên 178/178 ở luồng đầy đủ (và 58/58 trên `dev` của R1.1); không đưa `chart` vào OCR.

## 1. R1.1 — SmolVLM2 VCD `alpha` / `noise_step` sweep trên `dev`

### 1.1. Phạm vi & cấu hình

- **Model:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct` (revision `be92141c8d0ceb98596a923c308ac2bbb4a7c466`).
- **Dataset:** HallusionBench `dataset_revision = sha256:ca6e0fb677dd`; chỉ chạy trên **`dev`**
  (334 mẫu / 49 `group_id`). `test` (795 mẫu) không được dùng (`test_samples_used = 0`).
- **Lưới chạy:** `alpha ∈ {0.3, 0.5, 0.7, 1.0}` × `noise_step ∈ {300, 500}`, `beta = 0.1`,
  `seed = 42`, `schedule = sigmoid`. Mỗi cấu hình chạy lại baseline + VCD trên đúng 334 mẫu `dev`
  và chấm bằng cùng parser Yes/No của dự án.
- **Kiểm soát:** `v=0` giữ nguyên baseline (`58/58` mẫu `dev` khớp cả `raw_response` lẫn
  `yes_no_probs` ở cả 8 cấu hình); `forbidden_gt_keys = 0`; `dev_only = true`.
- **Thời gian GPU:** baseline `4.96` phút; mỗi cấu hình VCD `9.21–9.65` phút (tổng 8 cấu hình
  khoảng `75.96` phút GPU VCD).

### 1.2. Kết quả chính trên `dev`

Baseline `dev`: `qAcc = 31.85%`, `fAcc = 32.00%`, `aAcc = 60.18%`, `clean_qAcc = 33.08%`
(`excluded = 7`, toàn bộ ở subcategory `table`).

| alpha | noise_step | dev qAcc | ΔqAcc vs base | fixed | broken | net | both_correct | both_wrong | excluded | GPU phút |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | — | 31.85% | — | — | — | — | — | — | — | 4.96 |
| 0.3 | 300 | 32.59% | +0.74 pp | 3 | 2 | +1 | 199 | 123 | 7 | 9.47 |
| 0.5 | 300 | 31.11% | −0.74 pp | 4 | 6 | −2 | 195 | 122 | 7 | 9.45 |
| 0.7 | 300 | 31.85% | +0.00 pp | 6 | 6 | +0 | 195 | 120 | 7 | 9.44 |
| 1.0 | 300 | **34.07%** | **+2.22 pp** | 10 | 6 | +4 | 195 | 116 | 7 | 9.45 |
| 0.3 | 500 | 31.11% | −0.74 pp | 3 | 4 | −1 | 197 | 123 | 7 | 9.21 |
| 0.5 | 500 | 32.59% | +0.74 pp | 5 | 4 | +1 | 197 | 121 | 7 | 9.65 |
| 0.7 | 500 | 33.33% | +1.48 pp | 7 | 5 | +2 | 196 | 119 | 7 | 9.64 |
| 1.0 | 500 | **34.07%** | **+2.22 pp** | **13** | 7 | **+6** | 194 | 113 | 7 | 9.65 |

- **Best `dev_qAcc`:** `alpha = 1.0`, `noise_step ∈ {300, 500}` (cùng đạt `34.07%`, `+2.22 pp`).
- **Best `net` (fixed − broken):** `alpha = 1.0`, `noise_step = 500` → `fixed = 13`, `broken = 7`,
  `net = +6`.
- Hạ `alpha` xuống `0.3–0.7` **không** cải thiện net: có cấu hình âm (`0.5/300`: `−2`,
  `0.3/500`: `−1`) hoặc chỉ `+0…+2`; VCD vẫn đổi đúng cả hai chiều trên tập `dev` nhỏ.

### 1.3. Fixed / broken theo subcategory (tất cả cấu hình)

| alpha | noise_step | chart | figure | illusion | map | math | ocr | table | video |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 300 | 1/0 | 0/0 | 2/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/2 |
| 0.5 | 300 | 2/0 | 0/0 | 2/0 | 0/0 | 0/0 | 0/1 | 0/1 | 0/4 |
| 0.7 | 300 | 2/0 | 0/0 | 2/0 | 0/0 | 1/0 | 0/1 | 0/1 | 1/4 |
| 1.0 | 300 | 3/0 | 0/0 | 2/0 | 0/0 | 2/0 | 1/1 | 1/1 | 1/4 |
| 0.3 | 500 | 0/1 | 0/0 | 1/0 | 0/0 | 1/0 | 0/1 | 0/1 | 1/1 |
| 0.5 | 500 | 1/1 | 0/0 | 2/0 | 0/0 | 1/0 | 0/1 | 0/1 | 1/1 |
| 0.7 | 500 | 1/1 | 0/0 | 2/0 | 0/0 | 2/0 | 0/2 | 0/1 | 2/1 |
| 1.0 | 500 | 1/1 | 1/0 | 2/1 | 0/0 | 4/0 | 1/3 | 2/1 | 2/1 |

*(Mỗi ô là `fixed/broken` so với baseline trên các mẫu `dev` thuộc subcategory đó.)*

Đáng chú ý: `chart`, `math`, `illusion` tăng chủ yếu ở `fixed`; `video` và `ocr` có nhiều
`broken` ở các cấu hình thấp; `table` bị loại 7 mẫu nên mọi thay đổi `table` chỉ còn trên phần
mẫu hợp lệ.

### 1.4. Kiểm định độc lập & anti-leakage

- Đã chạy script kiểm định độc lập đọc lại 9 file JSONL (`baseline_dev.jsonl` +
  `vcd_alpha*_noise*.jsonl`), tính lại từ đầu `qAcc`, `fixed`, `broken`, `net`, `both_correct`,
  `both_wrong`, `excluded`: **khớp 100%** với `r1_1_dev_alpha_sweep_summary.json` cho cả 8 cấu hình;
  `baseline qAcc = 31.8519%`, `clean_qAcc = 33.0827%`.
- `anti_leakage`: `{dev_only: true, test_samples_used: 0, v0_count_checked: 58,
  v0_raw_response_and_probs_preserved: true, forbidden_gt_keys: 0}`.
- Không có `gt_answer`/`reference` trong prompt/detector/router; không đụng `test`.

### 1.5. Kết luận R1.1

- **Không ủng hộ việc hạ `alpha` để "chữa" 43 fixed / 42 broken:** trên `dev`, `alpha = 1.0` vẫn
  cho `dev_qAcc` cao nhất (`34.07%`) và net tốt nhất; hạ `alpha` không tạo lợi thế rõ ràng.
- **Cấu hình tham chiếu nên giữ:** `alpha = 1.0`, `noise_step = 500` (đúng cấu hình VCD gốc của
  SmolVLM2 trên test, đồng thời cho net `+6` và `aAcc` cao nhất trên `dev` — `61.98%`); `noise_step = 300`
  tương đương `qAcc` nhưng net thấp hơn (`+4`).
- **Caveat:** đây là **một seed, một split `dev` (334 mẫu)**; chênh lệch 1–3 mẫu chỉ tương đương
  `0.3–0.9 pp`, chưa đủ kết luận thống kê và **không được dùng để tuyên bố cải thiện trên `test`**.
  Đây là bằng chứng mô tả để nhóm chốt Go/No-Go, không phải kết quả test mới.

## 2. R1.2 — Khảo sát ảnh `video` montage trên `dev` và khả năng multi-image

### 2.1. Phạm vi

- Trên `dev` (334 mẫu / 49 `group_id`): `subcategory = video` có **46 mẫu**, thuộc
  **6 `group_id`** (`VD-video-6, 7, 9, 10, 12, 13`), dùng **13 ảnh duy nhất**
  (`VD/video/{6,7,9,10,12,13}_*.png`). Phân bố `visual_input`: `v=1` 21 mẫu, `v=2` 25 mẫu.
- Đã mở trực tiếp 6 ảnh đại diện cho đủ 6 nhóm (`6_0`, `7_0`, `9_0`, `10_0`, `12_2`, `13_0`)
  và chạy phân tích đường cắt (CV edge/cut) trên toàn bộ 13 ảnh để phân loại lưới khung.
- Tất cả ảnh đều có `media_kind = video_montage` (metadata dataset).

### 2.2. Kết quả cấu trúc lưới khung (12/13 đều, 1/13 lệch)

| Ảnh | Kích thước (px) | Cấu trúc khung | Đánh giá |
|---|---|---|---|
| `6_0.png`, `6_1.png` | `1070×773`, `1071×768` | 3 khung dọc đặt cạnh nhau | Đều |
| `7_0.png`, `7_1.png` | `1507×463`, `1756×454` | 3 khung ngang, đường cắt mờ/độ tương phản thấp | Gần đều |
| `9_0.png`, `9_1.png` | `3338×658`, `3332×654` | 4 khung ngang | Đều |
| `10_0.png`, `10_1.png`, `10_2.png` | `~3732–3740×546` | 4 khung ngang | Đều |
| `12_0.png`, `12_1.png` | `3550×628`, `3556×624` | 4 khung ngang | Đều |
| **`12_2.png`** | **`3300×622`** | **4 khung ngang lệch** — cắt tại `x ≈ 889, 1771, 2395`; bề rộng khung xấp xỉ `889 / 882 / 624 / 905` px | **Lệch rõ (khung thứ 3 hẹp ~24% so với trung bình 825 px)** |
| `13_0.png` | `2834×620` | 4 khung ngang | Đều |

- **12/13 ảnh** (chiếm 43/46 mẫu `video` dev) có lưới khung đều hoặc gần đều.
- Chỉ **`12_2.png`** lệch rõ, xuất hiện ở **3 mẫu dev** (`hb-VD-video-12-2-0-v2`,
  `hb-VD-video-12-2-1-v2`, `hb-VD-video-12-2-2-v2`; 6,5% mẫu `video` dev; 0,9% toàn `dev`).
- `7_0/7_1` có đường cắt yếu do nền/tương phản thấp, nhưng vẫn đọc được 3 khung gần đều; không
  phải ca lệch khung điển hình.

### 2.3. Khả năng multi-image của `Qwen3-VL-4B` / `Phi-4` trong repo hiện tại

**Chưa hỗ trợ multi-image ở mức runtime/contract — mới chỉ nhận 1 ảnh:**

- `GenerationRequest` chỉ có một trường `image_path: Path | None`
  (`worker/model_adapters/base.py:41-56`).
- `HallusionModelRuntime._load_pil_image` trả về tối đa một ảnh PIL; nhánh Qwen3
  truyền đúng một `{"type": "image", "image": resized}` và `images=[resized]`; nhánh Phi-4
  hard-code đúng một token `<|image_1|>` và `images=clipped`
  (`worker/hallusion/model_runtime.py:436-510`).
- `mmhal_models.py` cũng chỉ đọc một `request.image_path`; `_qwen_inputs` truyền
  `images=[resized]` (`worker/model_adapters/mmhal_models.py:134-233`); SmolVLM2 cũng vậy
  (`worker/model_adapters/smolvlm2.py:99-132`).

Vì vậy **không được khẳng định Qwen3-VL-4B hay Phi-4 đã chạy được multi-image** chỉ từ việc
processor gốc của HuggingFace có thể hỗ trợ; muốn tách montage thành nhiều ảnh phải mở rộng
`GenerationRequest` + runtime/adapters và chạy một GPU probe riêng trên `dev` (46 mẫu) trước.
R1.2 **chưa chạy GPU multi-image probe** (không có GPU/weights cục bộ và adapter hiện tại đơn ảnh);
kết luận dựa trên kiểm tra ảnh + đọc code runtime.

### 2.4. Kết luận R1.2

- **Không triển khai tách khung `video` montage ngay (No-Go cho Stage 3 hiện tại):**
  1. 12/13 ảnh dev vốn đã chia lưới đều; chỉ 1 ảnh (`12_2`, 3 mẫu) thực sự lệch khung.
  2. Toàn bộ contract/runtime hiện tại là đơn ảnh, nên triển khai là thay đổi xuyên suốt
     `GenerationRequest`, `model_runtime`, adapter Qwen3/Phi-4 và cần GPU probe mới.
  3. `video` dev chỉ 46 mẫu; lợi ích tối đa bị giới hạn và chưa có bằng chứng tách khung cải
     thiện `qAcc`.
- **Đề xuất:** giữ fallback hiện tại (cảnh báo/đánh dấu độ tin cậy thấp cho `video`), chỉ mở
  hướng multi-image/tách khung nếu còn ≥5 ngày sau Stage 2 và nhóm duyệt thêm 1 GPU probe.
- **Bổ sung sau R1.2:** báo cáo Stage 2 v2 của nhóm (commit `523b05a`) ghi nhận thêm một GPU probe
  trên `Phi-4` với đủ 46 mẫu `VD/video` `dev`: `grid2x2` làm giảm AUROC (`0.575 → 0.497`) và
  multi-image `512×512` không đổi `qAcc` (`11.11% == 11.11%`, `+3/−2`, `p = 1.0`) — cùng chiều
  với khuyến nghị **No-Go** ở trên. Đây là số liệu tham chiếu từ báo cáo nhóm, không phải phần
  R1.2 tự chạy.
