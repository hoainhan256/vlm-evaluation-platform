# HallusionBench — Phi-4 Evaluation, Detector, and 70-Case Review Pack Summary

Tài liệu này tổng hợp kết quả CPU hậu kỳ cho `microsoft/Phi-4-multimodal-instruct`
(revision `93f923e1a7727d1c4f446756212d9d3e8fcc5d81`) trên HallusionBench. Tất cả số liệu
dưới đây là **số liệu tổng hợp** từ các file kết quả nằm ngoài Git (`artifacts/`); tài liệu
không chứa ảnh dataset, bản ghi thô, câu trả lời từng mẫu hay đáp án chuẩn từng mẫu.

- **Dataset:** HallusionBench, 1.129 mẫu; `splits_v1.json` với `seed=42`, `dev_ratio=0.30`
  (334 dev / 795 test, chia theo nhóm `set_id` để chống rò rỉ nhóm).
- **Protocol chấm:** parser Yes/No xác định của dự án (alternative rule-based scoring).
- **Đầu vào GPU:** `baseline_records.jsonl` (1.129 dòng), `perturb_records.jsonl` (951 dòng),
  `vcd_records.jsonl` (1.129 dòng).
- **OCR:** RapidOCR (`rapidocr-onnxruntime==1.2.3`), chạy dưới dạng cache-only verify.
  Bộ cache ban đầu có 15/54 JSON cần cho 127 dòng OCR/table; 39 ảnh còn thiếu được làm ấm
  bằng đúng backend RapidOCR 1.2.3 và cùng tiền xử lý 2x Lanczos trước khi chạy
  `ocr_verify --cache-only --align-sha-to-disk`.

## 1. Kết quả Baseline

### 1.1. Accuracy

| Metric | Tất cả mẫu | Clean (loại lỗi format/control) |
|---|---:|---:|
| `aAcc` | 59.52% (`0.595217`) | 60.27% (`0.602691`) |
| `fAcc` | 30.92% (`0.309249`) | 33.24% (`0.332370`) |
| `qAcc` | 24.78% (`0.247788`) | 25.22% (`0.252232`) |

| Đơn vị được chấm | All | Clean |
|---|---:|---:|
| Câu hỏi (`scored_questions`) | 1.129 | 1.115 |
| Figure (`scored_figures`) | 346 | 346 |
| Cặp đầy đủ (`scored_complete_pairs`) | 452 | 448 |
| Cặp thiếu bị bỏ qua | 3 | 7 |

Theo split: `qAcc` dev = 32.59%, test = 21.45% (all-metrics).

### 1.2. Chẩn đoán nguyên nhân (Cause)

| Cause | All count | All rate | Clean count | Clean rate |
|---|---:|---:|---:|---:|
| `Correct` | 672 | 60.22% | 672 | 60.27% |
| `LH` | 101 | 9.05% | 100 | 8.97% |
| `VI` | 175 | 15.68% | 175 | 15.70% |
| `Mix` | 168 | 15.05% | 168 | 15.07% |

Loại trừ kỹ thuật/dữ liệu:

| Nhóm loại trừ | Số lượng |
|---|---:|
| `technical_error` | 0 |
| `format_violation` | 13 |
| `incomplete_control_pair` | 0 |
| `source_label_conflict` | 1 |

## 2. Detector D1 — Bất biến `v=1` so với `v=2`

| Nhóm | TP | FP | TN | FN | Excluded | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gt_label_changed` | 250 | 6 | 66 | 16 | 5 | 0.9766 | 0.9398 | 0.9579 |
| `gt_label_preserved` | 39 | 27 | 0 | 12 | 34 | 0.5909 | 0.7647 | 0.6667 |
| **Overall** | **289** | **33** | **66** | **28** | **39** | **0.8975** | **0.9117** | **0.9045** |

Loại trừ của D1: 39 cặp `uncertain` (lý do gồm `excluded_cause_label`: 6,
`incomplete_or_error_pair`: 3, `uncertain_detector`: 39; một cặp có thể có nhiều lý do).
D1 phát hiện tốt khi ground-truth đổi giữa `v=1` và `v=2` (F1 0.9579), nhưng còn báo nhầm
trên cặp giữ nguyên nhãn (FP 27/66).

## 3. Detector D2 — Độ nhạy cảm biến đổi visual & AUROC

D2 dùng các tín hiệu từ ảnh gốc, ảnh xám (`gray`) và ảnh hoán đổi (`swap`):
`score_gray`, `score_swap`, `score_comb`, `score_conf_weighted`. Bảng dưới đây là AUROC
theo từng cut, mức strictness và split (số dương tính / tổng trong ngoặc):

| Cut | Mức | Split | `score_gray` | `score_swap` | `score_comb` | `score_conf_weighted` |
|---|---|---|---:|---:|---:|---:|
| `LH vs non-LH` | strict | test | 0.6534 | 0.6352 | 0.6407 | **0.6662** |
| `LH vs non-LH` | strict | overall | 0.5697 | 0.5784 | 0.5653 | 0.5912 |
| `LH vs non-LH` | inclusive | test | 0.5938 | 0.5579 | 0.5757 | 0.5695 |
| `LH vs non-LH` | inclusive | overall | 0.5815 | 0.5469 | 0.5637 | 0.5559 |
| `LH vs VI` | strict | test | 0.6190 | 0.5951 | 0.5951 | **0.6598** |
| `LH vs VI` | strict | overall | 0.5136 | 0.5281 | 0.5034 | 0.5837 |
| `LH vs VI` | inclusive | test | 0.5348 | 0.4940 | 0.5025 | 0.5404 |
| `LH vs VI` | inclusive | overall | 0.5098 | 0.4720 | 0.4796 | 0.5368 |

Số dương tính trên test: `LH vs non-LH` strict = 23/667, inclusive = 154/667;
`LH vs VI` strict = 23/154, inclusive = 154/285. Trên overall lần lượt là 33/937, 201/937,
33/208, 201/376. Loại trừ: `format_violation` 13, `dataset_issue` 1, các nhóm khác 0.

> Diễn giải: AUROC của D2 trên Phi-4 chỉ cao hơn mức ngẫu nhiên vừa phải; trên test split,
> `score_conf_weighted` tốt nhất (0.6662 cho `LH vs non-LH`, 0.6598 cho `LH vs VI`).

## 4. OCR v2 — Kiểm chứng cache & anti-leakage

`ocr_verify` chạy `real_data`, `passed = true`, `deterministic = true`,
`anti_leakage_passed = true`, `chart_evaluated = 0`, `v0_evaluated = 0`,
`out_of_scope_evaluated = 0`.

| Trạng thái (toàn bộ 1.129 dòng) | Số lượng |
|---|---:|
| `skipped` | 874 |
| `uncertain` | 141 |
| `excluded` | 13 |
| `evaluated` | 101 |

Trong 255 dòng `ocr` + `table` có visual (`visual_input` 1 hoặc 2):

| Lý do / trạng thái | Số lượng |
|---|---:|
| `no_explicit_target` | 115 |
| `evaluated` | 101 |
| `format_violation` | 13 |
| `no_confident_ocr_evidence` | 12 |
| `cross_script_ocr_uncertain` | 12 |
| `numeric_range_ambiguous` | 2 |

Kết quả claim & phát hiện mâu thuẫn OC:

| Metric | Giá trị |
|---|---:|
| `evaluated` | 101 |
| `claim_correct` | 87 (86.14%) |
| `claim_wrong` | 14 |
| TP / FP / TN / FN | 19 / 11 / 68 / 3 |
| Precision | 63.33% |
| Recall | 86.36% |
| F1 | 73.08% |

Theo subcategory:

| Subcategory | Evaluated | Claim correct | Claim wrong | Claim accuracy | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ocr` | 83 | 69 | 14 | 83.13% | 19 | 11 | 50 | 3 |
| `table` | 18 | 18 | 0 | 100.00% | 0 | 0 | 18 | 0 |

14 trường hợp lệch claim đều rơi vào `ocr`, tập trung ở tokenization/dấu câu, thực thể bị
cắt một phần hoặc OCR đọc tách dòng — không phải lỗi bảng. Toàn bộ 18 ca `table` khớp claim.

## 5. p_hallucination — Trọng số và hiệu chuẩn

Mô hình phân loại 4 lớp `Correct` / `LH` / `VI` / `Mix` được fit trên **dev** bằng
`newton_irls` (L2 = 1.0, hội tụ ở 5 vòng cho `single_sample`, 6 vòng cho `paired_audit`).
`conf_orig` và biến động xác suất `gray`/`swap` là đặc trưng chung; `single_sample` thêm
`ocr_conflict_signal`, còn `paired_audit` thêm cả `d1_invariant_flag`.

### 5.1. Trọng số mô hình

`single_sample` (270 mẫu train; Correct 179, LH 10, VI 44, Mix 37):

| Feature | Correct | LH | VI | Mix |
|---|---:|---:|---:|---:|
| `conf_orig` | 0.2601 | 0.0241 | -0.3135 | 0.0293 |
| `delta_p_gray` | -0.0445 | -0.1221 | 0.4994 | -0.3328 |
| `delta_p_swap` | -0.1402 | 0.2950 | -0.4704 | 0.3157 |
| `delta_margin_gray` | 0.3341 | 0.4486 | -0.9262 | 0.1435 |
| `delta_margin_swap` | 0.3035 | 0.0523 | 0.0921 | -0.4479 |
| `ocr_conflict_signal` | **-0.0733** | **0.2355** | **-0.4232** | **0.2610** |

`paired_audit` (250 mẫu train; Correct 164, LH 10, VI 41, Mix 35):

| Feature | Correct | LH | VI | Mix |
|---|---:|---:|---:|---:|
| `conf_orig` | 0.2411 | 0.0803 | -0.3037 | -0.0177 |
| `delta_p_gray` | -0.1196 | -0.0002 | 0.4480 | -0.3281 |
| `delta_p_swap` | -0.1303 | 0.3307 | -0.4081 | 0.2078 |
| `delta_margin_gray` | 0.4333 | 0.3879 | -0.9298 | 0.1086 |
| `delta_margin_swap` | 0.2218 | -0.0409 | 0.1187 | -0.2995 |
| `ocr_conflict_signal` | **0.0106** | **0.2206** | **-0.5938** | **0.3627** |
| `d1_invariant_flag` | -0.9782 | 0.4305 | -0.1296 | 0.6772 |

Intercept và ngưỡng:

| Mode | Intercepts (Correct, LH, VI, Mix) | High threshold | Low threshold |
|---|---|---:|---:|
| `single_sample` | 1.6767, -1.2514, -0.2948, -0.1306 | 0.2515 | 0.2325 |
| `paired_audit` | 1.8885, -1.3516, -0.1093, -0.4277 | 0.3011 | 0.2248 |

Trọng số `ocr_conflict_signal` đều **khác 0** ở cả hai mode; `d1_invariant_flag` có trọng số
âm mạnh nhất ở lớp `Correct` và dương ở `LH`/`Mix` trong `paired_audit`.

### 5.2. Đánh giá trên Test

| Mode | Tổng | Scored | Excluded (format / missing evidence) | Positive | AUROC | AUPRC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_sample` | 795 | 667 | 128 (8 / 120) | 285 | 0.6637 | 0.5168 | 0.2310 | 0.1158 |
| `paired_audit` | 795 | 644 | 151 (8 / 143) | 277 | **0.7310** | **0.5879** | **0.2075** | **0.0832** |

Phân bố cause trên test (single / paired): `Correct` 382 / 367, `LH` 23 / 19,
`VI` 131 / 128, `Mix` 131 / 130. Dự đoán cause của detector rất thận trọng:
`uncertain` chiếm 421/667 ở `single_sample` và 373/644 ở `paired_audit`,
`Correct` 160/183, `VI` 77/71, `Mix` 9/17. Thêm tín hiệu D1 giúp `paired_audit`
cải thiện AUROC (+0.0673), AUPRC (+0.0711), Brier (-0.0236) và ECE (-0.0326) so với
`single_sample`.

## 6. VCD — Baseline so với VCD

Cấu hình VCD: `schedule=sigmoid`, `alpha=1.0`, `beta=0.1`, `noise_step=500`, `seed=42`;
áp dụng cho 951 mẫu visual và bỏ qua 178 mẫu `v=0`.

### 6.1. Accuracy trước/sau VCD

| Metric | Baseline | VCD | Delta |
|---|---:|---:|---:|
| `qAcc` | 24.78% | 28.76% | **+3.98 pp** |
| `fAcc` | 30.92% | 33.53% | +2.60 pp |
| `aAcc` | 59.52% | 61.65% | +2.13 pp |
| `clean_qAcc` | 25.22% | 29.24% | +4.02 pp |
| `clean_fAcc` | 33.24% | 36.13% | +2.89 pp |
| `clean_aAcc` | 60.27% | 62.42% | +2.15 pp |

### 6.2. Cause (clean denominator)

| Cause | Baseline | VCD | Delta (count) | Delta (rate) |
|---|---:|---:|---:|---:|
| `Correct` | 672 | 696 | +24 | +2.15 pp |
| `LH` | 100 | 97 | -3 | -0.27 pp |
| `VI` | 175 | 173 | -2 | -0.18 pp |
| `Mix` | 168 | 149 | -19 | -1.70 pp |

`technical_error` giữ nguyên 0; `format_violation` giữ nguyên 13 ở cả baseline và VCD.

### 6.3. Chuyển đổi & phân rã

- **Question level:** fixed = 50, broken = 26, both_correct = 646, both_wrong = 394,
  excluded = 13.
- **Pair level (`qAcc`):** fixed = 24, broken = 6, both_correct = 106, both_wrong = 311,
  incomplete_or_error = 8.

| Nhóm | Baseline `qAcc` | VCD `qAcc` | Delta `qAcc` | Delta `aAcc` |
|---|---:|---:|---:|---:|
| Category `VD` | 22.63% | 26.64% | +4.01 pp | +1.18 pp |
| Category `VS` | 28.09% | 32.02% | +3.93 pp | +3.16 pp |
| `chart` | 38.16% | 42.11% | +3.95 pp | +3.40 pp |
| `figure` | 38.46% | 38.46% | 0.00 pp | -2.50 pp |
| `illusion` | 16.67% | 25.00% | +8.33 pp | +2.78 pp |
| `map` | 18.75% | 18.75% | 0.00 pp | +2.08 pp |
| `math` | 18.52% | 22.22% | +3.70 pp | +2.78 pp |
| `ocr` | 35.71% | 44.29% | +8.57 pp | +4.12 pp |
| `table` | 27.91% | 30.23% | +2.33 pp | +1.94 pp |
| `video` | 4.55% | 4.55% | 0.00 pp | 0.00 pp |
| Split `dev` | 32.59% | 36.30% | +3.70 pp | +1.50 pp |
| Split `test` | 21.45% | 25.55% | +4.10 pp | +2.39 pp |

VCD cải thiện rõ ở `ocr`, `illusion` và `chart`; `figure` có `qAcc` không đổi nhưng
`aAcc` giảm 2.50 pp.

## 7. Gói rà tay 70 ca

Lệnh xuất: `python -m worker.hallusion.review_pack export` trên baseline Phi-4 và dự đoán
`detector_single_sample.jsonl`, với `--target 70 --minimum 50 --maximum 80 --seed 42`.
Cách chọn: chỉ lấy **test split**, subcategory `ocr`/`table`, `visual_input` 1 hoặc 2;
chọn theo **trọn nhóm `set_id`** (không tách nhóm), cân bằng subcategory, `visual_input`,
risk band, cờ detector và kích thước nhóm bằng thứ tự xác định theo seed.

| Chỉ tiêu | Giá trị |
|---|---:|
| Tổng số dòng | 70 |
| Số nhóm `set_id` | 11 |
| `ocr` / `table` | 34 / 36 |
| `visual_input` 1 / 2 | 30 / 40 |
| Risk band high / medium / low | 31 / 4 / 35 |
| Dòng bị gắn cờ bởi detector | 18 |

| Kiểm tra | Kết quả |
|---|---|
| Bounds `target=70`, `minimum=50`, `maximum=80` | `exact_target=true`, `below_minimum=false`, `above_maximum=false` |
| Lệch quota subcategory | `ocr: -1`, `table: +1` |
| Bỏ qua khi chọn | `excluded_prediction`: 8, `not_test`: 334, `subcategory_out_of_scope`: 568, `visual_input_out_of_scope`: 50 |

Các file được xuất vào thư mục ngoài Git `artifacts/hallusion/review-pack-70/`:
`manual_review_70.csv` (bản trống gửi Trường), `manual_review_70.jsonl`, và
`manual_review_selection.json`. Vũ sao chép thành `manual_review_70_vu.csv` và tự chấm độc
lập trước khi gửi Trung chạy `review_pack compare` (Cohen's Kappa) và `review_pack score`.

## 8. Lệnh tái lập & kiểm tra

Các bước chính đã chạy trên dữ liệu thật (đường dẫn rút gọn; `$M` là thư mục kết quả Phi-4
ngoài Git):

```powershell
python -m worker.hallusion.ocr_verify --dataset ... --image-root ... --cache-dir ... `
  --baselines "$M\baseline_records.jsonl" --cache-only --align-sha-to-disk `
  --write-ocr-results --report-out "$M\ocr_verify_report.json"

python -m worker.hallusion.decision_tree --baseline "$M\baseline_records.jsonl" `
  --dataset ... --splits ... --output "$M\cause_labels.jsonl" `
  --summary-out "$M\decision_tree_summary.json"
python -m worker.hallusion.decision_tree --baseline "$M\vcd_records.jsonl" `
  --dataset ... --splits ... --output "$M\vcd_cause_labels.jsonl" `
  --summary-out "$M\vcd_decision_tree_summary.json"

python -m worker.hallusion.d1_invariance --baseline "$M\baseline_records.jsonl" `
  --output "$M\d1_results.jsonl" --causes "$M\cause_labels.jsonl" `
  --evaluation-output "$M\d1_eval.json"
python -m worker.hallusion.d2_sensitivity --baseline "$M\baseline_records.jsonl" `
  --perturb "$M\perturb_records.jsonl" --output "$M\d2_signals.jsonl" `
  --causes "$M\cause_labels.jsonl" --splits ... --evaluation-output "$M\d2_eval.json"

# prob_detector: fit -> predict -> evaluate cho cả single_sample và paired_audit
# (single_sample dùng --ocr; paired_audit dùng --ocr và --d1)
python -m worker.hallusion.vcd_report --baseline "$M\baseline_records.jsonl" `
  --vcd "$M\vcd_records.jsonl" --dataset ... --splits ... `
  --output "$M\vcd_report.json" --markdown-out "$M\vcd_report.md"
python -m worker.hallusion.bundle_export --baseline "$M\baseline_records.jsonl" `
  --causes "$M\cause_labels.jsonl" --detector "$M\detector_single_sample.jsonl" `
  --detector-mode single_sample --output "$M\run_bundle_single_sample.json"
python -m worker.hallusion.bundle_export --baseline "$M\baseline_records.jsonl" `
  --causes "$M\cause_labels.jsonl" --detector "$M\detector_paired_audit.jsonl" `
  --detector-mode paired_audit --output "$M\run_bundle_paired_audit.json"
python -m worker "$M\run_bundle_single_sample.json"
python -m worker "$M\run_bundle_paired_audit.json"

python -m worker.hallusion.review_pack export --baseline "$M\baseline_records.jsonl" `
  --predictions "$M\detector_single_sample.jsonl" `
  --output-dir artifacts/hallusion/review-pack-70 `
  --target 70 --minimum 50 --maximum 80 --seed 42
```

Kết quả kiểm tra chính:

- `ocr_verify`: `passed=True | det=True chart=0 v0=0 | eval=101/255 | claim_acc=87/101 (86.14%) | TP=19 FP=11 TN=68 FN=3 | Prec=0.6333 Rec=0.8636 F1=0.7308`.
- `python -m worker` cho `run_bundle_single_sample.json`: `samples=1129, outputs=1129, findings=1230`.
- `python -m worker` cho `run_bundle_paired_audit.json`: `samples=1129, outputs=1129, findings=2181`.
- `ocr_conflict_signal` có trọng số khác `0.0` trong cả `prob_model_single_sample.json` và
  `prob_model_paired_audit.json`.
- Bộ kiểm thử tại thời điểm hoàn tất: 240 test `worker/tests` pass, 14 test `d05/tests`
  pass, `python -m worker contracts/examples/premise-demo.json` chạy thành công.
- Có thể tổng hợp bảng so sánh đa mô hình bằng
  `python -m worker.hallusion.review_pack compare-models --model-dir LABEL=PATH ...`
  (đọc 6 file JSON kết quả của mỗi mô hình và xuất JSON + Markdown).

Không có file nào trong `artifacts/` được commit lên Git.

## 9. Stage 1 — Selective Mitigation (giảm ảo giác có kiểm soát)

Stage 1 dùng router chọn lọc theo xác suất ảo giác `p_hallucination` kết hợp cảnh báo OCR
và VCD chỉ trên phần mẫu cần thiết, thấp hơn nhiều so với Always-VCD. Số liệu Phi-4 từ
báo cáo so sánh 3 mô hình (Frozen Test, `paired_audit`, ngưỡng `tau` fit trên `dev`):

| Mode | `tau` | Baseline `qAcc` | Always-VCD `qAcc` | Prob-Gated `qAcc` (tiết kiệm VCD) | Hybrid OCR+VCD `qAcc` (tiết kiệm VCD) | Fixed / Broken (Always vs Hybrid) | `v=0` VCD | `chart` OCR |
|---|---:|---:|---:|---|---|---|---:|---:|
| `single_sample` | 0.60 | 21.45% | 25.55% | 23.34% (85.8%) | **24.61%** (86.8%) | 40 / 21 vs 37 / 21 | 0 | 0 |
| `paired_audit` | 0.65 | 21.45% | 25.55% | 23.97% (89.3%) | **25.24%** (90.5%) | 40 / 21 vs 35 / 17 | 0 | 0 |

- Hybrid OCR+VCD đạt `24.61%` (`single_sample`) và `25.24%` (`paired_audit`) trên Test,
  tiết kiệm `86.8%` / `90.5%` lượt VCD so với Always-VCD; giữ `0` vi phạm trên `178` mẫu
  `v=0` và `chart`.
- **VU-S1.2 (rà tay 20 ca Phi-4)** đã hoàn tất: `real_fix` 11, `prevented_regression` 2,
  `still_hallucinated` 1, `new_regression` 2, `unclear` 4 → Positive 13, Negative 2,
  Net +11. Bản tổng hợp 64 ca của 3 thành viên đạt Positive 40, Negative 6, Net +34,
  0 vi phạm `v=0`/`chart`, `passed = true`.

## 10. Stage 2 Option A — `P08/P10/P13/P13+PA2` và cổng rủi ro `U5`

Số liệu chính thức của Phi-4 lấy từ `stage2_mitigation_report.md` (router cục bộ, tham số
fit trên `dev`, 0% Test leakage: `b0 = 0.91`, `b_base = +1.75`, `b_vcd = +1.50`,
`delta = 0.00`, `b_pa2 = +1.00`; ngưỡng `U5`: `green_min = 1.50`, `yellow_min = 0.50`).
Không trộn với báo cáo Stage 2B Kaggle (cấu hình GPU riêng có `b_vcd`/`b_pa2` khác và lỗi
`image_sha256_mismatch` của `ocr_results.jsonl` trên Kaggle).

### 10.1. So sánh 4 preset trên Frozen Test (795) và Full Honest (1.129)

| Preset | Test `qAcc` | Test Fixed / Broken / Net | McNemar p | Full Honest `qAcc` | VCD calls | PA-2 calls | Extra GPU (phút) |
|---|---:|---|---:|---:|---:|---:|---:|
| `baseline` | 21.45% | 0 / 0 / +0 | 1 | 24.78% | 0 | 0 | 0.00 |
| `P08_C0_O_pos` | 27.76% | +56 / -30 / +26 | 0.006674 | 30.97% | 0 | 0 | 0.00 |
| `P10_C1_O_pos` | 29.97% | +109 / -62 / +47 | 0.0004036 | 32.30% | 0 | 0 | 0.00 |
| `P13_Esel_O_pos` (mặc định) | 29.97% | +109 / -62 / +47 | 0.0004036 | 32.30% | 0 | 0 | 0.00 |
| `P13_PA2_ocr_table` (opt-in) | **30.91%** (**+9.46 pp**) | +114 / -61 / +53 | 7.533e-05 | **32.52%** | 0 | 123 | +6.85 |

- `delta = 0.00` thắng trên `dev` nên `P13_Esel_O_pos` gọi **0 lượt VCD** trên Test, tương
  đương `P10_C1_O_pos`; tiết kiệm hoàn toàn chi phí VCD.
- `P13_PA2_ocr_table` dùng `O_pos` cứng cho `structural_positive` và `PA-2` (OCR-grounded
  prompt có phân tầng chữ `LARGE_TITLE`/`BODY`/`SMALL_FINEPRINT`) cho phần `ocr`/`table`
  còn lại; chỉ bật opt-in, cấm `chart` và `v=0`.
- Truy vết ca bẫy `hb-VD-ocr-2-1-0-v2` (poster *Forrest Gump* có dòng credits *The
  Shawshank Redemption*): `classify_ocr_evidence_tier` trả `entity_positive` (không cứng
  ghi đè), `P13_PA2_ocr_table` gọi PA-2 với `verified_decision = no` khớp Baseline, không
  rơi vào bẫy `O_pos`.
- `P13_PA2_ocr_table` thêm `+0.94 pp` so với `P13_Esel_O_pos` trên Test (30.91% vs
  29.97%) với 123 lượt PA-2; đây là opt-in đánh đổi thêm GPU, chưa phải mặc định.

### 10.2. Cổng rủi ro `U5` (5 vùng, 0% GT trong router)

| Preset | `GREEN_VERIFIED` | `GREEN_AUTO_ACCEPT` | `YELLOW_MITIGATE` | `RED_NEEDS_REVIEW` |
|---|---:|---:|---:|---:|
| `P13_Esel_O_pos` (Test visual) | 100.00% (46/46) | 69.21% (254/367) | 49.68% (77/155) | 52.53% (52/99) |
| `P13_PA2_ocr_table` (Test visual) | **100.00% (36/36)** | **70.56% (266/377)** | **50.32% (79/157)** | **55.67% (54/97)** |

Kiểm toán U5 độc lập bằng CLI `python -m worker.hallusion.review_pack summarize-u5-risk-zones`
trên `routed_stage2_P13_PA2_ocr_table.jsonl` (1.129 bản ghi, `--dataset` + `--splits`):

- Phân bố toàn bộ: `GREEN_VERIFIED` 36, `GREEN_AUTO_ACCEPT` 558, `YELLOW_MITIGATE` 216,
  `RED_NEEDS_REVIEW` 141, `GUARD_UNTOUCHED` 178.
- An toàn: `v=0` 178/178 giữ `GUARD_UNTOUCHED` (`v0_non_guard_violations = 0`, 0 lượt
  VCD/PA-2); `chart` 0 vi phạm OCR/PA-2 (`chart_rows = 206`,
  `chart_ocr_or_pa2_violations = 0`); `safety.passed = true`.
- Độ chính xác visual toàn phần (loại `source_label_conflict` 1, `unparsed_decision` 13,
  `v=0` 178): `GREEN_VERIFIED` 100.0% (36/36), `GREEN_AUTO_ACCEPT` 73.07% (407/557),
  `YELLOW_MITIGATE` 54.17% (117/216), `RED_NEEDS_REVIEW` 57.81% (74/128).
- Chỉ báo đơn điệu `GREEN >= YELLOW >= RED` là `false` trên cả Test và overall vì
  `YELLOW` thấp hơn `RED` nhẹ (Test 50.32% vs 55.67%); vùng `YELLOW`/`RED` chỉ nên chuyển
  người rà soát, không tự động chấp nhận. `GREEN_VERIFIED` đạt 100% và là vùng duy nhất
  được tin cậy tuyệt đối theo thực nghiệm hiện có.

### 10.3. Kết luận Stage 2 cho Phi-4

- **Go có điều kiện cho Option A hẹp**: `P13_Esel_O_pos` làm mặc định (0 VCD, Test
  `+8.52 pp`) và `P13_PA2_ocr_table` opt-in cho `ocr`/`table` (Test `+9.46 pp`,
  `p = 7.53e-5`, Full Honest 32.52%); giữ nguyên 2 bất biến an toàn `v=0` và `chart`.
- **No-Go cho Broad OCR (`O_all`)**: tiếp tục không chèn toàn bộ OCR vào prompt.
- Các vùng `YELLOW_MITIGATE`/`RED_NEEDS_REVIEW` của `U5` cần người rà soát; không dùng
  `test` để tinh chỉnh tham số và không đưa `gt_answer`/`reference` vào prompt/router.
- Kiểm chứng cục bộ khi hoàn tất: `python -m unittest worker.tests.test_hallusion_detect`
  chạy xanh toàn bộ (gồm `TestClassifyOcrEvidenceTier` khóa chéo `detect_ocr()` →
  `classify_ocr_evidence_tier()` và `TestStage2ReviewPackU5`), `summarize-u5-risk-zones`
  tái lập đúng số vùng U5 và 0 vi phạm.

## 11. Bảng dẫn chứng Phi-4 (báo cáo nhóm và ClickUp)

Bảng gộp dưới đây đã đối chiếu trực tiếp với các artifact ngoài Git
`stage2_mitigation_report.json`, `u5_audit/u5_risk_zone_summary.json` và
`manual_mitigation_summary.json`; dùng để Trường/Trung đưa vào báo cáo nhóm và nộp
ClickUp.

| Hạng mục | Kết quả Phi-4 | Nguồn |
|---|---|---|
| Baseline (Frozen Test 795) | `qAcc` **21.45%** (Full Honest 1.129: **24.78%**) | `stage2_mitigation_report.json` |
| Stage 1 Hybrid (`paired_audit`, `tau = 0.65`) | `qAcc` **25.24%** Test; tiết kiệm `90.5%` lượt VCD; `0` vi phạm `v=0`/`chart` | `selective_mitigation_3models.md` |
| Stage 2 `P13_Esel_O_pos` (mặc định) | **29.97%** Test (`+8.52 pp`; `+109 / -62 / +47`; McNemar `p = 4.036e-4`; `0` VCD; `0.00` phút GPU) | `stage2_mitigation_report.json` |
| Stage 2 `P13_PA2_ocr_table` (opt-in) | **30.91%** Test (`+9.46 pp`; `+114 / -61 / +53`; `p = 7.533e-5`; `123` PA-2; **`+6.85` phút GPU**); thêm `+0.94 pp` so với `P13` | `stage2_mitigation_report.json` |
| Full Honest `P13_PA2_ocr_table` | **32.52%** (`+155 / -92 / +63`; `p = 7.346e-5`) | `stage2_mitigation_report.json` |
| U5 Risk Gate (Test visual, `P13_PA2_ocr_table`) | `GREEN_VERIFIED` **100.00%** (`36/36`); `GREEN_AUTO_ACCEPT` **70.56%** (`266/377`); `YELLOW_MITIGATE` `50.32%` (`79/157`); `RED_NEEDS_REVIEW` `55.67%` (`54/97`) | `stage2_mitigation_report.json` |
| Kiểm toán U5 độc lập (1.129 bản ghi) | Vùng: `36 / 558 / 216 / 141 / 178`; `v=0` `178/178` giữ `GUARD_UNTOUCHED` (`0` vi phạm); `chart` `206` dòng, `0` vi phạm OCR/PA-2; `safety.passed = true` | `u5_audit/u5_risk_zone_summary.json` |
| Kiểm thử tay VU-S1.2 | 20 ca: Positive **13**, Negative **2**, Net **+11**; tổng 64 ca 3 người: Positive **40**, Negative **6**, Net **+34**, `passed = true` | `manual_mitigation_summary.json` |
| Ca bẫy Shawshank `hb-VD-ocr-2-1-0-v2` | `classify_ocr_evidence_tier` trả `entity_positive`; `P13_PA2_ocr_table` giữ `verified_decision = no` khớp Baseline, không bị `O_pos` ghi đè | `stage2_mitigation_report` + `TestClassifyOcrEvidenceTier` |

- Tổng chi phí GPU PA-2 của cả 3 mô hình là **`+15.15` phút** (SmolVLM2 `+2.49`, Qwen3
  `+5.81`, Phi-4 `+6.85`), giữ theo số chốt của nhóm trong
  `docs/HALLUSIONBENCH_FINAL_REPORT.md`.
- Bảng U5 của SmolVLM2 và Qwen3 lấy trong `stage2_mitigation_report.md` tương ứng; nhóm
  đã chốt không cần sinh thêm thư mục `u5_audit/` độc lập cho hai mô hình này.
- Ghi chú trung thực: `YELLOW_MITIGATE` của Phi-4 thấp hơn `RED_NEEDS_REVIEW` nhẹ
  (`50.32%` vs `55.67%` Test), nên chỉ báo cáo `GREEN_VERIFIED` là vùng an toàn 100%;
  `YELLOW`/`RED` chuyển người rà soát.
- Kiểm chứng ngày 30/12/2026: `python -m unittest worker.tests.test_hallusion_detect` →
  **121 test OK** (gồm `TestClassifyOcrEvidenceTier`, `TestStage2ReviewPackU5` và khóa
  chéo `detect_ocr()` → `classify_ocr_evidence_tier()`).
