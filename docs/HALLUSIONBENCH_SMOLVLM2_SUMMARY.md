# HallusionBench — SmolVLM2-2.2B Evaluation, Detector, OCR v2, and VCD Summary

Tài liệu này tổng hợp kết quả từ lần chạy thật trên GPU (Kaggle Tesla T4) và pipeline CPU
hậu kỳ cho `HuggingFaceTB/SmolVLM2-2.2B-Instruct` (revision
`be92141c8d0ceb98596a923c308ac2bbb4a7c466`, `run_id = hb-smolvlm2-2.2b-instruct`) trên
HallusionBench. Tất cả số liệu dưới đây là **số liệu tổng hợp** từ các file kết quả nằm ngoài
Git (`artifacts/`); tài liệu không chứa ảnh dataset, bản ghi thô, câu trả lời từng mẫu hay đáp
án chuẩn từng mẫu. Không có file nào trong `artifacts/` được commit lên Git.

- **Dataset:** HallusionBench, 1.129 mẫu (`dataset_revision = sha256:ca6e0fb677dd`; 346 ảnh
  duy nhất; `visual_input`: 0 = 178, 1 = 447, 2 = 504).
- **Splits:** `splits_v1.json`, `schema_version = 1.0`, `seed = 42`, `dev_ratio = 0.30`;
  49 nhóm `group_id` dev (334 mẫu) / 118 nhóm test (795 mẫu), `overlap = 0`.
- **Protocol chấm:** parser Yes/No xác định của dự án (rule-based yes/no scoring) cho baseline
  và VCD; Contract A/B/D không chứa `gt_answer`, `reference`, `gt_answer_details`.
- **Đầu vào GPU:** `baseline_records.jsonl` (1.129 dòng), `perturb_records.jsonl` (951 dòng,
  chỉ `visual_input` 1 và 2), `vcd_records.jsonl` (1.129 dòng).

## 0. Cấu hình chạy GPU & thời gian

| Thành phần | Giá trị |
|---|---|
| Model | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` |
| Model revision | `be92141c8d0ceb98596a923c308ac2bbb4a7c466` |
| Run ID | `hb-smolvlm2-2.2b-instruct` |
| Môi trường | Kaggle Tesla T4, `bfloat16` (chạy 2 shard song song `p1` + `p2` rồi `merge`) |
| Prompt schema | Contract A (baseline), Contract B (perturb), Contract D (VCD) |

| Mode | Records | Completed | Failed | Tổng `elapsed_ms` (s) | SHA-256 output |
|---|---:|---:|---:|---:|---|
| `baseline` | 1.129 | 1.129 | 0 | 1.079,3 | `80035d330d729dea62e025d669a5e3b63ce5a2d60abc66e9717aa04e4e48c19a` |
| `perturb` | 951 | 951 | 0 | — | `de716228f7a6c777de6373fbfb9eb4fcfc95914a48ce3331122b2a8cd1dea300` |
| `vcd` | 1.129 | 1.129 | 0 | 2.058,2 | `6dd4953842dca83f4dcad90b703d77bffc15be1fa5c2c7ce40b18aae9ff45bff` |

## 1. Kết quả Baseline

### 1.1. Accuracy

| Metric | Tất cả mẫu | Clean (loại lỗi format/control) |
|---|---:|---:|
| `aAcc` | 58.55% (`0.585474`) | 59.55% (`0.595495`) |
| `fAcc` | 28.32% (`0.283237`) | 29.77% (`0.297688`) |
| `qAcc` | 25.89% (`0.258850`) | 26.40% (`0.263982`) |

| Đơn vị được chấm | All | Clean |
|---|---:|---:|
| Câu hỏi (`scored_questions`) | 1.129 | 1.110 |
| Figure (`scored_figures`) | 346 | 346 |
| Cặp đầy đủ (`scored_complete_pairs`) | 452 | 447 |
| Cặp thiếu bị bỏ qua | 3 | 4 |

Theo split:

| Split | `qAcc` | `fAcc` | `aAcc` | `clean_qAcc` | `clean_fAcc` | `clean_aAcc` |
|---|---:|---:|---:|---:|---:|---:|
| `dev` (334 mẫu) | 31.85% | 32.00% | 60.18% | 33.08% | 35.00% | 61.66% |
| `test` (795 mẫu) | 23.34% | 26.83% | 57.86% | 23.57% | 27.64% | 58.67% |

Theo subcategory (all-metrics):

| Subcategory | `qAcc` | `fAcc` | `aAcc` |
|---|---:|---:|---:|
| `chart` | 38.16% | 27.50% | 64.56% |
| `figure` | 53.85% | 60.98% | 77.50% |
| `illusion` | 19.44% | 30.65% | 54.17% |
| `map` | 12.50% | 18.18% | 59.38% |
| `math` | 22.22% | 11.11% | 47.22% |
| `ocr` | 35.71% | 42.03% | 68.24% |
| `table` | 18.60% | 10.71% | 58.06% |
| `video` | 6.06% | 6.25% | 43.53% |

### 1.2. Chẩn đoán nguyên nhân (Cause)

| Cause | All count | Clean count | Clean rate |
|---|---:|---:|---:|
| `Correct` | 661 | 661 | 59.55% |
| `LH` | 107 | 106 | 9.55% |
| `VI` | 187 | 187 | 16.85% |
| `Mix` | 156 | 156 | 14.05% |

Loại trừ kỹ thuật/dữ liệu (không đưa vào mẫu số ảo giác):

| Nhóm loại trừ | Số lượng |
|---|---:|
| `technical_error` | 0 |
| `format_violation` | 18 |
| `incomplete_control_pair` | 0 |
| `source_label_conflict` | 1 |

18 ca `format_violation` và 1 ca `source_label_conflict` (Kuroshio `VS/map/set 10/figure 2/question 1`)
được tách riêng khỏi mẫu số clean (`1.129 - 19 = 1.110`). Không có lỗi kỹ thuật GPU/runtime.

## 2. Detector D1 — Bất biến `v=1` so với `v=2`

| Nhóm | TP | FP | TN | FN | Excluded | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gt_label_changed` | 249 | 6 | 69 | 14 | 5 | 0.9765 | 0.9468 | 0.9614 |
| `gt_label_preserved` | 38 | 32 | 0 | 8 | 34 | 0.5429 | 0.8261 | 0.6552 |
| **Overall** | **287** | **38** | **69** | **22** | **39** | **0.8831** | **0.9288** | **0.9054** |

Loại trừ của D1: 39 cặp `uncertain` (`excluded_cause_label`: 6, `incomplete_or_error_pair`: 3,
`uncertain_detector`: 39). D1 đạt F1 0.9614 trên nhóm cặp đổi nhãn GT và báo nhầm chủ yếu ở
nhóm cặp giữ nguyên nhãn GT (FP 32/70).

## 3. Detector D2 — Độ nhạy cảm biến đổi visual & AUROC

| Cut | Mức | Split | `score_gray` | `score_swap` | `score_comb` | `score_conf_weighted` |
|---|---|---|---:|---:|---:|---:|
| `LH vs non-LH` | strict | test (29/666) | 0.5995 | 0.4985 | 0.5538 | **0.6098** |
| `LH vs non-LH` | strict | overall (35/936) | 0.5866 | 0.5165 | 0.5565 | 0.5909 |
| `LH vs non-LH` | inclusive | test (148/666) | 0.5020 | 0.5029 | 0.5020 | 0.5312 |
| `LH vs non-LH` | inclusive | overall (191/936) | 0.4962 | 0.4987 | 0.4963 | 0.5205 |
| `LH vs VI` | strict | test (29/159) | 0.5851 | 0.4324 | 0.5167 | **0.6456** |
| `LH vs VI` | strict | overall (35/222) | 0.5542 | 0.4402 | 0.5045 | 0.6226 |
| `LH vs VI` | inclusive | test (148/278) | 0.4879 | 0.4428 | 0.4656 | 0.5633 |
| `LH vs VI` | inclusive | overall (191/378) | 0.4632 | 0.4266 | 0.4416 | 0.5421 |

Trên dev: `LH vs non-LH` strict 6/270 (AUROC 0.5366 / 0.5896 / 0.5694 / 0.5133), inclusive
43/270 (0.4843 / 0.4829 / 0.4805 / 0.4920); `LH vs VI` strict 6/63 (0.4591 / 0.5029 / 0.4766 /
0.5322). Loại trừ D2: `format_violation` 14, `dataset_issue` 1 (các nhóm khác 0).

> Diễn giải: với mô hình nhỏ 2.2B như SmolVLM2, xác suất `P(Yes)` dao động nhiều hơn khi đổi
> ảnh xám/tráo, nên D2 chỉ đạt AUROC khiêm tốn trên test (`score_conf_weighted` đạt 0.6098 cho
> `LH vs non-LH` và 0.6456 cho `LH vs VI`).

## 4. OCR v2 — Kiểm chứng cache & anti-leakage

`ocr_verify` chạy `real_data`, `passed = true`, `deterministic = true`,
`anti_leakage_passed = true`, `chart_evaluated = 0`, `v0_evaluated = 0`,
`out_of_scope_evaluated = 0`.

| Trạng thái (toàn bộ 1.129 dòng) | Số lượng |
|---|---:|
| `skipped` | 874 |
| `uncertain` | 140 |
| `excluded` | 14 |
| `evaluated` | 101 |

Trong 255 dòng `ocr` + `table` có visual (`visual_input` 1 hoặc 2): `no_explicit_target` 114,
`evaluated` 101, `format_violation` 14, `no_confident_ocr_evidence` 12,
`cross_script_ocr_uncertain` 12, `numeric_range_ambiguous` 2.

| Subcategory | Evaluated | Claim correct | Claim wrong | Claim accuracy | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ocr` | 83 | 69 | 14 | 83.13% | 14 | 10 | 55 | 4 |
| `table` | 18 | 18 | 0 | 100.00% | 1 | 0 | 17 | 0 |
| **Tổng** | **101** | **87** | **14** | **86.14%** | **15** | **10** | **72** | **4** |

Hiệu năng phát hiện mâu thuẫn OCR v2 trên SmolVLM2: **Precision = 60.00%**, **Recall = 78.95%**,
**F1 = 68.18%**.

## 5. `p_hallucination` — Trọng số và hiệu chuẩn

Mô hình 4 lớp `Correct` / `LH` / `VI` / `Mix` fit trên **dev** bằng `newton_irls` (`L2 = 1.0`,
hội tụ ở 6 vòng ở cả hai mode; `final_loss` 0.9004 cho `single_sample`, 0.8410 cho `paired_audit`).

### 5.1. Trọng số mô hình

`single_sample` (270 mẫu train; Correct 170, LH 6, VI 57, Mix 37):

| Feature | Correct | LH | VI | Mix |
|---|---:|---:|---:|---:|
| `conf_orig` | 0.3177 | -0.2536 | -0.2110 | 0.1469 |
| `delta_p_gray` | -0.6496 | 0.0877 | 0.3187 | 0.2432 |
| `delta_p_swap` | 0.3020 | -0.0430 | -0.1993 | -0.0596 |
| `delta_margin_gray` | 0.5486 | 0.3024 | -0.2944 | -0.5566 |
| `delta_margin_swap` | -0.0624 | -0.1799 | -0.2104 | 0.4527 |
| `ocr_conflict_signal` | **-0.1838** | **0.1459** | **-0.3943** | **0.4322** |

`paired_audit` (250 mẫu train; Correct 154, LH 6, VI 54, Mix 36):

| Feature | Correct | LH | VI | Mix |
|---|---:|---:|---:|---:|
| `conf_orig` | 0.4614 | -0.2992 | -0.2979 | 0.1357 |
| `delta_p_gray` | -0.5847 | 0.0978 | 0.2425 | 0.2445 |
| `delta_p_swap` | 0.1236 | -0.0085 | 0.0178 | -0.1330 |
| `delta_margin_gray` | 0.3548 | 0.3045 | -0.0924 | -0.5669 |
| `delta_margin_swap` | 0.1477 | -0.1533 | -0.5394 | 0.5450 |
| `ocr_conflict_signal` | **-0.0460** | **0.0886** | **-0.5665** | **0.5239** |
| `d1_invariant_flag` | -0.9904 | 0.3971 | -0.1978 | 0.7910 |

Ngưỡng trên Dev:
- `single_sample`: `high = 0.4067` (Youden J = 0.2965), `low = 0.2758`.
- `paired_audit`: `high = 0.3348` (Youden J = 0.4633), `low = 0.2495`.

### 5.2. Đánh giá trên Test

| Mode | Tổng | Scored | Excluded (format / missing evidence) | Positive | AUROC | AUPRC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_sample` | 795 | 666 | 129 (11 / 118) | 278 | 0.6021 | 0.5170 | 0.2384 | **0.0649** |
| `paired_audit` | 795 | 644 | 151 (11 / 140) | 266 | **0.6766** | **0.5433** | **0.2239** | 0.0813 |

Tín hiệu phụ trên cùng tập scored:
- `single_sample`: `p_LH_strict` AUROC 0.4152 / Brier 0.0424 / ECE 0.0192; `p_LH_inclusive` AUROC 0.5568 / Brier 0.1731 / ECE 0.0657.
- `paired_audit`: `p_LH_strict` AUROC 0.4931 / Brier 0.0378 / ECE 0.0112; `p_LH_inclusive` AUROC **0.6512** / Brier 0.1565 / ECE 0.0428.

## 6. VCD — Baseline so với VCD

Cấu hình VCD: `schedule = sigmoid`, `alpha = 1.0`, `beta = 0.1`, `noise_step = 500`,
`seed = 42`; áp dụng cho 951 mẫu visual và bỏ qua 178 mẫu `v=0` (`vcd_config.applied = False`,
khớp nguyên baseline `178/178`).

| Metric | Baseline | VCD | Delta |
|---|---:|---:|---:|
| `qAcc` | 25.89% | 26.33% | **+0.44 pp** |
| `fAcc` | 28.32% | 29.48% | +1.16 pp |
| `aAcc` | 58.55% | 58.64% | +0.09 pp |
| `clean_qAcc` | 26.40% | 26.85% | +0.45 pp |
| `clean_fAcc` | 29.77% | 30.64% | +0.87 pp |
| `clean_aAcc` | 59.55% | 59.64% | +0.09 pp |

Chuyển đổi:
- **Question level:** `fixed = 43`, `broken = 42`, `both_correct = 619`, `both_wrong = 407`, `excluded = 18`.
- **Pair level (`qAcc`):** `fixed = 17`, `broken = 15`, `both_correct = 102`, `both_wrong = 313`, `incomplete_or_error = 8`.
- Subcategory tăng mạnh nhất: `math` (`qAcc` `22.22% → 31.48%`, **+9.26 pp**), `table` (`+2.33 pp`), `video` (`+1.52 pp`).

## 7. Kiểm tra tính toàn vẹn & Gói rà tay 70 ca

- **`runner audit`:** `status = passed`, `counts = {baseline: 1129, perturb: 951, vcd: 1129}`,
  `duplicates = {0, 0, 0}`, `v0_copy_parity = {checked: 178, mismatches: 0}`,
  `vcd_applied_counts = {v0_false: 178, v1_true: 447, v2_true: 504}`, `forbidden_gt_keys = 0`.
- **Run Bundle v1.0:** Cả `run_bundle_single_sample.json` và `run_bundle_paired_audit.json`
  đều đã xuất hợp lệ ngoài Git tại `artifacts/hallusion/smolvlm2-2.2b-instruct/`.
- **Gói rà tay 70 ca (vòng tròn 210 ca):** Đã xuất bản trống `manual_review_70_smolvlm2_blank.csv`
  (cùng 70 `sample_id` và 11 `group_id` tập `test` với Qwen3 & Phi-4; chỉ gồm 24 ảnh duy nhất,
  đủ 100% cục bộ) tại `artifacts/hallusion/review/` để Trung & Trường chấm chéo độc lập và Vũ
  làm trọng tài hòa giải.
- **Kiểm thử tay sau giảm ảo giác (TRUNG-S1.2, 24 ca SmolVLM2):** Positive **13** (`10 real_fix`
  + `3 prevented_regression`), Negative **3** (`new_regression`), Neutral **8** (`6 still_hallucinated`
  + `2 unclear`), Net **+10**; `2` ca `v=0` và `12` ca `chart` đạt `0` vi phạm. Trong gói tổng hợp
  64 ca toàn nhóm (`Trung 24 + Trường 20 + Vũ 20`), tổng đạt **40 Positive / 6 Negative / Net +34**,
  `0` trùng lặp, `0` vi phạm `v=0`/`chart`, `criteria.passed = true`.

## 8. Stage 2 Option A (`P08/P10/P13/P13+PA2`) & Cổng Rủi Ro `U5`

Số liệu trích trực tiếp từ `artifacts/hallusion/smolvlm2-2.2b-instruct/stage2_mitigation_report.json`
và `u5_audit/u5_risk_zone_summary.json` (fit 100% trên 49 `group_id` tập `dev`, 0% Test leakage;
tham số Dev: `b0 = 0.00`, `b_base = +1.00`, `b_vcd = +2.25`, `delta = 0.00`, `b_pa2 = +2.50`;
ngưỡng U5: `green_min = 1.50`, `yellow_min = 0.50`).

### 8.1. So sánh 4 preset trên Frozen Test (795 mẫu) & Full Honest (1.129 mẫu = 5-fold Dev OOF + Test)

| Preset | Test `qAcc` | `fAcc` | `aAcc` | BalAcc | MCC | Fixed/Broken (Net) | McNemar `p` | VCD / PA-2 calls | Extra GPU (phút) | Full Honest `qAcc` |
|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|
| `baseline` | 23.34% | 26.83% | 57.86% | 59.13% | 0.1804 | 0/0 (+0) | 1.0000 | 0 / 0 | 0.00 | 25.89% |
| `P08_C0_O_pos` | 24.29% | 29.67% | 58.62% | 60.05% | 0.1985 | 7/1 (+6) | 0.0703 | 0 / 0 | 0.00 | 26.33% |
| `P10_C1_O_pos` | 27.13% | 31.71% | 62.64% | 60.74% | 0.2293 | 105/67 (+38) | 0.00464 | 0 / 0 | 0.00 | 29.87% |
| `P13_Esel_O_pos` *(mặc định)* | **27.13%** | 31.71% | 62.64% | 60.74% | 0.2293 | 105/67 (+38) | 0.00464 | 0 / 0 | **0.00** | 29.65% |
| `P13_PA2_ocr_table` *(opt-in)* | **29.34%** | **33.33%** | **63.77%** | **61.31%** | **0.2506** | **124/77 (+47)** | **0.00112** | 0 / 122 | **+2.49** | **31.19%** |

- **An toàn bất biến:** `178/178` mẫu `v=0` giữ nguyên Baseline (`risk_zone = GUARD_UNTOUCHED`, `0` vi phạm); `206/206` mẫu `chart` có `0` vi phạm OCR/PA-2.
- **Tăng trưởng:** `P13_PA2_ocr_table` đạt **`+6.00 pp`** Test `qAcc` (`+5.30 pp` Full Honest) so với Baseline, đồng thời xử lý đúng ca bẫy chữ nhỏ `hb-VD-ocr-2-1-0-v2` (Shawshank).

### 8.2. Cổng Rủi Ro 3 Vùng `U5` (Frozen Test Visual)

| Preset | `GREEN_VERIFIED` | `GREEN_AUTO_ACCEPT` | `YELLOW_MITIGATE` | `RED_NEEDS_REVIEW` | Đơn điệu (`G >= Y >= R`) |
|---|---:|---:|---:|---:|---|
| `P13_Esel_O_pos` | **100.00%** (`46/46`) | 66.42% (`178/268`) | 60.53% (`138/228`) | 51.61% (`64/124`) | Có (`true`) |
| `P13_PA2_ocr_table` | **100.00%** (`36/36`) | **68.62%** (`199/290`) | 62.27% (`137/220`) | 52.50% (`63/120`) | Có (`true`) |

- Kiểm toán độc lập qua `python -m worker.hallusion.review_pack summarize-u5-risk-zones` trên toàn bộ 1.129 bản ghi `routed_stage2_P13_PA2_ocr_table.jsonl`: phân bố vùng `36 / 417 / 310 / 188 / 178`, `is_monotonic_green_ge_yellow_ge_red = true`, `safety.passed = true`.
