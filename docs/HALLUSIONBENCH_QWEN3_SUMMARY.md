# HallusionBench — Qwen3-VL-4B Evaluation, Detector, OCR v2, and VCD Summary

Tài liệu này tổng hợp kết quả từ lần chạy thật trên GPU (Kaggle Tesla T4) và pipeline CPU
hậu kỳ cho `Qwen/Qwen3-VL-4B-Instruct` (revision
`ebb281ec70b05090aa6165b016eac8ec08e71b17`, `run_id = hb-qwen3-vl-4b-instruct`) trên
HallusionBench. Tất cả số liệu dưới đây là **số liệu tổng hợp** từ các file kết quả nằm ngoài
Git (`artifacts/`); tài liệu không chứa ảnh dataset, bản ghi thô, câu trả lời từng mẫu hay đáp
án chuẩn từng mẫu. Không có file nào trong `artifacts/` được commit lên Git.

- **Dataset:** HallusionBench, 1.129 mẫu; nguồn HuggingFace
  `lmms-lab-encoder/HallusionBench` revision `cd417161857aefb23d878d42cf1bb53aa9dd646f`;
  `HallusionBench.json` SHA-256
  `0e6cc1f63b99c074d1a7d7e8ba2fa816be2b6bf11642ff44779a2f9621e9dd1d`
  (1.129 mẫu, 346 ảnh; `visual_input`: 0 = 178, 1 = 447, 2 = 504).
- **Splits:** `splits_v1.json`, `schema_version = 1.0`, `seed = 42`, `dev_ratio = 0.30`;
  49 nhóm `set_id` dev (334 mẫu) / 118 nhóm test (795 mẫu), không trùng nhóm giữa hai split.
- **Protocol chấm:** parser Yes/No xác định của dự án (rule-based yes/no scoring) cho baseline
  và VCD; Contract A/B/D không chứa `gt_answer`, `reference`, `gt_answer_details`.
- **Đầu vào GPU:** `baseline_records.jsonl` (1.129 dòng), `perturb_records.jsonl` (951 dòng,
  chỉ `visual_input` 1 và 2), `vcd_records.jsonl` (1.129 dòng).

## 0. Cấu hình chạy GPU & thời gian

| Thành phần | Giá trị |
|---|---|
| Model | `Qwen/Qwen3-VL-4B-Instruct` |
| Model revision | `ebb281ec70b05090aa6165b016eac8ec08e71b17` |
| Run ID | `hb-qwen3-vl-4b-instruct` |
| Môi trường | Kaggle Tesla T4, `bfloat16` |
| Runtime Python | `torch 2.11.0+cu130`, `transformers 5.23.0`, `accelerate 1.16.0` |
| Prompt schema | Contract A (baseline), Contract B (perturb), Contract D (VCD) |

| Mode | Records | Completed | Failed | Load time (s) | Run time (s) | SHA-256 output |
|---|---:|---:|---:|---:|---:|---|
| `baseline` | 1.129 | 1.129 | 0 | 50.6 | 915.7 | `06ec5d38f02cf74c75d191efe1ef621dabd0d17bf4f742ba0d1fe9762f79eb34` |
| `perturb` | 951 | 951 | 0 | 52.7 | 1.227,4 | `1453026f7fa5de70d8ae0e05172dc0ac0b57cb1013c81cc3fb65a2f95d8135ba` |
| `vcd` | 1.129 | 1.129 | 0 | 54.6 | 1.606,0 | `fe4667cd0b264bda7d9f427c606194e45dac30d27fc5bb82eb37430ab64e47a3` |

`validation_summary.json`: cả 3 mode đều đủ số dòng, 0 failed, 0 missing, 0 duplicate,
chỉ có một `run_id`; baseline và VCD khớp `model_id`, `model_revision`, `dataset_revision`, và
runtime (`bfloat16`, Kaggle, Tesla T4).

## 1. Kết quả Baseline

### 1.1. Accuracy

| Metric | Tất cả mẫu | Clean (loại lỗi format/control) |
|---|---:|---:|
| `aAcc` | 70.68% (`0.706820`) | 70.74% (`0.707447`) |
| `fAcc` | 48.27% (`0.482659`) | 48.27% (`0.482659`) |
| `qAcc` | 38.94% (`0.389381`) | 39.16% (`0.391593`) |

| Đơn vị được chấm | All | Clean |
|---|---:|---:|
| Câu hỏi (`scored_questions`) | 1.129 | 1.128 |
| Figure (`scored_figures`) | 346 | 346 |
| Cặp đầy đủ (`scored_complete_pairs`) | 452 | 452 |
| Cặp thiếu bị bỏ qua | 3 | 3 |

Theo split (all-metrics):

| Split | `qAcc` | `fAcc` | `aAcc` | `clean_qAcc` | `clean_fAcc` | `clean_aAcc` |
|---|---:|---:|---:|---:|---:|---:|
| `dev` (334 mẫu) | 47.41% | 51.00% | 73.65% | 48.15% | 51.00% | 73.87% |
| `test` (795 mẫu) | 35.33% | 47.15% | 69.43% | 35.33% | 47.15% | 69.43% |

Theo subcategory (all-metrics):

| Subcategory | `qAcc` | `fAcc` | `aAcc` |
|---|---:|---:|---:|
| `chart` | 55.26% | 55.00% | 78.64% |
| `figure` | 53.85% | 68.29% | 77.50% |
| `illusion` | 31.94% | 41.94% | 64.58% |
| `map` | 21.88% | 50.00% | 70.83% |
| `math` | 35.19% | 19.44% | 57.41% |
| `ocr` | 51.43% | 60.87% | 74.71% |
| `table` | 39.53% | 82.14% | 80.65% |
| `video` | 16.67% | 16.67% | 58.24% |

### 1.2. Chẩn đoán nguyên nhân (Cause)

| Cause | All count | All rate | Clean count | Clean rate |
|---|---:|---:|---:|---:|
| `Correct` | 798 | 70.68% | 798 | 70.74% |
| `LH` | 97 | 8.59% | 96 | 8.51% |
| `VI` | 121 | 10.72% | 121 | 10.73% |
| `Mix` | 113 | 10.01% | 113 | 10.02% |

Loại trừ kỹ thuật/dữ liệu (không đưa vào mẫu số ảo giác):

| Nhóm loại trừ | Số lượng |
|---|---:|
| `technical_error` | 0 |
| `format_violation` | 0 |
| `incomplete_control_pair` | 0 |
| `source_label_conflict` | 1 |

Một ca `source_label_conflict` nằm ở `map` (và ở `visual_input = 2`) bị loại khỏi mẫu số
clean; do đó `scored_questions` clean là 1.128. Không có lỗi kỹ thuật hay vi phạm format.

## 2. Detector D1 — Bất biến `v=1` so với `v=2`

| Nhóm | TP | FP | TN | FN | Excluded | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gt_label_changed` | 204 | 8 | 104 | 25 | 2 | 0.9623 | 0.8908 | 0.9252 |
| `gt_label_preserved` | 24 | 47 | 0 | 9 | 32 | 0.3380 | 0.7273 | 0.4615 |
| **Overall** | **228** | **55** | **104** | **34** | **34** | **0.8057** | **0.8702** | **0.8367** |

Loại trừ của D1: 34 cặp `uncertain`; lý do gồm `excluded_cause_label`: 1,
`incomplete_or_error_pair`: 3, `uncertain_detector`: 34 (một cặp có thể có nhiều lý do).
D1 phát hiện tốt khi ground-truth đổi giữa `v=1` và `v=2` (F1 0.9252), nhưng còn báo nhầm
trên cặp giữ nguyên nhãn (FP 47/66, precision 0.3380).

## 3. Detector D2 — Độ nhạy cảm biến đổi visual & AUROC

D2 dùng các tín hiệu từ ảnh gốc, ảnh xám (`gray`) và ảnh hoán đổi (`swap`):
`score_gray`, `score_swap`, `score_comb`, `score_conf_weighted`. Bảng dưới đây là AUROC
theo từng cut, mức strictness và split (số dương tính / tổng trong ngoặc):

| Cut | Mức | Split | `score_gray` | `score_swap` | `score_comb` | `score_conf_weighted` |
|---|---|---|---:|---:|---:|---:|
| `LH vs non-LH` | strict | test (25/675) | 0.7127 | 0.6550 | 0.7003 | 0.6980 |
| `LH vs non-LH` | strict | overall (38/950) | 0.6149 | 0.5647 | 0.5982 | 0.6027 |
| `LH vs non-LH` | inclusive | test (115/675) | 0.5430 | 0.4732 | 0.5087 | 0.4923 |
| `LH vs non-LH` | inclusive | overall (151/950) | 0.5310 | 0.4762 | 0.5059 | 0.4942 |
| `LH vs VI` | strict | test (25/112) | 0.8124 | 0.7209 | 0.7752 | 0.7766 |
| `LH vs VI` | strict | overall (38/159) | 0.7020 | 0.6221 | 0.6707 | 0.6823 |
| `LH vs VI` | inclusive | test (115/202) | 0.6418 | 0.5318 | 0.5860 | 0.5776 |
| `LH vs VI` | inclusive | overall (151/272) | 0.6241 | 0.5450 | 0.5874 | 0.5852 |

Trên dev: `LH vs non-LH` strict 13/275 (AUROC 0.4175 / 0.3937 / 0.4088 / 0.4194), inclusive
36/275 (0.4912 / 0.4877 / 0.5002 / 0.4974); `LH vs VI` strict 13/47 (0.4774 / 0.4310 /
0.4638 / 0.4887), inclusive 36/70 (0.5694 / 0.5739 / 0.5842 / 0.5923). Loại trừ: `dataset_issue`
1; `technical_error`, `format_violation`, `incomplete_control_pair`, `missing_cause_label`,
`unavailable_signal` đều 0 (tổng 1/951).

> Diễn giải: trên test, các tín hiệu biến đổi ảnh của Qwen3-VL phân biệt `LH` tốt hơn ngẫu
> nhiên khá rõ (đặc biệt `LH vs VI` strict, `score_gray` AUROC 0.8124; `LH vs non-LH` strict
> 0.7127), nhưng trên dev AUROC thấp hơn ngẫu nhiên và ở mức inclusive overall chỉ khoảng
> 0,53–0,62. Kết quả cần diễn giải thận trọng do cỡ mẫu `LH` nhỏ.

## 4. OCR v2 — Kiểm chứng cache & anti-leakage

`ocr_verify` chạy `real_data`, `passed = true`, `deterministic = true`,
`anti_leakage_passed = true`, `chart_evaluated = 0`, `v0_evaluated = 0`,
`out_of_scope_evaluated = 0`. Cache OCR cục bộ (54 JSON tại `artifacts/hallusion/ocr-cache/`)
được dùng ở chế độ `--cache-only --align-sha-to-disk --write-ocr-results`; kết quả ghi ra
`ocr_results.jsonl` và `ocr_verify_report.json`.

| Trạng thái (toàn bộ 1.129 dòng) | Số lượng |
|---|---:|
| `skipped` | 874 |
| `uncertain` | 154 |
| `evaluated` | 101 |

Verdict trên toàn bộ dòng: `uncertain` 1.028, `supported` 77, `contradicted` 24.

Trong 255 dòng `ocr` + `table` có visual (`visual_input` 1 hoặc 2):

| Lý do / trạng thái | Số lượng |
|---|---:|
| `no_explicit_target` | 128 |
| `evaluated` | 101 |
| `no_confident_ocr_evidence` | 12 |
| `cross_script_ocr_uncertain` | 12 |
| `numeric_range_ambiguous` | 2 |

Kết quả claim & phát hiện mâu thuẫn OCR:

| Metric | Giá trị |
|---|---:|
| `evaluated` | 101 |
| `claim_correct` | 87 (86.14%) |
| `claim_wrong` | 14 |
| TP / FP / TN / FN | 14 / 10 / 73 / 4 |
| Precision | 58.33% |
| Recall | 77.78% |
| F1 | 66.67% |

Theo subcategory:

| Subcategory | Evaluated | Claim correct | Claim wrong | Claim accuracy | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ocr` | 83 | 69 | 14 | 83.13% | 14 | 10 | 55 | 4 |
| `table` | 18 | 18 | 0 | 100.00% | 0 | 0 | 18 | 0 |

Toàn bộ 18 ca `table` khớp claim; 14 ca lệch claim đều rơi vào `ocr` (tokenization/dấu câu,
thực thể bị cắt hoặc OCR đọc tách dòng).

## 5. p_hallucination — Trọng số và hiệu chuẩn

Mô hình phân loại 4 lớp `Correct` / `LH` / `VI` / `Mix` được fit trên **dev** bằng
`newton_irls` (hội tụ 6 vòng ở cả hai mode; `final_loss` 0.7321 cho `single_sample`,
0.6879 cho `paired_audit`). Cả hai mode đều dùng `conf_orig`, `delta_p_gray`, `delta_p_swap`,
`delta_margin_gray`, `delta_margin_swap` và `ocr_conflict_signal`; `paired_audit` thêm
`d1_invariant_flag`.

### 5.1. Trọng số mô hình

`single_sample` (275 mẫu train; Correct 205, LH 13, VI 34, Mix 23; loại trừ
`dataset_issue`: 1, `unavailable_signal`: 58):

| Feature | Correct | LH | VI | Mix |
|---|---:|---:|---:|---:|
| `conf_orig` | -0.0835 | 0.6680 | -0.3352 | -0.2493 |
| `delta_p_gray` | 0.0458 | -0.4200 | 0.4256 | -0.0513 |
| `delta_p_swap` | -0.5794 | 0.6290 | 0.4121 | -0.4617 |
| `delta_margin_gray` | 0.0307 | 0.3847 | -0.5672 | 0.1518 |
| `delta_margin_swap` | 0.6582 | -0.2474 | -0.6421 | 0.2313 |
| `ocr_conflict_signal` | **-0.1109** | **0.3091** | **-0.5368** | **0.3386** |

`paired_audit` (255 mẫu train; Correct 188, LH 13, VI 33, Mix 21; loại trừ
`dataset_issue`: 1, `unavailable_signal`: 78):

| Feature | Correct | LH | VI | Mix |
|---|---:|---:|---:|---:|
| `conf_orig` | -0.0775 | 0.7350 | -0.3808 | -0.2768 |
| `delta_p_gray` | -0.0112 | -0.3458 | 0.3690 | -0.0120 |
| `delta_p_swap` | -0.6687 | 0.6109 | 0.4529 | -0.3952 |
| `delta_margin_gray` | 0.0832 | 0.3990 | -0.5129 | 0.0307 |
| `delta_margin_swap` | 0.6625 | -0.3144 | -0.6900 | 0.3419 |
| `ocr_conflict_signal` | **-0.0127** | **0.3682** | **-0.7643** | **0.4088** |
| `d1_invariant_flag` | -0.8260 | 0.2443 | 0.1901 | 0.3916 |

Intercept và ngưỡng:

| Mode | Intercepts (Correct, LH, VI, Mix) | High threshold | Low threshold |
|---|---|---:|---:|
| `single_sample` | 1.9468, -1.1560, -0.4492, -0.3415 | 0.2363 | 0.1487 |
| `paired_audit` | 2.1291, -1.2106, -0.3731, -0.5454 | 0.3047 | 0.1689 |

Trọng số `ocr_conflict_signal` đều **khác 0** ở cả hai mode; `d1_invariant_flag` có trọng số
âm mạnh ở lớp `Correct` và dương ở `LH`/`VI`/`Mix` trong `paired_audit`.

### 5.2. Đánh giá trên Test

| Mode | Tổng | Scored | Excluded (missing evidence) | Positive | AUROC | AUPRC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_sample` | 795 | 675 | 120 | 202 | 0.6502 | 0.4326 | 0.1991 | 0.0636 |
| `paired_audit` | 795 | 653 | 142 | 195 | **0.7473** | **0.4970** | **0.1798** | **0.0401** |

Tín hiệu phụ trên cùng tập scored:

| Mode | `p_language_hallucination_strict` (AUROC / AUPRC / Brier / ECE) | `p_language_hallucination_inclusive` (AUROC / AUPRC / Brier / ECE) |
|---|---|---|
| `single_sample` | 0.6053 / 0.0521 / 0.0376 / 0.0152 | 0.5894 / 0.2834 / 0.1358 / 0.0479 |
| `paired_audit` | 0.7256 / 0.0652 / 0.0321 / 0.0246 | 0.7506 / 0.3881 / 0.1198 / 0.0364 |

Phân bố cause trên test (trong tập scored): `single_sample` có Correct 473, LH 25, VI 87,
Mix 90; `paired_audit` có Correct 458, LH 20, VI 87, Mix 88. Dự đoán cause của detector rất
thận trọng: `uncertain` chiếm 538/675 (79.70%) ở `single_sample` và 381/653 (58.35%) ở
`paired_audit`; dự đoán còn lại lần lượt là Correct 119/209, LH 1/2, VI 16/58, Mix 1/3.
Thêm tín hiệu D1 giúp `paired_audit` cải thiện AUROC +0.0971, AUPRC +0.0644, Brier -0.0192
và ECE -0.0235 so với `single_sample`, đổi lại số mẫu scored giảm 22 (675 → 653) do thiếu
bằng chứng cặp/ảnh.

## 6. VCD — Baseline so với VCD

Cấu hình VCD: `schedule = sigmoid`, `alpha = 1.0`, `beta = 0.1`, `noise_step = 500`,
`seed = 42`; áp dụng cho 951 mẫu visual (`v=1`: 447, `v=2`: 504) và bỏ qua 178 mẫu `v=0`
(`vcd_config.applied = False`, copy nguyên baseline).

### 6.1. Accuracy trước/sau VCD

| Metric | Baseline | VCD | Delta |
|---|---:|---:|---:|
| `qAcc` | 38.94% | 40.04% | **+1.11 pp** |
| `fAcc` | 48.27% | 50.00% | +1.73 pp |
| `aAcc` | 70.68% | 71.12% | +0.44 pp |
| `clean_qAcc` | 39.16% | 40.27% | +1.11 pp |
| `clean_fAcc` | 48.27% | 50.00% | +1.73 pp |
| `clean_aAcc` | 70.74% | 71.19% | +0.44 pp |

### 6.2. Cause (clean denominator)

| Cause | Baseline | VCD | Delta (count) | Delta (rate) |
|---|---:|---:|---:|---:|
| `Correct` | 798 | 803 | +5 | +0.44 pp |
| `LH` | 96 | 97 | +1 | +0.09 pp |
| `VI` | 121 | 117 | -4 | -0.35 pp |
| `Mix` | 113 | 111 | -2 | -0.18 pp |

Trên mẫu số tất cả: baseline Correct 798 / LH 97 / VI 121 / Mix 113; VCD Correct 803 /
LH 98 / VI 117 / Mix 111 (delta +5 / +1 / -4 / -2). `technical_error` và `format_violation`
giữ nguyên 0 ở cả baseline và VCD; `source_label_conflict` vẫn là 1.

### 6.3. Chuyển đổi & phân rã

- **Question level:** fixed = 33, broken = 28, both_correct = 770, both_wrong = 298,
  excluded = 0.
- **Pair level (`qAcc`):** fixed = 18, broken = 13, both_correct = 163, both_wrong = 258,
  incomplete_or_error = 3.

| Nhóm | Baseline `qAcc` | VCD `qAcc` | Delta `qAcc` | Delta `fAcc` | Delta `aAcc` |
|---|---:|---:|---:|---:|---:|
| Category `VD` | 37.23% | 38.32% | +1.09 pp | +1.30 pp | +0.34 pp |
| Category `VS` | 41.57% | 42.70% | +1.12 pp | +2.59 pp | +0.56 pp |
| `chart` | 55.26% | 56.58% | +1.32 pp | +7.50 pp | +0.97 pp |
| `figure` | 53.85% | 53.85% | 0.00 pp | -2.44 pp | 0.00 pp |
| `illusion` | 31.94% | 34.72% | +2.78 pp | +6.45 pp | +0.69 pp |
| `map` | 21.88% | 21.88% | 0.00 pp | -4.55 pp | 0.00 pp |
| `math` | 35.19% | 37.04% | +1.85 pp | 0.00 pp | +2.78 pp |
| `ocr` | 51.43% | 50.00% | -1.43 pp | -1.45 pp | 0.00 pp |
| `table` | 39.53% | 39.53% | 0.00 pp | 0.00 pp | -0.65 pp |
| `video` | 16.67% | 19.70% | +3.03 pp | +4.17 pp | 0.00 pp |
| Split `dev` | 47.41% | 46.67% | -0.74 pp | +2.00 pp | +0.30 pp |
| Split `test` | 35.33% | 37.22% | +1.89 pp | +1.63 pp | +0.50 pp |

VCD cải thiện nhẹ trên test (`qAcc` +1.89 pp) và trên các subcategory `video`, `illusion`,
`math`, `chart`; trong khi `ocr` giảm 1.43 pp `qAcc` và dev giảm 0.74 pp `qAcc`. Theo độ
khó: nhóm `hard` tăng `qAcc` +1.02 pp / `fAcc` +2.12 pp / `aAcc` +0.74 pp; nhóm `easy` không
đổi ở cả ba metric.

## 6B. Selective Mitigation: Stage 1 đã khóa trên repo vs thí nghiệm khảo sát Stage 2 trên GPU

### 6B.1. Stage 1 — Selective Mitigation Router (đã khóa trên repo)

Stage 1 đã chốt trên repo là `worker/hallusion/mitigation_router.py` (Selective VCD + OCR-Override
U4), đo trên Qwen3-VL-4B Frozen Test (`docs/HALLUSIONBENCH_FINAL_REPORT.md` mục 4.2):

| Chế độ Detector | `τ` (`dev`) | Baseline Test `qAcc` | Always-VCD Test `qAcc` | Hybrid OCR+VCD Test `qAcc` (tiết kiệm VCD) | Fixed/Broken (Always vs Hybrid) |
|---|---:|---:|---:|---:|---|
| `single_sample` | `0.55` | 35.33% | 37.22% | **35.96%** (`97.2%`) | `23/19` vs `17/10` |
| `paired_audit` | `0.35` | 35.33% | 37.22% | **37.85%** (`70.5%`) | `23/19` vs `27/16` |

- **TR-S1.2 (kiểm thử tay 20/20 ca Qwen3-VL-4B):** **hoàn tất** — người thực hiện tự mở ảnh và
  tự chốt nhãn (không do AI sinh nhãn). Tổng hợp tự động (ngoài Git):
  `artifacts/hallusion/review/summary_truong/manual_mitigation_summary.{json,md}`.
  - Phân bố nhãn: `real_fix = 11`, `prevented_regression = 3`, `still_hallucinated = 4`,
    `new_regression = 1`, `unclear = 1`.
  - Positive effect = `14` (`real_fix + prevented_regression`), negative = `1`
    (`new_regression`), net = **`+13`**; tiêu chí dương > âm **đạt**.
  - An toàn: `0` ca `v=0` (0 vi phạm), `4` ca `chart` (0 can thiệp OCR); không trùng lặp
    reviewer/sample; 20/20 dòng đủ `human_verdict_after`, `evidence_note`, `fallback_suggestion`.
  - 2 ví dụ Trước/Sau đưa vào báo cáo: dòng 1 (`hb-VS-ocr-0-1-0-v1`, `real_fix` — OCR-Override
    sửa đúng Baseline sai) và dòng 13 (`hb-VD-illusion-30-1-0-v2`, `new_regression` — VCD lật đáp
    án đúng thành sai); xem `artifacts/hallusion/review/tr_s1_2_examples.md` (ngoài Git).

### 6B.2. Thí nghiệm khảo sát Stage 2 trên GPU (Kaggle 29/12/2026 — trước khi build Stage 2 Option A)

Các tuyến **`P10 / P13_Esel_O_pos / P13+PA2 / P13+PA3`** dưới đây là thử nghiệm khảo sát Stage 2
trên Kaggle (lúc đó chưa build vào repo chính), dùng để chốt thiết kế Stage 2; **không phải
Stage 1 đã khóa ở mục 6B.1**. **P14 bị loại** vì chi phí GPU ~2.87× và lợi ích không có ý nghĩa
thống kê (`p = 0.2067` trong báo cáo chi phí 3 mô hình).

Lần chạy Kaggle T4 x2 ngày 29/12/2026 (`hallusionbench-stage2-qwen3`) xác minh độc lập trên
Qwen3-VL-4B:

- **Toàn vẹn:** `1129/1129` mẫu; `v=0` giữ nguyên 100%; `chart` trong PA-2/OCR = `0/0`;
  baseline Test `qAcc = 35.33%`, lệch tái lập `0.00%` (PASS).
- **Frozen Test (795 mẫu):**

| Phương pháp | Test `qAcc` | `ΔqAcc` vs Baseline | 95% CI `ΔqAcc` | BalAcc | MCC | Fix/Brk (net) | McNemar `p` | GPU thêm |
|---|---:|---:|---|---:|---:|---|---:|---:|
| Baseline | 35.33% | — | — | 68.29% | 0.3697 | — | — | 0p |
| `P10_C1_O_pos` | 36.91% | +1.58 pp | [-0.30, +3.85] | 69.24% | 0.3914 | +13/-4 (+9) | 0.0490 | +0.0p |
| `P13_Esel_O_pos` | 38.17% | +2.84 pp | [+0.62, +5.73] | 69.73% | 0.3972 | +24/-14 (+10) | 0.1433 | +3.8p |
| `Stage2B_P13+PA2` | 38.17% | +2.84 pp | [+0.63, +5.64] | 70.06% | 0.4044 | +26/-13 (+13) | 0.0533 | +10.1p |
| `Stage2B_P13+PA3` | 37.85% | +2.52 pp | [-0.64, +5.97] | 69.56% | 0.3988 | +33/-21 (+12) | 0.1337 | +48.9p |
| `Stage2B_P13+PA2+PA3` | 37.54% | +2.21 pp | [-0.62, +5.31] | 69.42% | 0.3944 | +33/-23 (+10) | 0.2288 | +55.1p |

- P13 đạt `qAcc` Test 38.17% (`+2.84 pp`), Full 40.71% (`+1.77 pp`) và chỉ gọi VCD ~17%
  (tiết kiệm ~83% GPU VCD so với always-VCD). Trên Qwen3, PA-2 giữ nguyên `qAcc` nhưng tăng
  BalAcc/MCC và net fixed (+13) với ~+10.1 phút GPU; PA-3 tốn ~45–49 phút GPU và làm giảm
  `qAcc` so với P13 nên không được khuyến nghị cho Qwen3.
- **Cập nhật Stage 2 Option A (commits `d28d378`–`523b05a`, `3a2dcac`, `a457224`):** spec/plan
  Stage 2 và code Option A đã có trên repo (`mitigation_router.py --stage2`, `P13` mặc định,
  `P13_PA2_ocr_table` opt-in, U5 risk gate). Task 4 (PA-2 runtime/runner) đã hoàn tất phần code
  và test CPU trên fixture giả lập: `build_pa2_ocr_grounded_prompt` lọc `conf >= 0.55`, gắn
  `LARGE_TITLE` (`h_rel >= 0.08`) / `BODY` (`0.03 <= h_rel < 0.08`) / `SMALL_FINEPRINT`
  (`h_rel < 0.03`), sắp xếp theo `(area_rel, h_rel, conf)`, tối đa 20 dòng, fallback
  `- (no confident text detected)`; `runner.py --mode pa2` chỉ chạy `v in {1, 2}` và
  `subcategory in {"ocr", "table"}`, cache OCR nguyên tỷ lệ riêng
  `pa2_ocr_cache/<sha256>.json` (`width`, `height`, `lines`, kiểm chứng ảnh nhỏ `200×150` không
  bị phóng `2×`), hỗ trợ `--sample-ids-file` (JSON/text, giao `--split` trước `--offset/--limit`,
  resume) và `audit` partial VCD (`--allow-partial-vcd`). Artifact Stage 2 thật của nhóm đã được
  đối chiếu: `pa2_records.jsonl` Qwen3 (`380` dòng legacy hợp lệ `380/380` theo
  `validate_pa2_record`, `0 chart`, `0 v=0`, `0` prompt rỗng) và `selective_vcd_test_ids.json`
  (`106` `sample_id` test, `0` `v=0`). Kiểm chứng sau đồng bộ: `worker/tests` `318` tests OK,
  `d05/tests` `14` OK, `d03.test_mmhal_jury` `9` OK, `npm test` `33/33`, `npm run build` OK,
  fixture demo OK.

### 6B.3. Stage 2 Option A chính thức trên repo (3 mô hình — Frozen Test)

Số liệu chuẩn lấy từ `artifacts/hallusion/<model>/stage2_mitigation_report.{json,md}` (sinh bởi
`mitigation_router.py --stage2`; không ghi đè bởi folder Kaggle khảo sát cũ). Quy ước: fit 100%
trên Dev (334 mẫu), chấm một lần trên Frozen Test (795 mẫu); `P13_Esel_O_pos` là preset mặc định,
`P13_PA2_ocr_table` là opt-in.

| Model | Test Baseline `qAcc` | P13 `qAcc` | P13+PA2 `qAcc` | Full Honest P13+PA2 `qAcc` | U5 monotonic | `v=0` / `chart` vi phạm |
|---|---:|---:|---:|---:|---|---:|
| `smolvlm2-2.2b-instruct` | 23.34% | 27.13% | 29.34% | 31.19% | yes | 0 / 0 |
| `qwen3-vl-4b-instruct` | 35.33% | 38.80% | 38.80% | 41.15% | yes | 0 / 0 |
| `phi4-multimodal-instruct` | 21.45% | 29.97% | 30.91% | 32.52% | no | 0 / 0 |

#### Qwen3-VL-4B — 4 preset Stage 2 Option A (Frozen Test, 795 mẫu)

Dev-fitted params: `b0 = 0.00`, `b_base = +0.25`, `b_vcd = +0.50`, `delta = 1.50`, `b_pa2 = 0.00`;
U5 thresholds `green_min = 1.50`, `yellow_min = 0.50`.

| Preset | Test `qAcc` | `fAcc` | `aAcc` | BalAcc | MCC | Fixed/Broken (Net) | McNemar `p` | VCD calls | PA-2 calls | GPU thêm (phút) |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `baseline` | 35.33% | 47.15% | 69.43% | 68.29% | 0.3697 | 0/0 (+0) | 1 | 0 | 0 | 0.00 |
| `P08_C0_O_pos` | 36.91% | 48.78% | 70.44% | 69.28% | 0.3902 | 10/2 (+8) | 0.03857 | 0 | 0 | 0.00 |
| `P10_C1_O_pos` | 36.91% | 48.78% | 70.57% | 69.24% | 0.3914 | 13/4 (+9) | 0.04904 | 0 | 0 | 0.00 |
| `P13_Esel_O_pos` (default) | 38.80% | 49.59% | 71.45% | 70.16% | 0.4098 | 25/9 (+16) | 0.009041 | 106 | 0 | 2.95 |
| `P13_PA2_ocr_table` (opt-in) | 38.80% | 49.59% | 71.82% | 70.48% | 0.4173 | 26/7 (+19) | 0.001319 | 100 | 131 | 5.81 |

Full Honest (5-fold group Dev OOF + Frozen Test): Baseline `38.94%` → P13 `40.93%` → P13+PA2
`41.15%`; P13+PA2 đạt BalAcc `70.84%`, MCC `0.4259`, fixed/broken `26/9` (`p = 0.005988`).

#### Qwen3-VL-4B — U5 Risk Zones (Frozen Test Visual)

| Preset | `GREEN_VERIFIED` | `GREEN_AUTO_ACCEPT` | `YELLOW_MITIGATE` | `RED_NEEDS_REVIEW` |
|---|---:|---:|---:|---:|
| `P13_Esel_O_pos` | 100.00% (46/46) | 71.53% (392/548) | 68.09% (32/47) | 55.88% (19/34) |
| `P13_PA2_ocr_table` | 100.00% (36/36) | 72.28% (399/552) | 69.09% (38/55) | 59.38% (19/32) |

Trên cả 3 mô hình, `178/178` mẫu `v=0` giữ nguyên Baseline (`vcd_invoked = pa2_invoked = false`,
`risk_zone = GUARD_UNTOUCHED`) và `0` mẫu `chart` bị OCR/PA-2 can thiệp. Riêng Phi-4, U5 không
đơn điệu (`GREEN 70.56% > YELLOW 50.32% < RED 55.67%`) nên được ghi nhận là hạn chế của mô hình
trong báo cáo tổng hợp, không ảnh hưởng các bước kiểm tra an toàn.

#### Kiểm thử tay 64 ca Stage 2 (theo mẫu chung của nhóm)

- **Phủ:** 64 dòng khác nhau (`trung` 24, `truong` 20, `vu` 20), 0 trùng lặp reviewer/sample.
- **Kết quả:** `real_fix = 32`, `prevented_regression = 8` → positive `40`; `new_regression = 6` →
  negative `6`; `still_hallucinated = 11`, `unclear = 7`; **net positive = +34**.
- **An toàn & chấp nhận:** `2` ca `v=0` giữ Baseline (0 vi phạm), `20` ca `chart` không bị OCR can
  thiệp (0 vi phạm); tiêu chí positive > negative, safety, overlap đều **PASS**. Tổng hợp ngoài
  Git: `artifacts/hallusion/review/mitigation_summary_64/manual_mitigation_summary.{json,md}`.

Ghi chú: kết quả kiểm thử tay 64 ca này là của Stage 2 Option A toàn nhóm; TR-S1.2 (20 ca Qwen3
ở mục 6B.1) là kiểm thử Stage 1 riêng của Trường, không cộng dồn vào 64 ca.

## 7. Kiểm tra tính toàn vẹn & Run Bundle

- **`runner audit`** (Commit 1) trên 3 file GPU: `status = passed`,
  `counts = {baseline: 1129, perturb: 951, vcd: 1129}`, `duplicates = {0, 0, 0}`,
  `visual_input_counts = {0: 178, 1: 447, 2: 504}`,
  `v0_copy_parity = {checked: 178, mismatches: 0}`,
  `vcd_applied_counts = {v0_false: 178, v1_true: 447, v2_true: 504}`,
  `vcd_config = {schedule: sigmoid, alpha: 1.0, beta: 0.1, noise_step: 500, seed: 42}`,
  `forbidden_gt_keys = 0`. Lệnh này kiểm tra đủ số dòng, không trùng `sample_id`, cùng
  `run_id`/`model_id`/`model_revision`/`dataset_revision` giữa baseline và VCD, perturb khớp
  đúng tập `visual_input ∈ {1,2}`, toàn bộ `v=0` copy parity và `applied = False`, toàn bộ
  visual `applied = True`, và không rò khóa GT.
- **`python -m worker`**:
  - `run_bundle_single_sample.json`: `samples = 1129`, `outputs = 1129`, `findings = 1230`.
  - `run_bundle_paired_audit.json`: `samples = 1129`, `outputs = 1129`, `findings = 2181`.
- **Kiểm thử:** `worker/tests/test_hallusion_runtime.py` có 48 test (gồm các test audit,
  Qwen3 text-only fallback, score_yesno 1-step với byte-level BPE, VCD KV-cache 2 nhánh);
  toàn bộ `worker/tests` có 318 test pass (sau khi đồng bộ Task 2/5 của Vũ và Task 4 của Trường);
  `python -m worker contracts/examples/premise-demo.json` chạy thành công. Các số liệu trong tài
  liệu này đến từ lần chạy model thật trên Kaggle T4, không phải từ fixture.
- **Rà tay 70 ca:** giữ nguyên 70 `sample_id` và thứ tự của pack chung, thay `response`/metadata
  sang Qwen3-VL-4B-Instruct (`run_id` `hb-qwen3-vl-4b-instruct`, `model_id`
  `Qwen/Qwen3-VL-4B-Instruct`, `annotation_id = ann::hb-qwen3-vl-4b-instruct::<sample_id>`).
  Hai file nằm ngoài Git tại `artifacts/hallusion/review-pack-70/`: `manual_review_70.csv` (bản
  trắng Qwen3) và `manual_review_70_truong.csv` (bản chấm độc lập của Trường, UTF-8 BOM). Tài
  liệu này không chứa đáp án từng mẫu.

## 8. Lệnh tái lập & kiểm tra

Các bước chính đã chạy trên dữ liệu thật (`$M` là thư mục kết quả Qwen3-VL ngoài Git
`artifacts/hallusion/qwen3-vl-4b-instruct`):

```powershell
$M = "artifacts\hallusion\qwen3-vl-4b-instruct"
$D = "artifacts\datasets\hallusionbench\HallusionBench.json"
$IMG = "artifacts\datasets\hallusionbench\images"
$CACHE = "artifacts\hallusion\ocr-cache"
$S = "artifacts\hallusion\splits_v1.json"

python -m worker.hallusion.ocr_verify --dataset $D --image-root $IMG --cache-dir $CACHE `
  --baselines "$M\baseline_records.jsonl" --cache-only --align-sha-to-disk `
  --write-ocr-results --report-out "$M\ocr_verify_report.json"

python -m worker.hallusion.decision_tree --baseline "$M\baseline_records.jsonl" `
  --dataset $D --splits $S --output "$M\cause_labels.jsonl" `
  --summary-out "$M\decision_tree_summary.json"
python -m worker.hallusion.decision_tree --baseline "$M\vcd_records.jsonl" `
  --dataset $D --splits $S --output "$M\vcd_cause_labels.jsonl" `
  --summary-out "$M\vcd_decision_tree_summary.json"

python -m worker.hallusion.d1_invariance --baseline "$M\baseline_records.jsonl" `
  --output "$M\d1_results.jsonl" --causes "$M\cause_labels.jsonl" `
  --evaluation-output "$M\d1_eval.json"
python -m worker.hallusion.d2_sensitivity --baseline "$M\baseline_records.jsonl" `
  --perturb "$M\perturb_records.jsonl" --output "$M\d2_signals.jsonl" `
  --causes "$M\cause_labels.jsonl" --splits $S --evaluation-output "$M\d2_eval.json"

# prob_detector: fit -> predict -> evaluate cho từng mode
# single_sample: --ocr "$M\ocr_results.jsonl"
# paired_audit:  --ocr "$M\ocr_results.jsonl" --d1 "$M\d1_results.jsonl"
# (xem đầy đủ tham số trong artifacts hoặc docs/HALLUSIONBENCH_PHI4_DETECT_SUMMARY.md)

python -m worker.hallusion.vcd_report --baseline "$M\baseline_records.jsonl" `
  --vcd "$M\vcd_records.jsonl" --dataset $D --splits $S `
  --output "$M\vcd_report.json" --markdown-out "$M\vcd_report.md"

python -m worker.hallusion.bundle_export --baseline "$M\baseline_records.jsonl" `
  --causes "$M\cause_labels.jsonl" --detector "$M\detector_single_sample.jsonl" `
  --detector-mode single_sample --output "$M\run_bundle_single_sample.json"
python -m worker.hallusion.bundle_export --baseline "$M\baseline_records.jsonl" `
  --causes "$M\cause_labels.jsonl" --detector "$M\detector_paired_audit.jsonl" `
  --detector-mode paired_audit --output "$M\run_bundle_paired_audit.json"
python -m worker "$M\run_bundle_single_sample.json"
python -m worker "$M\run_bundle_paired_audit.json"

python -m worker.hallusion.runner audit `
  --baseline "$M\baseline_records.jsonl" `
  --perturb "$M\perturb_records.jsonl" `
  --vcd "$M\vcd_records.jsonl"
```

Kết quả kiểm tra chính:

- `ocr_verify`: `passed=True | det=True chart=0 v0=0 | eval=101/255 | claim_acc=87/101 (86.14%) | TP=14 FP=10 TN=73 FN=4 | Prec=0.5833 Rec=0.7778 F1=0.6667`.
- `runner audit`: `status=passed | counts 1129/951/1129 | duplicates 0/0/0 | v0 parity 178/178 | forbidden_gt_keys=0`.
- `python -m worker` cho `run_bundle_single_sample.json`: `samples=1129, outputs=1129, findings=1230`.
- `python -m worker` cho `run_bundle_paired_audit.json`: `samples=1129, outputs=1129, findings=2181`.
- `ocr_conflict_signal` có trọng số khác `0.0` trong cả hai `prob_model_*.json`.
- Kiểm thử trước commit: `python -m unittest discover -s worker/tests -p "test_hallusion_runtime.py" -v`,
  `python -m unittest discover -s worker/tests -v` và
  `python -m worker contracts/examples/premise-demo.json` đều pass.

Không có file nào trong `artifacts/` được commit lên Git.

## 9. Chuẩn bị Stage 3A/3B (chưa chạy GPU)

Phần này ghi nhận các thay đổi mã và phân tích CPU cục bộ cho Stage 3; **không phải** kết quả
chạy model thật. Các hạng mục cần GPU/Kaggle (Mini-Benchmark 30 mẫu, `vcd_fast`/`sym_pilot`
trên `dev`, Qwen2.5-VL-7B và bảng tốc độ 4 model) vẫn chờ chạy và chưa có số liệu trong tài liệu.

- **Kiểm tra `±100` cũ của Qwen3 (CPU, chỉ đọc kết quả Stage 2 đã có):** trong
  `vcd_records.jsonl` có 724/1129 dòng có `|margin| >= 99.999`; tất cả đều có cặp
  `(logit_yes, logit_no)` bằng `(0, -100)` hoặc `(-100, 0)` do `extract_yes_no_probs` áp sàn
  `LOG_PROB_FLOOR = -100.0` khi log-prob không hữu hạn. Baseline không có dòng `±100` nào
  (margin trong khoảng `-26.172..25.750`); 724/724 dòng giữ nguyên Yes/No và 0 dự đoán bị đổi.
  Phân bố theo `visual_input`: v0=0, v1=358, v2=366; có 110 dòng `chart`. Báo cáo prep và 5 ca
  ứng viên nằm ngoài Git tại `artifacts/reports/stage3a_qwen3_pm100_audit_prep.md` và
  `artifacts/reports/stage3a_qwen3_pm100_candidates.csv`. **Chưa rà tay thị giác**; trạng thái
  `pending_human_visual_check`.
- **Mã Stage 3 đã chuẩn bị:** `--mode vcd_fast` dùng `vcd_one_step_shared` (blend không cắt
  `(1+alpha)*orig - alpha*noisy`) và `--mode sym_pilot` (trung bình xác suất Yes/No của prompt
  chuẩn và prompt đảo thứ tự Yes/No); hỗ trợ Qwen2.5-VL trong `model_runtime.py`/`mmhal_models.py`
  với revision ghim `cc594898137f460bfe9f0759e9844b3ce807cfb5`; bộ phân loại dataset offline
  `shared/dataset-classifier.mjs`.
- **Kiểm thử cục bộ sau thay đổi:** `worker/tests/test_hallusion_runtime.py` 81 test pass;
  toàn bộ `worker/tests` 349 test pass; `apps/api/test/classifier.test.js` 6 test pass;
  `npm test` 33 test pass; `npm run build` thành công; `python -m worker
  contracts/examples/premise-demo.json` chạy thành công. Các kiểm thử runtime mới dùng model/
  processor giả (chưa xác nhận đường Qwen2.5 thật trên `transformers` trong môi trường Kaggle).
