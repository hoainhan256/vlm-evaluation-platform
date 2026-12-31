# HallusionBench Core, Detection & Mitigation Package (`worker/hallusion`)

Gói `worker/hallusion` triển khai toàn bộ pipeline **HallusionBench** của Nhóm 2 (`feat/hallusionbench`), bao gồm: chuẩn hóa dữ liệu & hợp đồng (`Contract A–E`, `PA-2`), suy luận & VCD Sigmoid, phát hiện ảo giác 3 tầng (`D1`/`D2`/`OCR v2`/`p_hallucination`), định tuyến giảm ảo giác Stage 1 & **Stage 2 Option A + Cổng rủi ro `U5`**, công cụ kiểm toán rà tay, và cầu nối Web (`worker/detect_hallusion.py`).

## 1. Cấu trúc module

| Nhóm | Module | Chức năng chính |
|---|---|---|
| **Core & Hợp đồng** | `models.json`, `schemas.py`, `splits.py`, `fixtures.py` | Khóa 3 mô hình dùng chung (commit SHA), kiểm tra hợp đồng `Contract A–E` & `validate_pa2_record` (chống rò rỉ GT, chặn `v=0` và `chart`), chia tập theo trọn `group_id` (`dev 30% / test 70%`, `overlap = 0`), bộ 24 fixture tổng hợp. |
| **Đánh giá & Báo cáo** | `decision_tree.py`, `vcd_report.py`, `bundle_export.py` | Cây quyết định nguyên nhân bài gốc Figure 3 (`Correct`/`LH`/`VI`/`Mix`), tách lỗi kỹ thuật/định dạng/Kuroshio (`source_label_conflict`), báo cáo Baseline vs VCD, xuất `run-bundle.json` v1.0. |
| **Runtime & Suy luận** | `probs.py`, `model_runtime.py`, `perturb.py`, `vcd.py`, `runner.py` | Trích xuất `P(Yes)`/`margin`, nhiễu ảnh `gray`/`swap`, VCD Sigmoid chuẩn bài gốc (`noise_step=500`, `alpha=1.0`, `beta=0.1`), `build_pa2_ocr_grounded_prompt`, CLI `runner.py` hỗ trợ `--mode baseline|perturb|vcd|pa2` và `--sample-ids-file`. |
| **Phát hiện 3 tầng & Rà tay** | `tier1.py`, `d1_invariance.py`, `d2_sensitivity.py`, `auroc.py`, `ocr_check.py`, `ocr_verify.py`, `prob_detector.py`, `review_pack.py` | D1 bất biến cặp, D2 độ nhạy nhiễu & AUROC, OCR v2 (`rapidocr-onnxruntime`, `0 chart`, `0 v=0`) + `classify_ocr_evidence_tier`, hiệu chuẩn `p_hallucination` trên `dev`, tổng hợp gói rà tay 210 ca, kiểm thử tay 64 ca và `summarize-u5-risk-zones`. |
| **Giảm ảo giác & Web Bridge** | `mitigation_router.py`, `register_web_runs.py`, `../detect_hallusion.py` | Stage 1 Selective VCD + OCR-Override; **Stage 2 Option A** (`P08_C0_O_pos`, `P10_C1_O_pos`, `P13_Esel_O_pos` mặc định, `P13_PA2_ocr_table` opt-in) + **Cổng rủi ro `U5`** (`GREEN_VERIFIED`, `GREEN_AUTO_ACCEPT`, `YELLOW_MITIGATE`, `RED_NEEDS_REVIEW`, `GUARD_UNTOUCHED`); xuất sidecar cho Web API. |

## 2. Nguyên tắc khoa học bất biến

1. **0% rò rỉ nhãn chuẩn (Anti-leakage):** Tuyệt đối không truyền `gt_answer`/`reference` vào prompt suy luận, Detector, `mitigation_router` hay `detect_hallusion.py`. Mọi tham số hiệu chuẩn chỉ fit trên tập `dev` (`49 group_id`).
2. **Bảo toàn 100% mẫu `v=0`:** `178/178` mẫu không có ảnh luôn giữ nguyên Baseline (`vcd_invoked = false`, `pa2_invoked = false`, `risk_zone = GUARD_UNTOUCHED`).
3. **Loại trừ hoàn toàn `chart` khỏi OCR/PA-2:** `0` mẫu `subcategory == "chart"` được phép can thiệp bởi `ocr_check` hay `pa2_ocr_grounded`.
4. **Dữ liệu thật nằm ngoài Git:** Ảnh dataset, tệp `.jsonl` chạy mô hình thật, cache OCR, trọng số và `.env` luôn nằm trong `artifacts/` (được `.gitignore` bỏ qua).

## 3. Lệnh CLI thường dùng

```powershell
# Kiểm thử toàn bộ gói HallusionBench trên CPU (không cần GPU)
python -m unittest discover -s worker/tests -v

# Chạy Stage 2 Option A + U5 Risk Gate (tùy chọn --vcd / --pa2 / --perturb)
python -m worker.hallusion.mitigation_router --stage2 `
  --baseline artifacts/hallusion/<slug>/baseline_records.jsonl `
  --vcd artifacts/hallusion/<slug>/vcd_records.jsonl `
  --ocr artifacts/hallusion/<slug>/ocr_results.jsonl `
  --perturb artifacts/hallusion/<slug>/perturb_records.jsonl `
  --pa2 artifacts/hallusion/<slug>/pa2_records.jsonl `
  --dataset artifacts/datasets/hallusionbench/HallusionBench.json `
  --splits artifacts/hallusion/splits_v1.json `
  --output-json artifacts/hallusion/<slug>/stage2_mitigation_report.json `
  --output-md artifacts/hallusion/<slug>/stage2_mitigation_report.md `
  --preset P13_PA2_ocr_table `
  --routed-out artifacts/hallusion/<slug>/routed_stage2_P13_PA2_ocr_table.jsonl

# Kiểm toán độc lập phân vùng rủi ro U5
python -m worker.hallusion.review_pack summarize-u5-risk-zones `
  --routed artifacts/hallusion/<slug>/routed_stage2_P13_PA2_ocr_table.jsonl `
  --dataset artifacts/datasets/hallusionbench/HallusionBench.json `
  --splits artifacts/hallusion/splits_v1.json `
  --output-dir artifacts/hallusion/<slug>/u5_audit

# Đăng ký 3 run cục bộ để xem trên Web (artifacts/runs/hb-web-*)
python -m worker.hallusion.register_web_runs --all
```

Xem chi tiết kết quả tổng hợp tại [docs/HALLUSIONBENCH_FINAL_REPORT.md](../../docs/HALLUSIONBENCH_FINAL_REPORT.md) và hợp đồng Web API tại [docs/HALLUSIONBENCH_WEB_CONTRACT.md](../../docs/HALLUSIONBENCH_WEB_CONTRACT.md).
