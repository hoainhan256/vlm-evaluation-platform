# Gói lõi HallusionBench (`worker/hallusion`) — Bàn giao phần việc Trung (`T1`–`T4`)

Tài liệu tóm tắt những gì **Nguyễn Thành Trung** đã hoàn thành và đẩy lên nhánh chung **`feat/hallusionbench`** để **Lê Huy Trường (`TR1`–`TR4`)** và **Nguyễn Tấn Vũ (`V1`–`V4`)** kéo về tích hợp song song ngay.

> **Trạng thái hiện tại:** Đã hoàn thành trọn bộ code lõi `T1`–`T4` (11 file, thuần thư viện chuẩn Python 3.11+, không cần GPU hay thư viện ngoài để chạy unit test). Toàn bộ kiểm thử hiện tại đều PASS (`test_hallusion_core.py`: 31/31, `worker/tests`: 107/107, `npm test`: 56/56, `npm run build`: PASS — chạy trên fixture tổng hợp).

---

## 1. Kéo code & kiểm tra môi trường (Trường & Vũ chạy đầu tiên)

```powershell
git fetch origin
git switch feat/hallusionbench
git pull --rebase origin feat/hallusionbench
python -m unittest discover -s worker/tests -p "test_hallusion_core.py" -v
```

Nếu thấy `Ran 31 tests ... OK`, môi trường đã sẵn sàng.

---

## 2. Những gì Trung đã hoàn thành (`T1`–`T4`)

| Mã việc | File | Chức năng chính |
|---|---|---|
| **`T1`** | `worker/datasets/hallusionbench.py` | Giữ tương thích 100% với B05; bổ sung fallback `.png`/`.PNG` (có cache thư mục + kiểm tra chống thoát thư mục gốc/symlink); tự gắn cờ Kuroshio `data_quality_flag="source_label_conflict"` tại `VS/map/set 10/figure 2/question 1` *(không sửa `reference` gốc)*; gắn `media_kind="video_montage"` cho `subcategory=="video"`; tự suy diễn `difficulty` cấu trúc (`easy`/`hard`) khi dữ liệu nguồn chưa có. |
| **`T2`** | `worker/hallusion/models.json` | Khóa **3 mô hình dùng chung đã chốt với Nhóm 3** kèm commit SHA cố định (`SmolVLM2-2.2B-Instruct`, `Qwen3-VL-4B-Instruct`, `Phi-4-multimodal-instruct`), prompt thống nhất `"{question}\nAnswer with Yes or No only."` và `max_new_tokens=32`, `do_sample=False`. |
| **`T2`** | `worker/hallusion/schemas.py` | Bộ kiểm tra hợp đồng dữ liệu **Contract A–E** (`validate_contract_a_record`..`validate_contract_e_record`), chống rò rỉ nhãn chuẩn đệ quy (kể cả dict lồng trong list/tuple), kiểm tra số hữu hạn (`NaN`/`Inf`) và tổng xác suất `P(Yes)+P(No)=1`, đọc/ghi JSONL streaming an toàn với Unicode line separators (`\u2028`/`\u2029`), ghi JSON nguyên tử `atomic_write_json` (`allow_nan=False`), và `guard_distinct_paths` chặn ghi đè `input==output`. |
| **`T2`** | `worker/hallusion/splits.py` | Chia tập **Dev 30% / Test 70%** phân tầng theo `(category, subcategory)` trên khóa nhóm chủ đề `group_id = "{category}-{subcategory}-{set_id}"` *(tránh trùng `set_id="0"` giữa các subcategory)*, kiểm chứng không giao nhau `verify_no_group_leakage`, lưu/đọc `splits_v1.json` có kiểm tra chống sửa lệch, kèm CLI `python -m worker.hallusion.splits`. |
| **`T2`** | `worker/hallusion/fixtures.py` | Bộ **24 mẫu giả lập tổng hợp** phủ đủ 8 `subcategory` (`ocr`, `table`, `chart`, `illusion`, `map`, `math`, `figure`, `video`), đủ `v=0` (4 mẫu), `v=1` (11 mẫu), `v=2` (9 mẫu), có đủ ca Kuroshio, `video` thiếu cặp, `technical_error`, `format_violation`, và sinh sẵn đủ 5 hợp đồng **Contract A–E** để Trường & Vũ code và test ngay từ Ngày 1 mà không cần chờ GPU. |
| **`T3`** | `worker/hallusion/decision_tree.py` | Cài chuẩn **cây quyết định bài gốc Figure 3** (`eval_all` + `eval_pair_all`), xuất **Contract C** (`Correct`/`LH`/`VI`/`Mix`/`technical_error`/`format_violation`, kèm `is_lh_strict`, `is_lh_inclusive`, `incomplete_control_pair`), tính 2 tầng chỉ số `metrics` (khớp B06) & `clean_metrics` (tách lỗi kỹ thuật/định dạng/Kuroshio), hỗ trợ cả Contract A lẫn Contract D, kèm CLI `python -m worker.hallusion.decision_tree`. |
| **`T3`** | `worker/evaluators/hallusionbench.py` | Giữ tương thích ngược 100% với B06/Hub; bổ sung `score_hallusionbench_diagnostic()` trả `(cause_records_contract_c, summary)`, thêm khóa phụ `"diagnostic"` trong `score_hallusionbench_rows()`, và giữ `data_quality_flag`/`group_id` trong `samples[].metadata`. |
| **`T4`** | `worker/hallusion/vcd_report.py` | So sánh Baseline (Contract A) vs VCD (Contract D): báo cáo trước/sau/delta của `qAcc`, `fAcc`, `aAcc`, `clean_*`, mức giảm `LH`/`VI`/`Mix`, ma trận chuyển trạng thái cấp câu & cấp cặp, phân rã theo `category`/`subcategory`/`visual_input`/`difficulty`/`split`, khóa cứng `v=0` không bị sửa + xuất Markdown & CLI `python -m worker.hallusion.vcd_report`. |
| **`T4`** | `worker/hallusion/bundle_export.py` | Ghép Contract A/D + Contract C + (tùy chọn) Contract E (hỗ trợ `--detector-mode single_sample|paired_audit`) thành `run-bundle.json` v1.0 đã kiểm tra qua `validate_run_bundle`, kèm CLI `python -m worker.hallusion.bundle_export`. |
| **`T2`–`T4`** | `worker/hallusion/__init__.py` & `worker/tests/test_hallusion_core.py` | Xuất toàn bộ API công khai và bộ 31 unit test kiểm chứng toàn diện `T1`–`T4`. |

---

## 3. Hướng dẫn tích hợp nhanh cho từng thành viên

### A. Dành cho Lê Huy Trường (`TR1`–`TR4`: Inference, `P(Yes)`, `v=0`, Perturb, VCD)
- **Đọc cấu hình 3 mô hình dùng chung:**
  ```python
  from worker.hallusion import get_model_spec, load_models_config
  cfg = load_models_config()
  spec = get_model_spec("smolvlm2-2.2b-instruct")  # hoặc qwen3-vl-4b-instruct, phi4-multimodal-instruct
  ```
- **Kiểm tra & ghi đầu ra chuẩn Contract A / B / D:**
  ```python
  from worker.hallusion import (
      validate_contract_a_record,
      validate_contract_b_record,
      validate_contract_d_record,
      write_jsonl,
  )
  write_jsonl(out_path, records, validator=validate_contract_a_record)
  ```
- **Các quy tắc validator sẽ tự động kiểm tra (và báo lỗi nếu sai):**
  - Cấm tuyệt đối mọi khóa đáp án chuẩn (`gt_answer`, `reference`, `label`,...) kể cả lồng trong dict/list/tuple.
  - `status == "completed"` ⇔ `raw_response` là `str` và `error is None`; `status == "failed"` ⇔ `raw_response is None` và `error` khác rỗng.
  - `yes_no_probs`: số hữu hạn, `abs(p_yes + p_no - 1.0) <= 1e-4`, `abs(margin - (logit_yes - logit_no)) <= 1e-4`.
  - `v=0` (`visual_input == 0`): `figure_key=None`, `image_ref=None`; với **Contract D (VCD)** bắt buộc `vcd_config.schedule == "sigmoid"` và với `v=0` bắt buộc `vcd_config.applied == False` + giữ nguyên `raw_response` của baseline.
  - Khuyến nghị ghi thêm `group_id`, `figure_id`, `question_id` vào Contract A/D để nối trực tiếp với `splits.py` và `decision_tree.py`.

### B. Dành cho Nguyễn Tấn Vũ (`V1`–`V4`: Tier 1, D1, D2/AUROC, OCR, `p_hallucination`, 70 ca rà tay)
- **Lấy dữ liệu giả lập chạy test ngay từ Ngày 1 (không cần chờ GPU):**
  ```python
  from worker.hallusion import (
      build_fixture_contract_a,   # 24 mẫu baseline (0% GT)
      build_fixture_contract_b,   # 20 mẫu perturb gray/swap (0% GT)
      build_fixture_contract_c,   # (24 nhãn nguyên nhân LH/VI/Mix/Correct, summary)
      build_group_splits,         # chia Dev 30% / Test 70% theo group_id
      verify_no_group_leakage,
      validate_contract_e_record,
  )
  ```
- **Các quy tắc quan trọng khi ghép với lõi của Trung:**
  - Mọi hàm detect (`tier1`, `d1`, `d2`, `ocr_check`, `prob_detector.predict`) chỉ đọc **Contract A + B** (0% `gt_answer`).
  - Dùng chung `splits.py` (`load_splits_json` / `build_group_splits`) khi fit hiệu chuẩn trên **Dev (30%)** và đánh giá AUROC / AUPRC / Brier / ECE trên **Test (70%)**.
  - Dùng `is_lh_strict` (`cause == "LH"`) và `is_lh_inclusive` (`cause in {"LH", "Mix"}`) từ **Contract C**; loại mẫu `is_technical_error`, `is_format_violation`, `incomplete_control_pair` khỏi mẫu số AUROC.
  - Chặn 100% `subcategory == "chart"` khỏi OCR.
  - Khi xuất **Contract E** (`detector_predictions.jsonl`), kiểm tra qua `validate_contract_e_record`: hỗ trợ `detector_mode` là `"single_sample"` hoặc `"paired_audit"`, khuyến nghị ghi kèm `group_id`, mỗi phần tử trong `findings[]` có đúng 4 khóa (`detector_id`, `claim`, `verdict`, `evidence`), và các số trong `signals` phải hữu hạn (không `NaN`/`Inf`).

---

## 4. Chạy thử pipeline mẫu trên 24 fixture (để kiểm tra luồng đầu cuối)

```powershell
# 1. Tạo trọn bộ fixture vào artifacts/hallusion/demo-test (ngoài Git)
python -c "from pathlib import Path; from worker.hallusion.fixtures import write_fixture_pack; print(write_fixture_pack(Path('artifacts/hallusion/demo-test')))"

# 2. Chia tập -> Cây quyết định -> Báo cáo VCD -> Xuất run-bundle.json
python -m worker.hallusion.splits --dataset artifacts/hallusion/demo-test/dataset.json --output artifacts/hallusion/demo-test/splits_cli.json
python -m worker.hallusion.decision_tree --baseline artifacts/hallusion/demo-test/baseline_records.jsonl --dataset artifacts/hallusion/demo-test/dataset.json --splits artifacts/hallusion/demo-test/splits_cli.json --output artifacts/hallusion/demo-test/causes_cli.jsonl --summary-out artifacts/hallusion/demo-test/summary_cli.json
python -m worker.hallusion.vcd_report --baseline artifacts/hallusion/demo-test/baseline_records.jsonl --vcd artifacts/hallusion/demo-test/vcd_records.jsonl --dataset artifacts/hallusion/demo-test/dataset.json --splits artifacts/hallusion/demo-test/splits_cli.json --output artifacts/hallusion/demo-test/vcd_report.json --markdown-out artifacts/hallusion/demo-test/vcd_report.md
python -m worker.hallusion.bundle_export --baseline artifacts/hallusion/demo-test/baseline_records.jsonl --causes artifacts/hallusion/demo-test/causes_cli.jsonl --detector artifacts/hallusion/demo-test/detector_single_sample.jsonl --output artifacts/hallusion/demo-test/run-bundle.json
python -m worker artifacts/hallusion/demo-test/run-bundle.json
```

---

## 5. Nhắc lại ranh giới file & quy tắc Git trên nhánh `feat/hallusionbench`
- **File của Trường:** `worker/model_adapters/*`, `worker/hallusion/{probs,model_runtime,perturb,vcd,runner}.py`, `worker/tests/test_hallusion_runtime.py`.
- **File của Vũ:** `worker/hallusion/{tier1,d1_invariance,d2_sensitivity,auroc,ocr_check,prob_detector,review_pack}.py`, `worker/tests/test_hallusion_detect.py`.
- **Không chỉnh sửa** 11 file lõi của Trung nêu ở Mục 2 nếu chưa trao đổi trước; luôn `git add` đúng file của mình, chạy test pass, `git pull --rebase origin feat/hallusionbench` trước khi push; **cấm `git push --force`** và **không commit** ảnh thật, `.jsonl` chạy thật, cache OCR, trọng số hay `.env`.
