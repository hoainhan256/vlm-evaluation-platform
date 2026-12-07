# D02 Test Report — Kết quả kiểm thử & kiểm tra tương thích

> **Ngày chạy kiểm thử ban đầu:** 2026-12-06\
> **Môi trường thực tế:** Windows, Python `3.14.3`, Node.js `v24.14.0`, npm `11.9.0`

---

Kiểm tra tích hợp ngày 07/12/2026 trên Windows và Python 3.11: 17 test D02, 37 test worker và 35 test JavaScript đều đạt. Build frontend và lệnh demo worker đều chạy thành công. Các kiểm tra này dùng dữ liệu giả lập.

## 1. Kiểm thử Unit, CLI & UI Server của Pipeline D02 (`d02/tests/`)

Lệnh thực thi:

```powershell
python -m unittest discover -s d02/tests -v
```

**Kết quả:** `Ran 15 tests in 2.134s — OK` (`15/15` passed, `0` failed, `0` skipped) trên 9 tệp kiểm thử:

| File kiểm thử                          | Test case đã chạy                                                                  | Phạm vi xác minh                                                                                                                                                         | Kết quả |
| ---------------------------------------- | ------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| `d02/tests/test_registry.py`           | `test_register_save_load_and_missing_versions_marked_unknown`                       | Đăng ký nguồn, lưu/đọc JSON, giữ `unknown` khi thiếu version/revision                                                                                            | PASS      |
| `d02/tests/test_registry.py`           | `test_duplicate_source_id_rejected_by_default`                                      | Chặn ghi đè `source_id` trùng trừ khi `overwrite=True`                                                                                                              | PASS      |
| `d02/tests/test_ingest.py`             | `test_multi_format_and_fault_isolation`                                             | Đọc đồng thời `run_bundle` JSON, `pope` JSONL, `hallusion_bench` CSV; cô lập lỗi nguồn JSON hỏng không làm mất dữ liệu 3 nguồn hợp lệ               | PASS      |
| `d02/tests/test_ingest.py`             | `test_mmhal_inference_joins_template_metadata_and_keeps_missing_image`              | Nối metadata từ `response_template.json` sang `qwen3_mmhal_responses`                                                                                                 | PASS      |
| `d02/tests/test_validate_normalize.py` | `test_missing_required_fields_and_invalid_status`                                   | Phát hiện thiếu `sample_id`, thiếu `question`, `inference_status` không hợp lệ, thiếu `metadata`/`reference`                                              | PASS      |
| `d02/tests/test_validate_normalize.py` | `test_completed_without_response_is_error_and_queued_is_kept_ineligible`            | Bắt lỗi `completed` thiếu `response`; giữ mẫu `queued` trong inventory với cờ không đủ điều kiện                                                         | PASS      |
| `d02/tests/test_duplicate.py`          | `test_same_image_different_filename_model_dataset_question_and_exact_dup`           | Phát hiện `exact_duplicate`, cùng ảnh (SHA-256) khác tên file/model/dataset/question, và phân biệt ảnh thiếu file                                              | PASS      |
| `d02/tests/test_annotation.py`         | `test_valid_invalid_missing_fields_dispute_and_approval_protection`                 | Kiểm tra 3 nhãn hợp lệ, chặn nhãn sai/thiếu lý do/evidence trùng response, bảo vệ bản ghi `APPROVED`, phát hiện `DISPUTED`, phân xử và tính Cohen's Kappa | PASS      |
| `d02/tests/test_annotation.py`         | `test_kappa_not_applicable_when_single_annotator`                                   | Trả về `not_applicable` khi chỉ có 1 người chấm                                                                                                                     | PASS      |
| `d02/tests/test_split_leakage.py`      | `test_shared_image_and_group_stay_in_same_split_across_datasets_and_models`         | Gom chung split cho mẫu dùng chung ảnh khác model/dataset và mẫu chung `group_id`                                                                                    | PASS      |
| `d02/tests/test_split_leakage.py`      | `test_freeze_existing_evaluation_and_detect_planted_leakage`                        | Bảo toàn tập `evaluation` cũ khi bổ sung nguồn mới; bắt được leakage khi cố tình cài trùng                                                                 | PASS      |
| `d02/tests/test_split_leakage.py`      | `test_readiness_warns_when_dataset_too_small_and_unverified_rejected_from_official` | Cảnh báo khi số lượng mẫu/nhóm quá ít trước khi chia                                                                                                              | PASS      |
| `d02/tests/test_reports_e2e.py`        | `test_full_pipeline_exact_counts_and_quality_gates`                                 | Tích hợp đầu-cuối: ingest -> export CSV -> import CSV -> approve -> split -> leakage -> kiểm tra khớp số liệu & pass 12/12 quality gates                           | PASS      |
| `d02/tests/test_cli.py`                | `test_cli_end_to_end_and_all_pending_skips_disputed`                                | Kiểm thử CLI đầy đủ (`register-source` đến `report`) và xác nhận `--all-pending` bỏ qua mẫu `DISPUTED`                                                       | PASS      |
| `d02/tests/test_ui_server.py`          | `test_auto_loads_bundle_serves_safe_image_and_saves_csv`                            | Kiểm thử server cục bộ (`ui_server.py`): tự nạp bundle, trả ảnh an toàn trong thư mục cho phép và lưu `annotations_import.csv`                                  | PASS      |

---

## 2. Kết quả chạy thực tế trên workspace `d02/data/MMHalBench/` (`Qwen3-VL-4B-Instruct` trên `MMHal-Bench`)

Dữ liệu đầu vào đặt tại `d02/data/MMHalBench/` (ngoài Git) và chạy qua đầy đủ các bước của pipeline `d02/worker/cli.py` + `d02/annotator.html`:

**Số liệu quan sát thực tế từ các file báo cáo trong `d02/data/MMHalBench/reports/` (cập nhật 2026-12-06):**

- `source_inventory_report.json`: `sources = 1` (`mmhal-qwen3-run001`), `datasets = 1` (`Shengcao1006/MMHal-Bench`), `models = 1` (`Qwen/Qwen3-VL-4B-Instruct`), `runs = 1` (`qwen3-mmhal-run-001`), `unique_image_identities = 96`, `samples = 96`.
- `data_quality_report.json`: `total_samples = 96`, `eligible_samples = 96`, `ineligible_samples = 0`, `missing_or_unverified_image = 0`, `missing_response = 0`, `samples_with_validation_errors = 0`, `samples_with_duplicate_flags = 0`, `source_ingestion_errors = 0`, `image_status_breakdown = {"verified": 96}`, `inference_status_breakdown = {"completed": 96}`.
- `annotation_report.json`: `total_eligible_samples = 96`, `unlabeled = 0`, `correct = 75`, `false_premise = 17`, `unclear = 4`, `approved = 96`, `disputed = 0`, `rejected = 0`, `pending_review = 0`, `inter_annotator_agreement.status = "not_applicable"` (mới có 1 người chấm; trong `annotations_import.csv` có `59` mẫu còn tiền tố `[Nháp]` từ bộ gợi ý và `37` mẫu ghi lý do thủ công; `reviewed_by` đang là `"ten_nguoi_duyet"`).
- `split_report.json`: `split_version = v1.0`, `split_mode = official_approved`:
  - `prompt_dev.jsonl`: `57` mẫu (`57` nhóm, `57` ảnh duy nhất) — `correct: 45`, `false_premise: 10`, `unclear: 2`.
  - `evaluation.jsonl`: `39` mẫu (`39` nhóm, `39` ảnh duy nhất) — `correct: 30`, `false_premise: 7`, `unclear: 2`.
- `leakage_report.json`: `passed = true`, `total_leakage_findings = 0` trên toàn bộ 6 chiều kiểm tra + `near_duplicate_cross_split = []` + `unverified_image_identity_uids = []`.
- `quality_gate_report.json`: `all_passed = true` (`12/12` checks PASS).

---

## 3. Kiểm tra tương thích toàn dự án (theo `README.md`)

| Lệnh kiểm tra                                           | Kết quả thực tế                                                                                                                             | Giải thích                                                                               |
| --------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| `python -m worker contracts/examples/premise-demo.json` | **PASS** — Exit code `0`, in `{"run_id": "demo-premise-001", "source": "synthetic_demo", "samples": 3, "outputs": 3, "findings": 3}` | D02 không sửa `worker/__main__.py` hay `contracts/run-bundle.schema.json`.           |
| `npm test`                                              | **PASS** — `tests 2, pass 2, fail 0` (`apps/api/test/app.test.js`)                                                                   | API fixture và schema validation không bị ảnh hưởng.                                |
| `npm run build`                                         | **PASS** — `vite v7.3.8`, `28 modules transformed`, `built in 1.64s`                                                               | Build frontend React thành công, không xung đột.                                      |
| `python -m unittest discover -s d02/tests -v`           | **PASS** — `Ran 15 tests in 2.134s — OK`                                                                                                     | Toàn bộ unit, CLI và UI server test của `d02/` đạt yêu cầu.                     |

### Đánh giá xung đột với các đầu việc khác

- **B02, B03, B05, B06:** Không xung đột; D02 không sửa `apps/api/`, `contracts/run-bundle.schema.json`, hay `worker/__main__.py`.
- **D01, D03, D04, D05:** D02 tách riêng hoàn toàn trong `d02/` và xuất sẵn định dạng JSONL chuẩn hóa (`prompt_dev.jsonl`, `evaluation.jsonl`, `split_manifest.json`) để D03/D04/D05 đọc trực tiếp.
