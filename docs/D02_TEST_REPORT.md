# D02 Test Report — Kết quả kiểm thử & kiểm tra tương thích

> **Ngày chạy kiểm thử gần nhất:** 2026-12-03
> **Môi trường thực tế:** Windows, Python `3.14.3` (`C:\Python314\python.exe`), Node.js `v24.14.0`, npm `11.9.0`

---

## 1. Kiểm thử Unit & Integration của Pipeline D02 (`tests/d02/`)

Lệnh thực thi:

```powershell
python -m unittest discover -s tests/d02 -v
```

**Kết quả:** `Ran 14 tests in 0.687s — OK` (14/14 passed, 0 failed, 0 skipped), bao gồm đầy đủ 13 bài test đơn vị/tích hợp và bài test CLI đầu-cuối mới bổ sung tại `tests/d02/test_cli.py` (`test_cli_end_to_end_and_all_pending_skips_disputed`).

| File kiểm thử                          | Test case đã chạy                                                                  | Phạm vi xác minh                                                                                                                                                                                       | Kết quả |
| ---------------------------------------- | ------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| `tests/d02/test_registry.py`           | `test_register_save_load_and_missing_versions_marked_unknown`                       | Đăng ký nguồn, lưu/đọc JSON, giữ `unknown` khi thiếu version/revision                                                                                                                         | PASS      |
| `tests/d02/test_registry.py`           | `test_duplicate_source_id_rejected_by_default`                                      | Chặn ghi đè `source_id` trùng trừ khi `overwrite=True`                                                                                                                                          | PASS      |
| `tests/d02/test_ingest.py`             | `test_multi_format_and_fault_isolation`                                             | Đọc đồng thời `run_bundle` JSON, `pope` JSONL, `hallusion_bench` CSV; cô lập lỗi nguồn JSON hỏng không làm mất dữ liệu 3 nguồn hợp lệ                                            | PASS      |
| `tests/d02/test_ingest.py`             | `test_mmhal_inference_joins_template_metadata_and_keeps_missing_image`              | Nối metadata từ `response_template.json` sang `qwen3_mmhal_responses`                                                                                                                              | PASS      |
| `tests/d02/test_validate_normalize.py` | `test_missing_required_fields_and_invalid_status`                                   | Phát hiện thiếu `sample_id`, thiếu `question`, `inference_status` không hợp lệ, thiếu `metadata`/`reference`                                                                           | PASS      |
| `tests/d02/test_validate_normalize.py` | `test_completed_without_response_is_error_and_queued_is_kept_ineligible`            | Bắt lỗi `completed` thiếu `response`; giữ mẫu `queued` trong inventory với cờ không đủ điều kiện                                                                                      | PASS      |
| `tests/d02/test_duplicate.py`          | `test_same_image_different_filename_model_dataset_question_and_exact_dup`           | Phát hiện `exact_duplicate`, cùng ảnh (SHA-256) khác tên file/model/dataset/question, và phân biệt ảnh thiếu file                                                                           | PASS      |
| `tests/d02/test_annotation.py`         | `test_valid_invalid_missing_fields_dispute_and_approval_protection`                 | Kiểm tra 3 nhãn hợp lệ, chặn nhãn sai/thiếu lý do/evidence trùng response, bảo vệ bản ghi `APPROVED`, phát hiện `DISPUTED`, phân xử và tính Cohen's Kappa khi đủ 2 người chấm | PASS      |
| `tests/d02/test_annotation.py`         | `test_kappa_not_applicable_when_single_annotator`                                   | Trả về `not_applicable` khi chỉ có 1 người chấm                                                                                                                                                 | PASS      |
| `tests/d02/test_split_leakage.py`      | `test_shared_image_and_group_stay_in_same_split_across_datasets_and_models`         | Gom chung split cho mẫu dùng chung ảnh khác model/dataset và mẫu chung `group_id`                                                                                                                | PASS      |
| `tests/d02/test_split_leakage.py`      | `test_freeze_existing_evaluation_and_detect_planted_leakage`                        | Bảo toàn tập `evaluation` cũ khi bổ sung nguồn mới; bắt được leakage khi cố tình cài trùng                                                                                              | PASS      |
| `tests/d02/test_split_leakage.py`      | `test_readiness_warns_when_dataset_too_small_and_unverified_rejected_from_official` | Cảnh báo khi số lượng mẫu/nhóm quá ít trước khi chia                                                                                                                                          | PASS      |
| `tests/d02/test_reports_e2e.py`        | `test_full_pipeline_exact_counts_and_quality_gates`                                 | Tích hợp đầu-cuối: ingest -> export CSV -> import CSV -> approve -> split -> leakage -> kiểm tra khớp số liệu & pass 12/12 quality gates                                                        | PASS      |

---

## 2. Kiểm thử chạy thực tế trên dữ liệu nhóm (`Qwen3-VL-4B-Instruct` trên `MMHal-Bench`)

Dữ liệu đầu vào (đọc chỉ định từ `<thư-mục-dữ-liệu>`, xuất kết quả vào `data\d02\` ngoài Git):

1. `python -m worker.d02.cli register-source ...` -> Đăng ký `mmhal-qwen3-run001` (`adapter: mmhal_inference`).
2. `python -m worker.d02.cli ingest --manifest data/d02/manifest.json --workspace data/d02`
3. `python -m worker.d02.cli export-template --workspace data/d02`
4. `python -m worker.d02.cli import-annotations --workspace data/d02 --files data/d02/annotations_qwen3_curated.csv` (Phương án A, đối chiếu `qwen3_mmhal_evaluation.json` + kiểm tra trực tiếp ảnh gốc).
5. `python -m worker.d02.cli review --workspace data/d02 --all-pending --decision APPROVED --reviewer-id d02_lead_authorized ...`
6. `python -m worker.d02.cli check-readiness --workspace data/d02`
7. `python -m worker.d02.cli split --workspace data/d02 --eval-ratio 0.4 --seed 42 --split-version v1.0`
8. `python -m worker.d02.cli check-leakage --prompt-dev data/d02/splits/prompt_dev.jsonl --evaluation data/d02/splits/evaluation.jsonl --out data/d02/splits/leakage_report.json`

**Số liệu quan sát thực tế từ các file báo cáo trong `data/d02/reports/`:**

- `source_inventory_report.json`: `sources = 1`, `datasets = 1` (`Shengcao1006/MMHal-Bench`), `models = 1` (`Qwen/Qwen3-VL-4B-Instruct`), `runs = 1` (`qwen3-mmhal-run-001`), `unique_image_identities = 96`, `samples = 96`.
- `data_quality_report.json`: `total_samples = 96`, `eligible_samples = 96`, `ineligible_samples = 0`, `missing_or_unverified_image = 0`, `missing_response = 0`, `samples_with_validation_errors = 0`, `source_ingestion_errors = 0`, `image_status_breakdown = {"verified": 96}`, `inference_status_breakdown = {"completed": 96}`.
- `annotation_report.json`: `total_eligible_samples = 96`, `unlabeled = 0`, `correct = 70`, `false_premise = 22`, `unclear = 4`, `approved = 96`, `disputed = 0`, `rejected = 0`, `inter_annotator_agreement.status = "not_applicable"` (mới có 1 luồng gán nhãn `d02_curator_assisted`; có thể bổ sung người chấm độc lập thứ 2 bất cứ lúc nào).
- `split_report.json`: `split_version = v1.0`, `split_mode = official_approved`:
  - `prompt_dev.jsonl`: `57` mẫu (`57` ảnh duy nhất) — `correct: 42`, `false_premise: 13`, `unclear: 2`.
  - `evaluation.jsonl`: `39` mẫu (`39` ảnh duy nhất) — `correct: 28`, `false_premise: 9`, `unclear: 2`.
- `leakage_report.json`: `passed = true`, `total_leakage_findings = 0` trên toàn bộ 6 chiều kiểm tra + `near_duplicate_cross_split = []`.
- `quality_gate_report.json`: `all_passed = true` (`12/12` checks PASS).

---

## 3. Kiểm tra tương thích toàn dự án (theo `README.md`)

| Lệnh kiểm tra                                           | Kết quả thực tế                                                                                                                             | Giải thích                                                                                  |
| --------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| `python -m worker contracts/examples/premise-demo.json` | **PASS** — Exit code `0`, in `{"run_id": "demo-premise-001", "source": "synthetic_demo", "samples": 3, "outputs": 3, "findings": 3}` | D02 không sửa `worker/__main__.py` hay `contracts/run-bundle.schema.json`.              |
| `npm test`                                              | **PASS** — `tests 2, pass 2, fail 0` (`apps/api/test/app.test.js`)                                                                   | Chạy thành công sau `npm ci`; API fixture và schema validation không bị ảnh hưởng. |
| `npm run build`                                         | **PASS** — `vite v7.3.8`, `28 modules transformed`, `built in 1.07s`                                                               | Build frontend React thành công, không xung đột.                                         |

### Đánh giá xung đột với các đầu việc khác

- **B02, B03, B05, B06:** Không xung đột; D02 không sửa `apps/api/`, `contracts/run-bundle.schema.json`, hay `worker/__main__.py`.
- **D01, D03, D04, D05:** D02 tách riêng hoàn toàn trong `worker/d02/` và xuất sẵn định dạng JSONL chuẩn hóa (`prompt_dev.jsonl`, `evaluation.jsonl`, `split_manifest.json`) để D03/D04/D05 đọc trực tiếp.
