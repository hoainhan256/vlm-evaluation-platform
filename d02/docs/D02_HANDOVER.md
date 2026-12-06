# D02 Handover — Tài liệu bàn giao & Báo cáo nghiệm thu

> **Task:** D02 – Detect – Chuẩn bị tập đối chiếu ảnh\
> **Đối tượng nhận bàn giao:** Thành viên phụ trách **D03** (Detector), **D04** (Worker integration), **D05** (Đánh giá detector), và **Nhóm trưởng**.\
> **Cập nhật hiện trạng:** `2026-12-06` — Đã chạy gán nhãn, chia tập và kiểm tra chất lượng cho đợt dữ liệu thực tế đầu tiên (`MMHalBench` – `Qwen/Qwen3-VL-4B-Instruct`, `96` mẫu) tại `d02/data/MMHalBench/`.

---

## 1. Bốn trạng thái hoàn thành hiện tại

| Mức độ | Trạng thái | Chi tiết thực tế |
|---|---|---|
| 1. Code đã được xây dựng | **ĐẠT** | Toàn bộ gói `d02/` gồm `d02/worker/` (18 module Python + `adapters/`), `d02/annotator.html` (Auto Server + offline 1-click + gợi ý nháp hàng loạt), `d02/tests/` (9 file test), `d02/docs/` (6 tài liệu), `d02/README.md` và `d02/.gitignore` đã hoàn chỉnh. |
| 2. Code đã kiểm thử bằng fixture | **ĐẠT** | `15/15` unit, CLI & UI server test trong `d02/tests/` chạy thành công (`Ran 15 tests in 2.134s — OK`), cùng `npm test` (`2/2` PASS), `npm run build` (PASS) và `python -m worker contracts/examples/premise-demo.json` (PASS). |
| 3. Code đã chạy bằng dữ liệu thực tế | **ĐẠT** | Đã chạy thực tế toàn bộ pipeline trên **96 mẫu + 96 ảnh** của `Qwen/Qwen3-VL-4B-Instruct` trên `MMHal-Bench` tại workspace `d02/data/MMHalBench/` (ngoài Git). |
| 4. Dữ liệu đã được annotation và duyệt để bàn giao | **CHỜ DUYỆT ĐỘC LẬP (đợt 1 – `MMHalBench` theo Phương án A)** | Công cụ ghi trạng thái `APPROVED` cho `96/96` mẫu (`75 correct`, `17 false_premise`, `4 unclear`), chia thành `prompt_dev.jsonl` (`57`: `45/10/2`) và `evaluation.jsonl` (`39`: `30/7/2`) với `0` rò rỉ và `12/12` quality gates PASS. *(Ghi chú minh bạch: hiện mới có 1 người chấm nên Cohen's Kappa ghi nhận `not_applicable`, `59/96` mẫu xác nhận từ gợi ý UI vẫn giữ tiền tố `[Nháp]` trong `reason`, và bước `review` chạy với `--reviewer-id ten_nguoi_duyet`.)* |

---

Bản bàn giao trên GitHub gồm công cụ, kiểm thử và tài liệu. Các số liệu trên mô tả lần chạy nội bộ ngày 06/12/2026. Trạng thái `APPROVED` là giá trị do công cụ ghi nhận. Cần người duyệt độc lập xác nhận lý do và bằng chứng trước khi D05 dùng các nhãn làm mốc đánh giá.

## 2. Quy chuẩn đã áp dụng & lưu ý khi mở rộng

1. **Đơn vị gán nhãn áp dụng (`d02/docs/D02_ANNOTATION_GUIDELINES.md`, Mục 1.2):**
   - Áp dụng **Phương án A** (đã thống nhất): Đánh giá cặp `(Ảnh + Câu hỏi + Câu trả lời mô hình)` — khớp với `contracts/examples/premise-demo.json` và đầu vào của **D03**.
2. **Tỷ lệ chia `prompt_dev` / `evaluation` đã áp dụng (`split_version: v1.0`):**
   - Với `96` ảnh/nhóm độc lập (`>= 30` nhóm), áp dụng tỷ lệ **`60% prompt_dev` (`57` mẫu) / `40% evaluation` (`39` mẫu)** phân tầng theo nhãn (`45/10/2` và `30/7/2`).
3. **Mở rộng nguồn mới về sau:**
   - Khi nhóm bổ sung các run mới (`SmolVLM2`, `POPE`, `HallusionBench`), nhập thêm vào `manifest.json` và dùng `--existing-manifest d02/data/MMHalBench/splits/split_manifest.json` để giữ nguyên `39` ảnh trong `evaluation.jsonl` hiện tại.

---

## 3. Hướng dẫn D03, D04, D05 sử dụng đầu ra của D02

Dữ liệu bàn giao của đợt 1 nằm trong `d02/data/MMHalBench/splits/` (ngoài Git theo `d02/.gitignore`, chia sẻ nội bộ cho nhóm Detect):

- `prompt_dev.jsonl` (`57` mẫu): dùng cho **D03** tinh chỉnh prompt và heuristic của detector. **Không** dùng `evaluation.jsonl` để tinh chỉnh prompt.
- `evaluation.jsonl` (`39` mẫu): sau khi duyệt độc lập, dùng cho **D05** đo các chỉ số ca bắt đúng, bỏ sót, báo nhầm và chưa rõ.
- `split_manifest.json` & `leakage_report.json`: chứng minh `0` rò rỉ theo ảnh/nhóm giữa 2 tập (`passed: true`, `total_leakage_findings: 0`).

### Cách đọc mỗi dòng JSONL cho D03 / D04 / D05

Mỗi dòng trong `prompt_dev.jsonl` / `evaluation.jsonl` chứa đầy đủ:

- Khóa liên kết hệ thống: `run_id`, `sample_id`, `record_uid` (`{run_id}::{sample_id}`), `source_id`, `dataset_id`, `model_id`.
- Đầu vào cho Detector (**D03 / D04**): `resolved_image_path` (ảnh cục bộ đã xác minh SHA-256), `question`, `response` (câu trả lời VLM cần kiểm chứng), `metadata`.
- Ground Truth đối chiếu cho Đánh giá (**D05**): `label` (`correct` / `false_premise` / `unclear`), `reason`, `evidence`, `review_status` (`APPROVED`), `reviewed_by`, `split_group_id`.
- *(Không trộn `benchmark_evaluation` của B06 vào `label` của D02).*

---

## 4. Bảng báo cáo nghiệm thu chi tiết (17 tiêu chí)

| STT | Tiêu chí | Trạng thái | File chứng minh | Kết quả thực tế |
|---|---|---|---|---|
| 1 | Source inventory | **PASS** | `d02/worker/registry.py`, `d02/data/MMHalBench/reports/source_inventory_report.json` | Quản lý nhiều nguồn độc lập; đã ghi nhận nguồn `mmhal-qwen3-run001` (`96` mẫu, `96` ảnh). |
| 2 | Data ingestion | **PASS** | `d02/worker/ingest.py`, `d02/worker/adapters/*.py`, `d02/tests/test_ingest.py` | Đọc được JSON/JSONL/CSV/`run_bundle`/MMHal/POPE/HallusionBench và dữ liệu Qwen3 MMHal thực tế; cô lập lỗi theo nguồn. |
| 3 | Normalization | **PASS** | `d02/worker/normalize.py`, `d02/docs/D02_DATA_DICTIONARY.md` | Chuẩn hóa 4 lớp thông tin, không suy đoán version/revision khi thiếu. |
| 4 | Traceability | **PASS** | `d02/worker/normalize.py`, `d02/worker/report.py` | Mọi bản ghi lưu `source_id`, `original_source_path`, `run_id`, `sample_id`; Quality gate #11 PASS. |
| 5 | Data cleaning | **PASS** | `d02/worker/validate.py`, `d02/worker/inventory.py`, `d02/data/MMHalBench/reports/data_quality_report.json` | Phát hiện thiếu trường, trạng thái inference `queued`/`failed`, thiếu ảnh mà không xóa mẫu khỏi inventory (`96/96` mẫu hợp lệ). |
| 6 | Duplicate detection | **PASS** | `d02/worker/image_identity.py`, `d02/worker/deduplicate.py`, `d02/tests/test_duplicate.py` | Phân biệt `exact_duplicate`, cùng ảnh SHA-256 khác file/model/dataset/question, `near_duplicate` (dHash) và `related_image_group`. |
| 7 | Annotation guidelines | **PASS** | `d02/docs/D02_ANNOTATION_GUIDELINES.md` | Đã áp dụng Phương án A; đủ bảng quyết định, 12 ca đặc biệt, quy tắc bằng chứng và HITL. |
| 8 | Annotation template | **PASS** | `d02/worker/annotation.py`, `d02/annotator.html`, `d02/worker/ui_server.py`, `d02/data/MMHalBench/annotation_template.csv` | Xuất `annotation_template.csv` (`utf-8-sig`, 14 cột) và `.jsonl`; hỗ trợ gán nhãn trực quan qua `cli ui` hoặc file HTML offline. |
| 9 | Annotation review | **PARTIAL** | `d02/worker/annotation_review.py`, `d02/data/MMHalBench/reports/annotation_report.json` | `96/96` mẫu đã qua `import-annotations` và duyệt `APPROVED` (`0` `disputed`, `0` `rejected`). Mới có 1 người chấm nên chưa tính Cohen's Kappa (`not_applicable`), và `reviewed_by` đang ghi `ten_nguoi_duyet`. |
| 10 | Evidence | **PASS** | `d02/data/MMHalBench/annotations_import.csv`, `d02/data/MMHalBench/reports/quality_gate_report.json` | `96/96` mẫu `APPROVED` đều có `reason` và `evidence` độc lập với `response` (Quality gates #4, #5 PASS; gồm `37` ca ghi thủ công và `59` ca xác nhận từ gợi ý UI còn tiền tố `[Nháp]`). |
| 11 | Dataset splitting | **PASS** | `d02/data/MMHalBench/splits/prompt_dev.jsonl`, `evaluation.jsonl`, `split_manifest.json` | Đã xuất `prompt_dev.jsonl` (`57`: `45/10/2`) và `evaluation.jsonl` (`39`: `30/7/2`) theo ảnh/nhóm (`split_version: v1.0`, `split_mode: official_approved`). |
| 12 | Leakage prevention | **PASS** | `d02/data/MMHalBench/splits/leakage_report.json`, `d02/worker/leakage.py` | Kiểm tra thực tế `passed: true`, `total_leakage_findings: 0` trên toàn bộ 6 chiều + `dHash` (và đã kiểm thử đa nguồn/đa model trong `d02/tests/test_split_leakage.py`). |
| 13 | Data reports | **PASS** | `d02/worker/report.py`, `d02/data/MMHalBench/reports/*.json` | Sinh đủ 6 báo cáo thực tế từ `96` mẫu, không dùng số liệu giả; `12/12` quality gates PASS. |
| 14 | Unit tests | **PASS** | `d02/tests/*.py`, `d02/docs/D02_TEST_REPORT.md` | `15/15` test pass (`python -m unittest discover -s d02/tests -v`). |
| 15 | Documentation | **PASS** | `d02/README.md`, `d02/docs/D02_*.md` | Đủ README và 6 tài liệu đồng bộ với cấu trúc `d02/` hiện tại. |
| 16 | Integration | **PASS** | `worker/__main__.py`, `d02/docs/D02_TEST_REPORT.md` | `npm test` (`2/2` PASS), `npm run build` (PASS), `python -m worker contracts/examples/premise-demo.json` (PASS). |
| 17 | Extensibility | **PASS** | `d02/worker/adapters/base.py`, `d02/worker/adapters/benchmarks.py` | Kiến trúc registry adapter + `TabularAdapter` qua `field_mapping` cho phép thêm benchmark mới không sửa lõi pipeline. |

---

## 5. Việc tùy chọn khi mở rộng dữ liệu nhóm về sau

1. **Khi có thêm nguồn dữ liệu mới (`SmolVLM2`, `POPE`, `HallusionBench`):** đăng ký thêm vào `d02/data/MMHalBench/manifest.json` (hoặc workspace mới) bằng `cli register-source` + `cli ingest`, rồi chạy `cli split --existing-manifest d02/data/MMHalBench/splits/split_manifest.json` để giữ nguyên `39` mẫu `evaluation.jsonl` cũ.
2. **Nếu nhóm muốn đo chỉ số đồng thuận (Cohen's Kappa):** nhờ thêm 1 thành viên chấm độc lập để nhập qua `cli import-annotations`; nếu có bất đồng sẽ tự chuyển `DISPUTED` để phân xử.
3. **Trước khi push Git / mở PR:** chạy lại `python -m unittest discover -s d02/tests -v`, `npm test`, `npm run build`, `python -m worker contracts/examples/premise-demo.json`; chỉ stage code/test/docs trong `d02/` (đảm bảo `d02/data/` được `d02/.gitignore` bỏ qua).
