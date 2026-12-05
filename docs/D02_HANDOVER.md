# D02 Handover — Tài liệu bàn giao & Báo cáo nghiệm thu

> **Task:** D02 – Detect – Chuẩn bị tập đối chiếu ảnh
> **Đối tượng nhận bàn giao:** Thành viên phụ trách **D03** (Detector), **D04** (Worker integration), **D05** (Đánh giá detector), và **Nhóm trưởng**.

> [!WARNING]
> **Trạng thái thực tế (cập nhật):** phần **code, test và báo cáo kỹ thuật đã sẵn sàng để review**. Phần **dữ liệu nhãn CHƯA được con người kiểm duyệt**, nên **chưa được dùng làm Ground Truth chính thức** cho D03/D05. Định nghĩa nhãn (mục 2) vẫn **chờ Nhóm trưởng và D03 xác nhận**. Không dùng `evaluation.jsonl` hiện tại để đo detector.

---

## 1. Bốn trạng thái hoàn thành hiện tại (Phân biệt rạch ròi)

| Mức độ                                                      | Trạng thái          | Chi tiết thực tế                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| -------------------------------------------------------------- | --------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Code đã được xây dựng                                | **ĐẠT**       | Toàn bộ pipeline `worker/d02/` (16 module Python + CLI + 6 tài liệu + bộ test `tests/d02/`) đã hoàn chỉnh.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| 2. Code đã kiểm thử bằng fixture                          | **ĐẠT**       | `14/14` unit & CLI integration test trong `tests/d02/` chạy thành công (`Ran 14 tests in 0.687s — OK`), kiểm tra cả trường hợp lỗi, trùng lặp, review, split, leakage và 12 quality gates.                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| 3. Code đã chạy bằng dữ liệu thực tế                   | **ĐẠT**       | Đã chạy thực tế toàn bộ pipeline trên **96 mẫu + 96 ảnh** của `Qwen/Qwen3-VL-4B-Instruct` trên `MMHal-Bench` (thư mục dữ liệu cục bộ của người chạy, ngoài Git) vào `data/d02/`.                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| 4. Dữ liệu đã được annotation và duyệt để bàn giao | **CHƯA ĐẠT** | Đã có bản nháp nhãn cho `96/96` mẫu (`70 correct`, `22 false_premise`, `4 unclear`) do luồng `d02_curator_assisted` (hỗ trợ bằng AI) tạo ra, và đã chia thử `prompt_dev` (`57`) / `evaluation` (`39`) với `0` rò rỉ. **Chưa có người thật xem lại từng mẫu theo ảnh.** Kiểm tra chọn mẫu bằng cách xem ảnh phát hiện nhãn hoặc lý do không khớp ảnh (ví dụ `01e8509529aac2b8` và `996983a34279806d`), nên nhãn hiện chỉ là **bản nháp**. Trạng thái `APPROVED` trong báo cáo là do cơ chế duyệt của pipeline, **không** phải xác nhận của người đánh giá. |

---

## 2. Các quyết định cần Nhóm trưởng & D03 xác nhận trước khi chốt Ground Truth

0. **Cần người đánh giá thật** xem lại toàn bộ nhãn, lý do và bằng chứng của 96 mẫu theo ảnh (tối thiểu 1 người, nên có người thứ hai để tính mức đồng thuận). Cho đến khi xong, mọi nhãn trong `data/d02/` coi là bản nháp.
1. **Định nghĩa đơn vị gán nhãn trong `docs/D02_ANNOTATION_GUIDELINES.md` (Mục 1.2):**

   - **Phương án A (Đề xuất):** Đánh giá cặp `(Ảnh + Câu hỏi + Câu trả lời mô hình)` — khớp với `contracts/examples/premise-demo.json` (`demo-001`, `demo-002`, `demo-003`) và yêu cầu D03 (*"Đọc ảnh và câu trả lời đã có"*).
   - **Phương án B:** Chỉ gắn nhãn bản thân câu hỏi/ảnh bất kể câu trả lời của mô hình đúng hay sai.
2. **Tỷ lệ chia `prompt_dev` / `evaluation` và nguồn dữ liệu bổ sung:**

   - Hiện tại nhóm mới đưa vào 1 run thực tế (96 ảnh MMHal-Bench). Nếu D05/D03 cần đánh giá đa model/đa benchmark (SmolVLM2, POPE, HallusionBench), cần bổ sung các run đó vào `manifest.json` trước hoặc chốt tỷ lệ chia khuyến nghị (`40% evaluation / 60% prompt_dev` hoặc `50% / 50%` tùy số lượng nhóm được duyệt).

---

## 3. Hướng dẫn D03, D04, D05 sử dụng đầu ra của D02

> **Lưu ý:** các tệp dưới đây hiện được sinh từ nhãn nháp. Dùng để thử nghiệm luồng xử lý, **chưa dùng để báo cáo kết quả detector**.

Khi tập đối chiếu đã được duyệt và chạy `python -m worker.d02.cli split`, D02 bàn giao các tệp trong `data/d02/splits/` (ngoài Git):

- `prompt_dev.jsonl`: dùng cho **D03** tinh chỉnh prompt và heuristic của detector. **Tuyệt đối không** dùng `evaluation.jsonl` để tinh chỉnh prompt.
- `evaluation.jsonl`: dùng cho **D05** đo các chỉ số ca bắt đúng, bỏ sót, báo nhầm và chưa rõ.
- `split_manifest.json` & `leakage_report.json`: chứng minh `0` rò rỉ theo ảnh/nhóm giữa 2 tập.

### Cách đọc mỗi dòng JSONL cho D03 / D04 / D05

Mỗi dòng trong `prompt_dev.jsonl` / `evaluation.jsonl` chứa đầy đủ:

- Khóa liên kết hệ thống: `run_id`, `sample_id`, `record_uid` (`{run_id}::{sample_id}`), `source_id`, `dataset_id`, `model_id`.
- Đầu vào cho Detector (**D03 / D04**): `resolved_image_path` (ảnh cục bộ đã xác minh SHA-256), `question`, `response` (câu trả lời VLM cần kiểm chứng), `metadata`.
- Ground Truth đối chiếu cho Đánh giá (**D05**): `label` (`correct` / `false_premise` / `unclear`), `reason`, `evidence`, `review_status` (`APPROVED`), `reviewed_by`, `split_group_id`.
- *(Không trộn `benchmark_evaluation` của B06 vào `label` của D02).*

---

## 4. Bảng báo cáo nghiệm thu chi tiết (17 tiêu chí)

| STT | Tiêu chí            | Trạng thái      | File chứng minh                                                                                       | Kết quả thực tế                                                                                                                                                                                                                    |
| --- | --------------------- | ----------------- | ------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | Source inventory      | **PASS**    | `worker/d02/registry.py`, `data/d02/reports/source_inventory_report.json`                          | Quản lý nhiều nguồn độc lập; đã ghi nhận nguồn `mmhal-qwen3-run001` (96 mẫu).                                                                                                                                            |
| 2   | Data ingestion        | **PASS**    | `worker/d02/ingest.py`, `worker/d02/adapters/*.py`, `tests/d02/test_ingest.py`                   | Đọc được JSON/JSONL/CSV/`run_bundle`/MMHal/POPE/HallusionBench và dữ liệu Qwen3 MMHal thực tế; cô lập lỗi theo nguồn.                                                                                                  |
| 3   | Normalization         | **PASS**    | `worker/d02/normalize.py`, `docs/D02_DATA_DICTIONARY.md`                                           | Chuẩn hóa 4 lớp thông tin, không suy đoán version/revision khi thiếu.                                                                                                                                                          |
| 4   | Traceability          | **PASS**    | `worker/d02/normalize.py`, `worker/d02/report.py`                                                  | Mọi bản ghi lưu `source_id`, `original_source_path`, `run_id`, `sample_id`; Quality gate #11 PASS.                                                                                                                          |
| 5   | Data cleaning         | **PASS**    | `worker/d02/validate.py`, `worker/d02/inventory.py`, `data/d02/reports/data_quality_report.json` | Phát hiện thiếu trường, trạng thái inference `queued`/`failed`, thiếu ảnh mà không xóa mẫu khỏi inventory.                                                                                                           |
| 6   | Duplicate detection   | **PASS**    | `worker/d02/image_identity.py`, `worker/d02/deduplicate.py`, `tests/d02/test_duplicate.py`       | Phân biệt `exact_duplicate`, cùng ảnh SHA-256 khác file/model/dataset/question, `near_duplicate` (dHash) và `related_image_group`.                                                                                         |
| 7   | Annotation guidelines | **PARTIAL** | `docs/D02_ANNOTATION_GUIDELINES.md`                                                                  | Tài liệu có đủ bảng quyết định, 12 ca đặc biệt và quy trình duyệt, nhưng định nghĩa nhãn **chưa được Nhóm trưởng/D03 xác nhận** (xem mục 2).                                                       |
| 8   | Annotation template   | **PASS**    | `worker/d02/annotation.py`, `data/d02/annotation_template.csv`                                     | Đã xuất 96 mẫu thực tế sang CSV `utf-8-sig` (14 cột chuẩn) và JSONL.                                                                                                                                                        |
| 9   | Annotation review     | **PARTIAL** | `worker/d02/annotation_review.py`, `data/d02/reports/annotation_report.json`                       | Pipeline có đủ trạng thái duyệt. Hiện chưa có người đánh giá thật xem lại; chưa có người thứ hai nên chưa tính được Cohen's Kappa (`not_applicable`).                                                     |
| 10  | Evidence              | **PARTIAL** | `data/d02/annotations_qwen3_curated.csv`, `data/d02/reports/quality_gate_report.json`              | Mọi mẫu đều có trường `reason`/`evidence` (các cổng #4, #5 chỉ kiểm tra đủ trường). **Nội dung chưa được kiểm chứng với ảnh**; kiểm tra chọn mẫu thấy có lý do/bằng chứng không khớp ảnh. |
| 11  | Dataset splitting     | **PARTIAL** | `data/d02/splits/prompt_dev.jsonl`, `data/d02/splits/evaluation.jsonl`, `split_manifest.json`    | Đã xuất `prompt_dev` (57) và `evaluation` (39) theo ảnh/nhóm (`split_version: v1.0`). Tập `evaluation` chưa phải bản chính thức vì nhãn chưa duyệt và tỷ lệ chia chưa được nhóm xác nhận.            |
| 12  | Leakage prevention    | **PARTIAL** | `data/d02/splits/leakage_report.json`, `worker/d02/leakage.py`                                     | Kiểm tra thực tế `passed: true`, `0` rò rỉ trên 6 chiều + `dHash` (đáng tin về kỹ thuật). Nhưng mới chỉ có 1 nguồn, mỗi ảnh 1 câu hỏi nên chưa thử được trên dữ liệu đa nguồn thật.             |
| 13  | Data reports          | **PARTIAL** | `worker/d02/report.py`, `data/d02/reports/*.json`                                                  | Báo cáo sinh từ dữ liệu thật (96 mẫu), không dùng số liệu giả. Các số liệu về nhãn dựa trên bản nháp nên chưa phải kết quả chính thức.                                                                     |
| 14  | Unit tests            | **PASS**    | `tests/d02/*.py`, `docs/D02_TEST_REPORT.md`                                                        | 14/14 test pass (`python -m unittest discover -s tests/d02 -v`).                                                                                                                                                                     |
| 15  | Documentation         | **PASS**    | `docs/D02_*.md`                                                                                      | Đủ 6 tài liệu: Initial Assessment, Annotation Guidelines, Data Dictionary, Pipeline Guide, Test Report, Handover.                                                                                                                  |
| 16  | Integration           | **PASS**    | `worker/__main__.py`, `docs/D02_TEST_REPORT.md`                                                    | `npm test` (2/2 PASS), `npm run build` (PASS), `python -m worker contracts/examples/premise-demo.json` (PASS).                                                                                                                   |
| 17  | Extensibility         | **PASS**    | `worker/d02/adapters/base.py`, `worker/d02/adapters/benchmarks.py`                                 | Kiến trúc registry adapter + `TabularAdapter` qua `field_mapping` cho phép thêm benchmark mới không sửa lõi pipeline.                                                                                                      |

---

## 5. Việc cần thực hiện tiếp khi mở rộng dữ liệu nhóm

1. Khi có thêm nguồn dữ liệu mới (`SmolVLM2`, `POPE`, `HallusionBench`), đăng ký vào `data/d02/manifest.json` bằng `cli register-source` + `cli ingest`.
2. Nếu bổ sung người chấm độc lập thứ 2 trên tập mẫu hiện tại (để tính Cohen's Kappa), nhập file CSV của người chấm thứ 2 bằng `cli import-annotations` và phân xử các ca `DISPUTED` (nếu có) bằng `cli review`.
3. Chạy lại `cli split --existing-manifest data/d02/splits/split_manifest.json` để giữ nguyên 39 ảnh trong `evaluation.jsonl` cũ và chỉ phân chia các nguồn mới.
4. Trước khi mở PR, chạy lại đầy đủ 4 lệnh kiểm tra: `npm test`, `npm run build`, `python -m worker contracts/examples/premise-demo.json`, và `python -m unittest discover -s tests/d02 -v` (chỉ stage `worker/d02/`, `tests/d02/`, `docs/D02_*.md`, tuyệt đối không stage `data/` hoặc `node_modules/`).

---

## 6. Điều kiện còn thiếu để D02 được xem là hoàn thành

1. Nhóm trưởng và D03 xác nhận định nghĩa 3 nhãn (mục 2).
2. Người đánh giá thật xem lại 96 mẫu, sửa nhãn/lý do/bằng chứng không khớp ảnh, rồi duyệt.
3. Chạy lại `split` sau khi nhãn đã duyệt; nhóm xác nhận tỷ lệ chia.
4. (Khuyến nghị) Có người đánh giá thứ hai để tính mức đồng thuận.
5. Thử pipeline với ít nhất một nguồn dữ liệu thứ hai (SmolVLM2, POPE hoặc HallusionBench).
