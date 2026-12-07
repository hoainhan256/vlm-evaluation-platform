# D02 Data Dictionary — Từ điển dữ liệu & Schema chuẩn hóa

> **Phiên bản schema D02:** `1.0`  
> **Quan hệ với schema dùng chung:** Độc lập với `contracts/run-bundle.schema.json` (`schema_version: "1.0"`). D02 không sửa đổi cấu trúc `run-bundle.schema.json`; mọi bản ghi D02 giữ nguyên khóa liên kết `run_id + sample_id` và tách bạch 3 lớp thông tin: **Original Dataset / Source**, **Inference Result**, và **D02 Annotation & Split**.

---

## 1. Source Registry Record (`source_registry.json`)

Quản lý từng nguồn dữ liệu đầu vào độc lập (dataset gốc, file inference, run_bundle, evaluation file, thư mục ảnh).

| Trường | Kiểu | Bắt buộc | Nguồn gốc | Mô tả |
|---|---|---|---|---|
| `source_id` | `string` | Có | Khai báo | Định danh duy nhất của nguồn (ví dụ `mmhal-qwen3-run001`). |
| `adapter` | `string` | Có | Khai báo | Bộ adapter xử lý (`run_bundle`, `mmhal_inference`, `mmhal_eval`, `pope`, `hallusion_bench`, `tabular`). |
| `dataset_id` | `string` | Có | Kế thừa / khai báo | Mã định danh dataset (nếu thiếu ghi `"unknown"`). |
| `dataset_name` | `string` | Có | Kế thừa / khai báo | Tên hiển thị của dataset (ví dụ `MMHal-Bench`). |
| `dataset_version` | `string` | Có | Kế thừa / `"unknown"` | Phiên bản dataset. **Không tự suy đoán** nếu nguồn không cung cấp. |
| `benchmark_name` | `string` | Có | Kế thừa / khai báo | Tên benchmark (`MMHal-Bench`, `POPE`, `HallusionBench`, `unknown`, ...). |
| `model_id` | `string` | Có | Kế thừa / `"unknown"` | Mã mô hình VLM (ví dụ `Qwen/Qwen3-VL-4B-Instruct`). |
| `model_name` | `string` | Có | Kế thừa / `"unknown"` | Tên ngắn của mô hình. |
| `model_revision` | `string` | Có | Kế thừa / `"unknown"` | Commit/tag/checkpoint revision của model. **Không tự suy đoán**. |
| `run_id` | `string` | Có | Kế thừa / khai báo | Mã lượt chạy inference (ví dụ `qwen3-mmhal-run-001`). |
| `source_path` | `string` | Có | Đầu vào | Đường dẫn file dữ liệu chính (ví dụ `d02\data\MMHalBench\qwen3_mmhal_responses.json`). |
| `file_type` | `string` | Có | Tự động nhận diện | `json`, `jsonl`, `csv`, `directory`. |
| `dataset_source_path` | `string \| null` | Không | Đầu vào | File dataset gốc bổ sung để nối `image_id` / `image_src` / `group_id` (ví dụ `response_template.json`). |
| `config_source_path` | `string \| null` | Không | Đầu vào | File cấu hình inference đi kèm (ví dụ `inference_config.json`). |
| `image_root` | `string \| null` | Không | Đầu vào | Thư mục gốc chứa ảnh cục bộ cho nguồn này (cũng được `ui_server.py` dùng để hiển thị ảnh an toàn). |
| `field_mapping` | `object` | Không | Khai báo | Ánh xạ tên cột tùy biến cho adapter `tabular`. |
| `notes` | `string \| null` | Không | Khai báo | Ghi chú bổ sung cho nguồn. |
| `import_timestamp` | `string` | Có | D02 tạo (ISO-8601 UTC) | Thời điểm nhập nguồn vào registry. |
| `processing_status` | `string` | Có | D02 cập nhật | `registered`, `ingested`, `failed`. |
| `record_count` | `integer` | Có | D02 thống kê | Số bản ghi đọc được từ nguồn. |
| `error_count` | `integer` | Có | D02 thống kê | Số lỗi phát hiện ở nguồn này. |
| `last_error` | `string \| null` | Không | D02 cập nhật | Thông báo lỗi gần nhất nếu nguồn thất bại. |

---

## 2. Normalized Sample Record (`sample_inventory.jsonl` / `prompt_dev.jsonl` / `evaluation.jsonl`)

Mỗi dòng là một bản ghi chuẩn hóa cho 1 mẫu trong 1 lượt chạy (`run_id + sample_id`), giữ truy xuất đầy đủ về nguồn gốc.

### 2.1. Nhóm thông tin Nguồn (Source Information — Kế thừa & D02 gắn mã)

| Trường | Bắt buộc | Nguồn gốc | Mô tả |
|---|---|---|---|
| `d02_schema_version` | Có | D02 tạo | Phiên bản schema D02 (`"1.0"`). |
| `record_uid` | Có | D02 tạo | Khóa chuẩn hóa `{run_id}::{sample_id}`. |
| `source_id` | Có | Kế thừa từ Registry | Tham chiếu ngược về `source_registry.json`. |
| `dataset_id` | Có | Kế thừa | Mã dataset (`"unknown"` nếu thiếu). |
| `dataset_name` | Có | Kế thừa | Tên dataset. |
| `dataset_version` | Có | Kế thừa | Phiên bản dataset (`"unknown"` nếu không có). |
| `benchmark_name` | Có | Kế thừa | Tên benchmark (`"unknown"` nếu không có). |
| `model_id` | Có | Kế thừa | Mã mô hình (`"unknown"` nếu không có). |
| `model_name` | Có | Kế thừa | Tên mô hình. |
| `model_revision` | Có | Kế thừa | Revision mô hình (`"unknown"` nếu không có). |
| `run_id` | Có | Kế thừa / kiểm tra | Mã inference run. |
| `original_source_path` | Có | D02 tạo | Đường dẫn file gốc nơi trích xuất bản ghi. |

### 2.2. Nhóm thông tin Mẫu (Sample Information — Kế thừa & Chuẩn hóa)

| Trường | Bắt buộc | Nguồn gốc | Mô tả |
|---|---|---|---|
| `sample_id` | Có | Kế thừa | Mã mẫu trong run. |
| `image_id` | Tùy chọn (`null` nếu thiếu) | Kế thừa | Mã ảnh từ benchmark/nguồn (ví dụ `df62a56fdc1bb12b`). |
| `image_ref` | Tùy chọn (`null` nếu thiếu) | Kế thừa | Tham chiếu ảnh gốc trong dữ liệu nguồn (ví dụ `/demo/jar.png`, `https://.../7206072054_c53d53b97d_o.jpg`). |
| `resolved_image_path` | Tùy chọn (`null` nếu chưa tìm thấy) | D02 tạo | Đường dẫn tuyệt đối tới file ảnh thực tế đã định vị trên đĩa. |
| `image_verification_status` | Có | D02 tạo | `verified`, `unverified`, `missing_file`, `invalid_image`, `not_applicable` (text-only). |
| `image_sha256` | Tùy chọn (`null`) | D02 tạo | SHA-256 checksum của nội dung file ảnh (nếu đọc được file). |
| `image_dhash` | Tùy chọn (`null`) | D02 tạo | Perceptual difference hash 64-bit hex (nếu có Pillow để tính và ảnh không đơn sắc phẳng). |
| `image_identity_key` | Tùy chọn (`null`) | D02 tạo | Khóa định danh ảnh đáng tin cậy để nhóm chống leakage (`sha256::<h>`, `image_id::<ds>::<id>`, hoặc `null` nếu chưa xác minh). |
| `question` | Có (có thể rỗng khi kiểm tra lỗi) | Kế thừa | Câu hỏi đầu vào cho VLM. |
| `response` | Tùy chọn (`null`) | Kế thừa | Câu trả lời của VLM. **Không tự sinh nếu thiếu**. |
| `reference` | Tùy chọn (`null`) | Kế thừa | Đáp án tham chiếu của benchmark. **Không tự sinh nếu thiếu**. |
| `inference_status` | Có | Chuẩn hóa | Chuẩn hóa về `completed`, `failed`, `queued`, `running`, `unknown`. |
| `inference_error` | Tùy chọn (`null`) | Kế thừa | Thông báo lỗi suy luận nếu có. |
| `benchmark_evaluation` | Tùy chọn (`null`) | Kế thừa | Giữ nguyên điểm benchmark nếu nguồn có (tách biệt với nhãn D02). |
| `metadata` | Có (`{}`) | Kế thừa | Bảo toàn metadata gốc (`question_type`, `question_topic`, `image_content`, `image_src`, `inference_config`, `category`, ...). |

### 2.3. Nhóm kiểm tra chất lượng & trùng lặp (D02 tạo)

| Trường | Bắt buộc | Mô tả |
|---|---|---|
| `validation_errors` | Có | Danh sách mã lỗi nghiêm trọng (thiếu `sample_id`, thiếu `question`, sai trạng thái inference...). |
| `validation_warnings` | Có | Cảnh báo (thiếu `metadata`, thiếu `reference`, thiếu `image_ref`...). |
| `eligible_for_annotation` | Có (`bool`) | `true` khi không có `validation_errors`, `inference_status == "completed"`, có `response` và ảnh ở trạng thái `verified` hoặc `not_applicable`. |
| `ineligible_reasons` | Có | Lý do mẫu chưa đủ điều kiện đưa vào gán nhãn. |
| `duplicate_flags` | Có | Danh sách quan hệ trùng lặp (`exact_duplicate`, `same_image_different_sample`, `same_image_different_model`, `same_image_different_dataset`, `same_image_different_question`, `near_duplicate`, `related_image_group`). |
| `duplicate_cluster_id` | Tùy chọn | Mã cụm liên kết mẫu/ảnh trùng. |

### 2.4. Nhóm Annotation (D02 tạo — Gán nhãn & Kiểm duyệt)

| Trường | Bắt buộc | Mô tả |
|---|---|---|
| `annotation_id` | Có | Mã định danh bản ghi annotation (`ann::{run_id}::{sample_id}`). |
| `label` | Tùy chọn (`null` khi chưa gán) | Nhãn hiện hành: `correct`, `false_premise`, `unclear` (hoặc `null`). |
| `reason` | Tùy chọn (`null`) | Lý do gán nhãn. |
| `evidence` | Tùy chọn (`null`) | Bằng chứng quan sát được từ ảnh/nguồn. |
| `annotator_id` | Tùy chọn (`null`) | Người gán nhãn chính / gần nhất. |
| `annotation_status` | Có | `UNLABELED`, `ANNOTATED`, `REVIEW_PENDING`. |
| `review_status` | Có | `PENDING`, `APPROVED`, `REJECTED`, `DISPUTED`. |
| `annotation_version` | Có | Phiên bản guideline áp dụng (`"1.0-draft"`). |
| `reviewed_by` | Tùy chọn (`null`) | Người kiểm duyệt / phân xử. |
| `review_timestamp` | Tùy chọn (`null`) | Thời điểm duyệt (ISO-8601 UTC). |
| `review_notes` | Tùy chọn (`null`) | Ghi chú của reviewer khi duyệt/từ chối/phân xử. |
| `annotations_history` | Có (`list`) | Lưu riêng từng bản ghi chấm theo `annotator_id` để không ghi đè người chấm trước và phát hiện bất đồng. |

### 2.5. Nhóm Split (D02 tạo)

| Trường | Bắt buộc | Mô tả |
|---|---|---|
| `group_id` | Tùy chọn (`null`) | Group ID gốc (ví dụ HallusionBench `set_id` được scope theo `category/subcategory`). |
| `split_group_id` | Tùy chọn (`null`) | ID thành phần liên thông theo `group_id + image_identity_key + image_sha256 + resolved_image_path + image_id + duplicate_cluster_id` dùng để chia tập chống rò rỉ. |
| `split` | Tùy chọn (`null`) | `prompt_dev`, `evaluation`, hoặc `null` (chưa chia / bị loại khỏi tập chia). |
| `split_version` | Tùy chọn (`null`) | Phiên bản lần chia tập (ví dụ `v1.0`). |
| `split_reason` | Tùy chọn (`null`) | Quy tắc/lý do gán vào split đó. |

---

## 3. Annotation Template & Tệp xuất từ UI (`annotation_template.csv` / `annotations_import.csv`)

Các file CSV được xuất bằng mã hóa **`utf-8-sig`** (UTF-8 có BOM) để Excel trên Windows và trình duyệt hiển thị đúng tiếng Việt và không hỏng dấu khi lưu lại.

14 cột chuẩn trong `annotation_template.csv`:
1. `annotation_id`
2. `sample_id`
3. `run_id`
4. `dataset_id`
5. `model_id`
6. `image_ref` (tự ưu tiên ghi `resolved_image_path` nếu đã xác minh để khớp ảnh cục bộ nhanh)
7. `question`
8. `response`
9. `label`
10. `reason`
11. `evidence`
12. `annotator_id`
13. `annotation_status`
14. `review_status`

Khi mở qua `d02/worker/ui_server.py` (`python -m d02.worker.cli ui`) hoặc nạp `sample_inventory.jsonl` vào `d02/annotator.html`, giao diện hiển thị thêm các trường tra cứu (`reference`, `question_type`, `image_content`) và xuất về `annotations_import.csv` (cùng `needs_review.csv` nếu có mẫu lỗi dữ liệu) để nhập thẳng vào `cli import-annotations`.
