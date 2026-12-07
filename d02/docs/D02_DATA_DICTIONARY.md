# D02 – Từ điển dữ liệu và Schema chuẩn hóa

> **Phiên bản schema D02:** `1.0`  
> **Định danh mẫu:** `record_uid = run_id + "::" + sample_id`  
> **Định dạng dữ liệu chính:** JSON, JSONL và CSV UTF-8-SIG

---

## 1. Tổng quan mô hình dữ liệu

D02 tiếp nhận dữ liệu từ nhiều benchmark và inference run, sau đó chuẩn hóa về một cấu trúc thống nhất. Bản ghi D02 giữ riêng các nhóm thông tin:

1. **Source:** nguồn dữ liệu, dataset, model và run.
2. **Sample:** ảnh, câu hỏi, câu trả lời, reference và metadata.
3. **Quality:** kết quả validation, xác minh ảnh và quan hệ duplicate.
4. **Annotation:** nhãn, lý do, bằng chứng và trạng thái kiểm duyệt.
5. **Split:** nhóm chia tập, tên split và phiên bản split.

Dữ liệu benchmark gốc và kết quả inference được bảo toàn về nguồn gốc; annotation và split là các lớp thông tin do D02 bổ sung.

## 2. Source Registry (`manifest.json`, `source_registry.json`)

Source Registry quản lý từng nguồn đầu vào độc lập.

| Trường | Kiểu | Mô tả |
|---|---|---|
| `source_id` | string | Định danh duy nhất của nguồn |
| `adapter` | string | Adapter đọc định dạng nguồn |
| `source_path` | string | Đường dẫn file dữ liệu chính |
| `dataset_id` | string | Mã dataset |
| `dataset_name` | string | Tên dataset |
| `dataset_version` | string | Phiên bản dataset hoặc `unknown` |
| `benchmark_name` | string | Tên benchmark |
| `model_id` | string | Mã mô hình |
| `model_name` | string | Tên hiển thị của mô hình |
| `model_revision` | string | Revision/checkpoint hoặc `unknown` |
| `run_id` | string | Định danh lượt chạy inference |
| `dataset_source_path` | string/null | File dữ liệu benchmark phụ trợ |
| `config_source_path` | string/null | File cấu hình inference |
| `image_root` | string/null | Thư mục gốc chứa ảnh |
| `field_mapping` | object | Ánh xạ tên trường cho nguồn dạng bảng |
| `import_timestamp` | string | Thời điểm đăng ký/nhập nguồn |
| `processing_status` | string | Trạng thái xử lý nguồn |
| `record_count` | integer | Số bản ghi đọc được |
| `error_count` | integer | Số lỗi nhập nguồn |
| `last_error` | string/null | Lỗi gần nhất nếu có |

Các adapter hiện có: `run_bundle`, `mmhal_inference`, `mmhal_eval`, `pope`, `hallusion_bench` và `tabular`.

## 3. Normalized Sample Record

Các file `sample_inventory.jsonl`, `prompt_dev.jsonl` và `evaluation.jsonl` lưu mỗi mẫu trên một dòng JSON.

### 3.1. Nhóm định danh và nguồn gốc

| Trường | Kiểu | Mô tả |
|---|---|---|
| `d02_schema_version` | string | Phiên bản schema D02 |
| `record_uid` | string | Khóa duy nhất `{run_id}::{sample_id}` |
| `source_id` | string | Khóa liên kết về Source Registry |
| `original_source_path` | string | Đường dẫn dữ liệu nguồn |
| `dataset_id` | string | Mã dataset |
| `dataset_name` | string | Tên dataset |
| `dataset_version` | string | Phiên bản dataset |
| `benchmark_name` | string | Tên benchmark |
| `model_id` | string | Mã mô hình |
| `model_name` | string | Tên mô hình |
| `model_revision` | string | Revision mô hình |
| `run_id` | string | Mã lượt chạy |
| `sample_id` | string | Mã mẫu trong lượt chạy |

Các thông tin version/revision không có trong nguồn được giữ ở trạng thái `unknown`, không tự suy đoán.

### 3.2. Nhóm nội dung mẫu

| Trường | Kiểu | Mô tả |
|---|---|---|
| `image_id` | string/null | Mã ảnh trong benchmark |
| `image_ref` | string/null | Tham chiếu ảnh theo nguồn |
| `resolved_image_path` | string/null | Đường dẫn ảnh cục bộ đã định vị |
| `question` | string | Câu hỏi gửi cho mô hình |
| `response` | string/null | Câu trả lời của mô hình |
| `reference` | string/null | Đáp án tham chiếu |
| `inference_status` | string | `completed`, `failed`, `queued`, `running` hoặc `unknown` |
| `inference_error` | string/null | Thông tin lỗi inference |
| `benchmark_evaluation` | object/null | Kết quả đánh giá benchmark nếu nguồn có |
| `metadata` | object | Metadata gốc và thông tin bổ sung |

`benchmark_evaluation` được giữ riêng, không thay thế `label` của D02.

### 3.3. Nhóm định danh và xác minh ảnh

| Trường | Kiểu | Mô tả |
|---|---|---|
| `image_verification_status` | string | `verified`, `unverified`, `missing_file`, `invalid_image`, `not_applicable` |
| `image_sha256` | string/null | SHA-256 của file ảnh |
| `image_dhash` | string/null | Perceptual hash của ảnh |
| `image_identity_key` | string/null | Khóa định danh ảnh để nhóm chống leakage |
| `duplicate_flags` | array | Các quan hệ duplicate được phát hiện |
| `duplicate_cluster_id` | string/null | ID cụm ảnh/bản ghi có liên hệ |

Một ảnh có thể được dùng cho nhiều câu hỏi. Quan hệ cùng ảnh không đồng nghĩa với việc các mẫu là bản ghi trùng hoàn toàn.

### 3.4. Nhóm validation và điều kiện xử lý

| Trường | Kiểu | Mô tả |
|---|---|---|
| `validation_errors` | array | Các lỗi validation |
| `validation_warnings` | array | Các cảnh báo validation |
| `eligible_for_annotation` | boolean | Mẫu đủ điều kiện annotation |
| `ineligible_reasons` | array | Lý do mẫu không đủ điều kiện |

Điều kiện đủ chuẩn cho annotation được xác định từ trạng thái inference, câu trả lời, lỗi validation và trạng thái ảnh. Với dữ liệu text-only, `not_applicable` là trạng thái ảnh được hỗ trợ.

### 3.5. Nhóm Annotation

| Trường | Kiểu | Mô tả |
|---|---|---|
| `annotation_id` | string | Mã annotation |
| `label` | string/null | `correct`, `false_premise`, `unclear` hoặc null |
| `reason` | string/null | Lý do gán nhãn |
| `evidence` | string/null | Bằng chứng đối chiếu |
| `annotator_id` | string/null | Người gán nhãn |
| `annotation_status` | string | `UNLABELED`, `ANNOTATED`, `REVIEW_PENDING` |
| `review_status` | string | `PENDING`, `APPROVED`, `REJECTED`, `DISPUTED` |
| `annotation_version` | string | Phiên bản quy chuẩn annotation |
| `reviewed_by` | string/null | Người kiểm duyệt |
| `review_timestamp` | string/null | Thời điểm kiểm duyệt |
| `review_notes` | string/null | Ghi chú kiểm duyệt |
| `annotations_history` | array | Lịch sử annotation của các annotator |

### 3.6. Nhóm Split

| Trường | Kiểu | Mô tả |
|---|---|---|
| `group_id` | string/null | Nhóm gốc của benchmark |
| `split_group_id` | string/null | Nhóm liên thông dùng để chia tập |
| `split` | string/null | `prompt_dev`, `evaluation` hoặc null |
| `split_version` | string/null | Phiên bản chia tập |
| `split_reason` | string/null | Lý do/quy tắc gán split |

`split_group_id` được hình thành từ các quan hệ nhóm và định danh ảnh như `group_id`, `image_identity_key`, `image_sha256`, `resolved_image_path`, `image_id` và `duplicate_cluster_id`.

## 4. Annotation Template và CSV Import

D02 xuất template ở hai định dạng:

- `annotation_template.csv`
- `annotation_template.jsonl`

CSV sử dụng mã hóa `utf-8-sig` để tương thích với Excel trên Windows.

Các cột chính trong template:

1. `annotation_id`
2. `sample_id`
3. `run_id`
4. `dataset_id`
5. `model_id`
6. `image_ref`
7. `question`
8. `response`
9. `label`
10. `reason`
11. `evidence`
12. `annotator_id`
13. `annotation_status`
14. `review_status`

Khi xuất template, D02 giữ lại các trường định danh và nội dung mẫu để người đánh giá tập trung nhập annotation. Giao diện có thể hiển thị thêm `reference`, `question_type`, `image_content` và các metadata liên quan.

## 5. Các file đầu ra trong một workspace

| File | Nội dung |
|---|---|
| `manifest.json` | Khai báo nguồn đầu vào |
| `source_registry.json` | Registry sau khi nạp nguồn |
| `sample_inventory.jsonl` | Toàn bộ bản ghi đã chuẩn hóa |
| `duplicate_clusters.json` | Quan hệ duplicate và cụm ảnh |
| `annotation_template.csv` | Template annotation dạng CSV |
| `annotation_template.jsonl` | Template annotation dạng JSONL |
| `annotations_import.csv` | Annotation được nhập từ UI/CSV |
| `splits/prompt_dev.jsonl` | Tập phát triển prompt/detector |
| `splits/evaluation.jsonl` | Tập đánh giá |
| `splits/split_manifest.json` | Manifest mô tả lần chia tập |
| `splits/leakage_report.json` | Báo cáo leakage |
| `reports/*.json` | Các báo cáo tổng hợp của workspace |

## 6. Cấu trúc báo cáo JSON

D02 sinh sáu báo cáo:

- `source_inventory_report.json`
- `data_quality_report.json`
- `annotation_report.json`
- `split_report.json`
- `leakage_report.json`
- `quality_gate_report.json`

Các báo cáo sử dụng `schema_version: "1.0"` và trường `generated_at` theo định dạng ISO-8601 UTC. Số liệu trong báo cáo được tổng hợp trực tiếp từ registry, inventory, annotation và các file split tương ứng.

---

Từ điển dữ liệu này mô tả cấu trúc trao đổi chung của D02, giúp các bước annotation, detector và đánh giá sử dụng cùng một cách hiểu về định danh mẫu, ảnh, nhãn và split.
