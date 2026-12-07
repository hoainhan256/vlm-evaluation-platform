# D02 – Tổng quan kiến trúc và hiện trạng triển khai

> **Phạm vi:** Gói D02 – Detect  
> **Ngày cập nhật:** 07/12/2026  
> **Phiên bản schema D02:** `1.0`

---

## 1. Mục tiêu của D02

D02 xây dựng lớp dữ liệu phục vụ việc phát triển và đánh giá hệ thống phát hiện hallucination trong mô hình đa phương thức. Nhiệm vụ chính là đưa các nguồn dữ liệu khác định dạng về một cấu trúc thống nhất, xác minh ảnh, tổ chức annotation, kiểm duyệt Ground Truth và tạo các tập dữ liệu có thể sử dụng lại.

D02 tập trung vào ba yêu cầu:

1. **Tính nhất quán:** dữ liệu từ nhiều benchmark/model được chuẩn hóa về cùng cấu trúc.
2. **Tính truy xuất:** mỗi mẫu có định danh và thông tin nguồn gốc để lần ngược về file dữ liệu ban đầu.
3. **Tính tin cậy khi đánh giá:** ảnh và nhóm mẫu liên quan được giữ cùng một split; hai tập `prompt_dev` và `evaluation` được kiểm tra leakage trước khi sử dụng.

## 2. Phạm vi thành phần

Gói D02 hiện gồm bốn nhóm thành phần:

| Thành phần | Vị trí | Vai trò |
|---|---|---|
| Pipeline xử lý | `d02/worker/` | Registry, ingestion, validation, normalization, ảnh, annotation, split và báo cáo |
| Giao diện gán nhãn | `d02/annotator.html`, `d02/worker/ui_server.py` | Hiển thị ảnh, câu hỏi, câu trả lời và hỗ trợ nhập annotation |
| Kiểm thử | `d02/tests/` | Kiểm thử các module, CLI, UI server và luồng đầu-cuối |
| Tài liệu | `d02/docs/`, `d02/README.md` | Quy chuẩn, schema, hướng dẫn vận hành, kết quả kiểm thử và bàn giao |

## 3. Kiến trúc xử lý dữ liệu

```text
Dataset / Inference Results / Images
                 │
                 ▼
        Source Registry
                 │
                 ▼
       Adapter-based Ingestion
                 │
                 ▼
        Validation & Normalize
                 │
                 ▼
      Image Identity Resolution
                 │
                 ▼
       Duplicate Relationship
                 │
                 ▼
          Sample Inventory
                 │
                 ▼
       Annotation & Import
                 │
                 ▼
        Human Review Workflow
                 │
                 ▼
         Group-aware Split
                 │
                 ▼
          Leakage Audit
                 │
                 ▼
       Quality Gates & Reports
```

### 3.1. Source Registry và Adapter

`worker/registry.py` quản lý thông tin nguồn dữ liệu thông qua `manifest.json`. Mỗi nguồn có `source_id`, adapter, đường dẫn dữ liệu, dataset, model, run và các đường dẫn phụ trợ.

Các adapter hiện có:

| Adapter | Đầu vào |
|---|---|
| `run_bundle` | Run bundle theo cấu trúc dữ liệu của nền tảng |
| `mmhal_inference` | Kết quả inference MMHal-Bench |
| `mmhal_eval` | Dữ liệu đánh giá MMHal-Bench |
| `pope` | Dữ liệu benchmark POPE |
| `hallusion_bench` | Dữ liệu HallusionBench |
| `tabular` | Dữ liệu dạng CSV, JSON hoặc JSONL có ánh xạ trường |

Kiến trúc adapter cho phép mỗi định dạng nguồn có bộ đọc riêng, trong khi các bước xử lý phía sau dùng chung một cấu trúc bản ghi.

### 3.2. Validation và Normalization

Các module `validate.py` và `normalize.py` kiểm tra những trường quan trọng, chuẩn hóa trạng thái inference và tạo bản ghi thống nhất. Dữ liệu nguồn không bị thay thế bằng nội dung suy đoán; các giá trị không được nguồn cung cấp được giữ ở trạng thái `unknown` hoặc `null` phù hợp.

Định danh chuẩn của một mẫu là:

```text
record_uid = run_id + "::" + sample_id
```

Cấu trúc này giúp phân biệt các mẫu cùng `sample_id` nhưng thuộc những lượt chạy khác nhau.

### 3.3. Image Identity và Duplicate Detection

`image_identity.py` chịu trách nhiệm định vị và xác minh ảnh. Khi ảnh có thể đọc được, pipeline tạo:

- `image_sha256`: mã băm xác định nội dung file.
- `image_dhash`: mã băm cảm nhận để so sánh mức độ tương đồng hình ảnh.
- `image_identity_key`: khóa định danh ảnh phục vụ nhóm mẫu.

`deduplicate.py` ghi nhận các quan hệ như trùng bản ghi, cùng ảnh nhưng khác câu hỏi, cùng ảnh ở model/dataset khác nhau và ảnh gần trùng. Các quan hệ này được dùng trong bước chia tập, thay vì xóa hàng loạt các mẫu hợp lệ có cùng ảnh.

### 3.4. Annotation và Review

`annotation.py`, `annotation_review.py` và `annotator.html` quản lý quy trình gán nhãn. Ba nhãn chính thức của D02 là:

- `correct`
- `false_premise`
- `unclear`

Mỗi annotation có `reason` và `evidence`. Trạng thái kiểm duyệt được quản lý riêng bằng `review_status`, gồm `PENDING`, `APPROVED`, `REJECTED` và `DISPUTED`.

Giao diện hỗ trợ chế độ chạy qua local server và chế độ mở HTML offline. Dữ liệu annotation có thể xuất/nhập qua CSV UTF-8 hoặc JSONL.

### 3.5. Group-aware Split và Leakage Audit

`split.py` chia các mẫu đã được duyệt thành:

- `prompt_dev`: phục vụ phát triển prompt, heuristic và logic detector.
- `evaluation`: phục vụ đánh giá trên tập tách biệt.

Việc chia tập dựa trên các quan hệ nhóm và định danh ảnh, gồm `group_id`, `image_identity_key`, `image_sha256`, đường dẫn ảnh, `image_id` và cụm duplicate. Các mẫu có liên hệ được xếp cùng một split.

`leakage.py` kiểm tra giao nhau giữa hai tập theo sáu chiều định danh, đồng thời kiểm tra ảnh gần trùng bằng dHash.

## 4. Dữ liệu thực tế trong các workspace

Tại thời điểm cập nhật 07/12/2026, gói D02 có ba workspace dữ liệu:

| Workspace | Dataset | Model | Số mẫu trong inventory | Số mẫu được duyệt | Ảnh duy nhất theo báo cáo |
|---|---|---|---:|---:|---:|
| `MMHalBench` | `Shengcao1006/MMHal-Bench` | `Qwen/Qwen3-VL-4B-Instruct` | 96 | 96 | 96 |
| `HallusionBench` | `rayguan/HallusionBench` | `HuggingFaceTB/SmolVLM2-2.2B-Instruct` | 34 | 26 | 15 |
| `POPE` | `lmms-lab-encoder/POPE` | `microsoft/Phi-4-multimodal-instruct` | 900 | 900 | 426 |

### 4.1. MMHalBench

Workspace `d02/data/MMHalBench/` chứa kết quả inference của Qwen3-VL-4B-Instruct trên 96 mẫu MMHal-Bench, file template benchmark, cấu hình inference, ảnh, annotation, inventory, split và báo cáo.

Phân bố nhãn đã duyệt:

| Nhãn | Số mẫu |
|---|---:|
| `correct` | 75 |
| `false_premise` | 17 |
| `unclear` | 4 |
| **Tổng** | **96** |

Tập dữ liệu được chia thành 48 mẫu `prompt_dev` và 48 mẫu `evaluation`.

### 4.2. HallusionBench

Workspace `d02/data/HallusionBench/` chứa dữ liệu HallusionBench và kết quả inference của SmolVLM2-2.2B-Instruct. Dữ liệu có các nhóm câu hỏi liên quan cùng ảnh, được giữ cùng split trong quá trình chia tập.

Trong số 34 mẫu được nhập vào inventory, 26 mẫu đã được duyệt và đưa vào hai tập dữ liệu:

| Nhãn | Số mẫu đã duyệt |
|---|---:|
| `correct` | 13 |
| `false_premise` | 13 |
| **Tổng** | **26** |

Kết quả chia tập gồm 12 mẫu `prompt_dev` và 14 mẫu `evaluation`.

### 4.3. POPE

Workspace `d02/data/POPE/` chứa 900 mẫu dự đoán từ `microsoft/Phi-4-multimodal-instruct` trên dữ liệu POPE. Báo cáo inventory ghi nhận 426 định danh ảnh duy nhất. Nhiều câu hỏi có thể cùng tham chiếu một ảnh; pipeline giữ các mẫu này trong cùng nhóm khi chia tập.

| Nhãn | Số mẫu |
|---|---:|
| `correct` | 779 |
| `false_premise` | 121 |
| **Tổng** | **900** |

Kết quả chia tập gồm 632 mẫu `prompt_dev` và 268 mẫu `evaluation`.

## 5. Cơ chế báo cáo chất lượng

Mỗi workspace có thư mục `reports/` với các báo cáo:

| Báo cáo | Nội dung |
|---|---|
| `source_inventory_report.json` | Thống kê nguồn, dataset, model, run, ảnh và số mẫu |
| `data_quality_report.json` | Tình trạng mẫu, ảnh, inference, lỗi validation và quan hệ duplicate |
| `annotation_report.json` | Phân bố nhãn, trạng thái duyệt và kiểm tra tính nhất quán |
| `split_report.json` | Số mẫu, nhóm, ảnh và nhãn trong từng split |
| `leakage_report.json` | Kết quả kiểm tra rò rỉ giữa `prompt_dev` và `evaluation` |
| `quality_gate_report.json` | Kết quả 12 kiểm tra chất lượng tự động |

Cả ba workspace hiện có đều ghi nhận:

- `leakage_report.passed = true`.
- `total_leakage_findings = 0`.
- `quality_gate_report.all_passed = true`.
- 12/12 quality gates đạt.

## 6. Nguyên tắc thiết kế dữ liệu

1. **Không làm mất nguồn gốc:** mỗi mẫu giữ `source_id`, `original_source_path`, `run_id` và `sample_id`.
2. **Không trộn nhãn D02 với điểm benchmark:** `label` của D02 và `benchmark_evaluation` là hai trường thông tin khác nhau.
3. **Không coi mọi mẫu cùng ảnh là bản ghi trùng:** một ảnh có thể đi kèm nhiều câu hỏi hợp lệ.
4. **Không chia tách nhóm ảnh liên quan:** quan hệ ảnh và nhóm được dùng để đảm bảo tính độc lập giữa các split.
5. **Không sửa schema dùng chung:** D02 duy trì schema nội bộ `1.0` và adapter để tiếp nhận dữ liệu nguồn.
6. **Báo cáo dựa trên dữ liệu workspace:** số liệu trong báo cáo được sinh từ inventory, annotation và split thực tế.

## 7. Các đầu ra chính

Mỗi workspace có cấu trúc đầu ra tiêu chuẩn:

```text
<workspace>/
├── manifest.json
├── source_registry.json
├── sample_inventory.jsonl
├── duplicate_clusters.json
├── annotation_template.csv
├── annotation_template.jsonl
├── annotations_import.csv
├── reports/
│   ├── source_inventory_report.json
│   ├── data_quality_report.json
│   ├── annotation_report.json
│   ├── split_report.json
│   ├── leakage_report.json
│   └── quality_gate_report.json
└── splits/
    ├── prompt_dev.jsonl
    ├── evaluation.jsonl
    ├── split_manifest.json
    └── leakage_report.json
```

Các file nguồn riêng của từng benchmark và thư mục ảnh được lưu trong chính workspace tương ứng.

---

D02 hiện cung cấp một quy trình dữ liệu thống nhất từ ingestion đến split và báo cáo. Ba workspace MMHalBench, HallusionBench và POPE thể hiện khả năng áp dụng pipeline trên nhiều benchmark, nhiều định dạng đầu vào và nhiều mô hình VLM.
