# D02 – Detect: Pipeline chuẩn hóa, gán nhãn và xây dựng tập đối chiếu ảnh

D02 là một pipeline phục vụ **thu thập, chuẩn hóa, kiểm tra, gán nhãn, kiểm duyệt và chia tập dữ liệu đa phương thức**. Pipeline được thiết kế để chuẩn bị dữ liệu Ground Truth có thể truy xuất nguồn gốc, hỗ trợ phát triển detector và đánh giá khả năng phát hiện hallucination của mô hình Vision-Language Model (VLM).

Toàn bộ thành phần của D02 được tổ chức trong thư mục `d02/`, gồm mã nguồn Python, giao diện gán nhãn, bộ kiểm thử, tài liệu và các workspace dữ liệu thực tế.

## 1. Tổng quan chức năng

- **Multi-source ingestion:** tiếp nhận dữ liệu từ nhiều benchmark và định dạng khác nhau thông qua adapter.
- **Source registry:** quản lý nguồn dữ liệu, dataset, model và inference run.
- **Validation & normalization:** kiểm tra cấu trúc, chuẩn hóa trạng thái inference và tạo bản ghi thống nhất.
- **Image identity & duplicate detection:** định vị ảnh, xác minh ảnh, tạo mã SHA-256/dHash và nhận diện quan hệ ảnh trùng hoặc gần trùng.
- **Annotation:** xuất mẫu gán nhãn, hỗ trợ gán nhãn bằng trình duyệt hoặc CSV.
- **Human-in-the-loop review:** quản lý trạng thái duyệt, bất đồng và lịch sử annotation.
- **Group-aware splitting:** chia `prompt_dev` và `evaluation` theo nhóm ảnh, không tách các mẫu có liên hệ ảnh sang hai tập.
- **Leakage audit & quality gates:** kiểm tra rò rỉ dữ liệu và sinh báo cáo chất lượng.
- **Reporting:** tạo báo cáo JSON cho nguồn dữ liệu, chất lượng, annotation, chia tập, leakage và quality gates.

## 2. Cấu trúc thư mục

```text
d02/
├── README.md
├── annotator.html
├── .gitignore
├── worker/
│   ├── adapters/
│   ├── annotation.py
│   ├── annotation_review.py
│   ├── cli.py
│   ├── config.py
│   ├── deduplicate.py
│   ├── image_identity.py
│   ├── ingest.py
│   ├── inventory.py
│   ├── leakage.py
│   ├── normalize.py
│   ├── pipeline.py
│   ├── registry.py
│   ├── report.py
│   ├── split.py
│   └── validate.py
├── tests/
│   ├── test_annotation.py
│   ├── test_cli.py
│   ├── test_duplicate.py
│   ├── test_ingest.py
│   ├── test_registry.py
│   ├── test_reports_e2e.py
│   ├── test_split_leakage.py
│   ├── test_ui_server.py
│   └── test_validate_normalize.py
├── docs/
│   ├── D02_INITIAL_ASSESSMENT.md
│   ├── D02_ANNOTATION_GUIDELINES.md
│   ├── D02_DATA_DICTIONARY.md
│   ├── D02_PIPELINE_GUIDE.md
│   ├── D02_TEST_REPORT.md
│   └── D02_HANDOVER.md
└── data/
    ├── MMHalBench/
    ├── HallusionBench/
    └── POPE/
```

`data/` là nơi lưu các workspace dữ liệu. Mỗi workspace chứa manifest, dữ liệu nguồn, ảnh (nếu có), inventory, annotation, split và các báo cáo tương ứng. Thư mục dữ liệu được loại khỏi Git theo `.gitignore` của D02.

## 3. Trạng thái dữ liệu hiện có

Số liệu dưới đây được tổng hợp từ các báo cáo JSON nằm trong từng workspace, cập nhật ngày **07/12/2026**.

| Workspace | Dataset / Model | Số mẫu đã nhập | Mẫu đã duyệt | Prompt dev | Evaluation | Leakage |
|---|---|---:|---:|---:|---:|---|
| `MMHalBench` | MMHal-Bench / Qwen3-VL-4B-Instruct | 96 | 96 | 48 | 48 | 0 |
| `HallusionBench` | HallusionBench / SmolVLM2-2.2B-Instruct | 34 | 26 | 12 | 14 | 0 |
| `POPE` | POPE / Phi-4-multimodal-instruct | 900 | 900 | 632 | 268 | 0 |
| **Tổng** | **3 benchmark workspace** | **1.030** | **1.022** | **692** | **330** | **0** |

Cả ba workspace đều có báo cáo quality gate với **12/12 kiểm tra đạt**. Các số liệu được lưu riêng trong `data/<workspace>/reports/` và `data/<workspace>/splits/`.

### Phân bố nhãn của các mẫu đã duyệt

| Workspace | `correct` | `false_premise` | `unclear` |
|---|---:|---:|---:|
| `MMHalBench` | 75 | 17 | 4 |
| `HallusionBench` | 13 | 13 | 0 |
| `POPE` | 779 | 121 | 0 |

## 4. Yêu cầu môi trường

- Python **3.11 trở lên**.
- Windows + PowerShell được dùng trong hướng dẫn vận hành; pipeline dựa chủ yếu trên thư viện chuẩn Python.
- Pillow được sử dụng cho một số thao tác xử lý ảnh khi có sẵn.
- Không yêu cầu `pandas` hoặc `jsonschema` để chạy lõi pipeline.
- Có thể dùng VS Code để mở mã nguồn, CSV, JSON/JSONL và tài liệu Markdown.

## 5. Chạy nhanh

Thực hiện các lệnh từ thư mục gốc repository, nơi có thư mục `d02/`.

### 5.1. Xem các adapter

```powershell
python -m d02.worker.cli list-adapters
```

Các adapter được đăng ký trong phiên bản hiện tại:

- `run_bundle`
- `mmhal_inference`
- `mmhal_eval`
- `pope`
- `hallusion_bench`
- `tabular`

### 5.2. Chạy giao diện gán nhãn cho một workspace

Ví dụ với MMHalBench:

```powershell
python -m d02.worker.cli ui --workspace d02/data/MMHalBench
```

Giao diện được phục vụ cục bộ trên trình duyệt. Có thể dùng chế độ Auto Server để tự nạp inventory, template và ảnh thuộc workspace.

### 5.3. Chạy bộ kiểm thử D02

```powershell
python -m unittest discover -s d02/tests -v
```

Kết quả kiểm thử của gói D02 trong lần xác minh ngày 07/12/2026: **17 tests, OK**.

## 6. Luồng xử lý tổng thể

```text
Nguồn dữ liệu + ảnh
        │
        ▼
Source Registry
        │
        ▼
Adapters & Ingestion
        │
        ▼
Validation & Normalization
        │
        ▼
Image Identity & Duplicate Detection
        │
        ▼
Sample Inventory
        │
        ▼
Annotation Template & Annotator UI
        │
        ▼
Annotation Import & Review
        │
        ▼
Group-aware Split
        │
        ▼
Leakage Audit
        │
        ▼
Quality Gates & Reports
        │
        ▼
prompt_dev.jsonl / evaluation.jsonl
```

## 7. Tài liệu chi tiết

| Tài liệu | Nội dung |
|---|---|
| [D02_INITIAL_ASSESSMENT.md](docs/D02_INITIAL_ASSESSMENT.md) | Tổng quan kiến trúc, thành phần và trạng thái triển khai |
| [D02_ANNOTATION_GUIDELINES.md](docs/D02_ANNOTATION_GUIDELINES.md) | Quy tắc gán nhãn, bằng chứng và kiểm duyệt |
| [D02_DATA_DICTIONARY.md](docs/D02_DATA_DICTIONARY.md) | Từ điển dữ liệu và schema chuẩn hóa |
| [D02_PIPELINE_GUIDE.md](docs/D02_PIPELINE_GUIDE.md) | Hướng dẫn cài đặt và vận hành pipeline |
| [D02_TEST_REPORT.md](docs/D02_TEST_REPORT.md) | Kết quả kiểm thử và thống kê workspace |
| [D02_HANDOVER.md](docs/D02_HANDOVER.md) | Tài liệu bàn giao đầu ra cho các task liên quan |

---

**D02 – Detect** cung cấp lớp dữ liệu đã được chuẩn hóa, gán nhãn và chia tập để các thành phần detector và đánh giá có thể sử dụng nhất quán, đồng thời duy trì khả năng truy xuất từ mỗi mẫu về nguồn dữ liệu ban đầu.
