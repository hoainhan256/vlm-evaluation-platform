# D02 – Hướng dẫn cài đặt và vận hành Pipeline

> **Nền tảng hướng dẫn:** Windows, VS Code và PowerShell  
> **Lệnh CLI:** `python -m d02.worker.cli`  
> **Thư mục làm việc:** thư mục gốc repository, nơi có thư mục `d02/`

---

## 1. Giới thiệu

Pipeline D02 xử lý dữ liệu theo chuỗi: đăng ký nguồn, nhập dữ liệu, xác minh ảnh, chuẩn hóa, gán nhãn, kiểm duyệt, chia tập và tạo báo cáo.

Mỗi benchmark nên được quản lý trong một workspace riêng, ví dụ:

```text
d02/data/
├── MMHalBench/
├── HallusionBench/
└── POPE/
```

Cách tổ chức này giúp dữ liệu, manifest, annotation, split và báo cáo của từng benchmark được quản lý độc lập.

## 2. Môi trường chạy

- Python 3.11 trở lên.
- VS Code hoặc trình soạn thảo tương đương.
- PowerShell trên Windows.
- Pillow hỗ trợ các thao tác xử lý ảnh; pipeline có cơ chế kiểm tra ảnh dự phòng khi Pillow không có sẵn.

Mở terminal tại thư mục gốc repository và kiểm tra Python:

```powershell
python --version
```

Kiểm tra các adapter đang có:

```powershell
python -m d02.worker.cli list-adapters
```

## 3. Các adapter dữ liệu

| Adapter | Mục đích |
|---|---|
| `run_bundle` | Đọc run bundle JSON của nền tảng |
| `mmhal_inference` | Đọc kết quả inference MMHal-Bench |
| `mmhal_eval` | Đọc file đánh giá MMHal-Bench |
| `pope` | Đọc dữ liệu POPE |
| `hallusion_bench` | Đọc dữ liệu HallusionBench |
| `tabular` | Đọc CSV, JSON, JSONL với ánh xạ trường |

Adapter chịu trách nhiệm đọc cấu trúc riêng của từng nguồn và chuyển bản ghi về cấu trúc trung gian chung.

## 4. Quy trình vận hành

### Bước 1 – Chuẩn bị workspace

Tạo thư mục riêng cho benchmark, ví dụ:

```powershell
New-Item -ItemType Directory -Force d02/data/MyBenchmark
```

Đặt file inference, file dataset/template, file cấu hình và thư mục ảnh vào workspace tương ứng.

### Bước 2 – Đăng ký nguồn dữ liệu

Ví dụ đăng ký một nguồn MMHal inference:

```powershell
python -m d02.worker.cli register-source `
  --manifest d02/data/MMHalBench/manifest.json `
  --source-id mmhal-qwen3-run001 `
  --adapter mmhal_inference `
  --source-path "d02/data/MMHalBench/qwen3_mmhal_responses.json" `
  --dataset-source-path "d02/data/MMHalBench/response_template.json" `
  --config-source-path "d02/data/MMHalBench/inference_config.json" `
  --image-root "d02/data/MMHalBench/images" `
  --dataset-id "Shengcao1006/MMHal-Bench" `
  --dataset-name "MMHal-Bench" `
  --benchmark-name "MMHal-Bench" `
  --model-id "Qwen/Qwen3-VL-4B-Instruct" `
  --model-name "Qwen3-VL-4B-Instruct" `
  --run-id "qwen3-mmhal-run-001"
```

Một nguồn mới cần có `source_id` riêng. Khi cần cập nhật một nguồn đã đăng ký, CLI hỗ trợ cờ `--overwrite`.

### Bước 3 – Ingest, chuẩn hóa và tạo inventory

```powershell
python -m d02.worker.cli ingest `
  --manifest d02/data/MMHalBench/manifest.json `
  --workspace d02/data/MMHalBench
```

Pipeline thực hiện các bước:

1. Đọc các nguồn trong manifest.
2. Chuẩn hóa bản ghi về cấu trúc D02.
3. Kiểm tra trường dữ liệu và trạng thái inference.
4. Định vị, xác minh ảnh và tạo image identity.
5. Phát hiện quan hệ duplicate.
6. Tạo inventory và các báo cáo ban đầu.

Các đầu ra chính:

- `source_registry.json`
- `sample_inventory.jsonl`
- `duplicate_clusters.json`
- `reports/source_inventory_report.json`
- `reports/data_quality_report.json`
- `reports/annotation_report.json`
- `reports/quality_gate_report.json`

### Bước 4 – Xuất template annotation

```powershell
python -m d02.worker.cli export-template `
  --workspace d02/data/MMHalBench
```

Mặc định, template được xuất thành:

- `annotation_template.csv`
- `annotation_template.jsonl`

CSV được mã hóa UTF-8-SIG để thuận tiện mở bằng Excel.

### Bước 5 – Gán nhãn bằng giao diện trình duyệt

Chạy:

```powershell
python -m d02.worker.cli ui --workspace d02/data/MMHalBench
```

UI server cục bộ tự nạp dữ liệu của workspace và mở giao diện trên trình duyệt tại địa chỉ local (mặc định cổng `8765`).

Các thao tác chính:

1. Xem ảnh cùng câu hỏi và câu trả lời mô hình.
2. Đọc thông tin tham chiếu và metadata liên quan.
3. Chọn nhãn `correct`, `false_premise` hoặc `unclear`.
4. Nhập `reason`, `evidence` và `annotator_id`.
5. Sử dụng chức năng gợi ý nháp để hỗ trợ thao tác, sau đó đối chiếu lại nội dung với ảnh.
6. Lưu annotation về workspace.

UI cũng hỗ trợ mở trực tiếp `d02/annotator.html` theo chế độ offline. Trong chế độ này, người dùng chọn thư mục dữ liệu để nạp inventory, template và ảnh.

### Bước 6 – Import annotation

Khi đã có file annotation:

```powershell
python -m d02.worker.cli import-annotations `
  --workspace d02/data/MMHalBench `
  --files d02/data/MMHalBench/annotations_import.csv
```

CLI hỗ trợ nhập một hoặc nhiều file CSV/JSONL. Các bản ghi được kiểm tra trước khi cập nhật vào inventory.

### Bước 7 – Review và phê duyệt annotation

Duyệt một mẫu cụ thể:

```powershell
python -m d02.worker.cli review `
  --workspace d02/data/MMHalBench `
  --record-uid "qwen3-mmhal-run-001::sample_id" `
  --decision APPROVED `
  --reviewer-id "reviewer_id"
```

Duyệt các mẫu đang ở trạng thái `PENDING`:

```powershell
python -m d02.worker.cli review `
  --workspace d02/data/MMHalBench `
  --all-pending `
  --decision APPROVED `
  --reviewer-id "reviewer_id"
```

Với mẫu `DISPUTED`, CLI hỗ trợ truyền thông tin phân xử bằng `--final-label`, `--final-reason` và `--final-evidence`.

### Bước 8 – Kiểm tra mức sẵn sàng và chia tập

Xem thông tin nhóm và phân bố nhãn:

```powershell
python -m d02.worker.cli check-readiness `
  --workspace d02/data/MMHalBench
```

Chia tập theo tỷ lệ evaluation 40%, seed 42:

```powershell
python -m d02.worker.cli split `
  --workspace d02/data/MMHalBench `
  --eval-ratio 0.4 `
  --seed 42 `
  --split-version v1.0
```

Kết quả gồm:

- `splits/prompt_dev.jsonl`
- `splits/evaluation.jsonl`
- `splits/split_manifest.json`
- `splits/leakage_report.json`

Khi workspace đã có split manifest trước đó, CLI hỗ trợ `--existing-manifest` để duy trì phân chia evaluation đã được khóa.

### Bước 9 – Kiểm tra leakage và cập nhật báo cáo

Có thể kiểm tra độc lập hai file split:

```powershell
python -m d02.worker.cli check-leakage `
  --prompt-dev d02/data/MMHalBench/splits/prompt_dev.jsonl `
  --evaluation d02/data/MMHalBench/splits/evaluation.jsonl `
  --out d02/data/MMHalBench/splits/leakage_report.json
```

Tạo lại các báo cáo tổng hợp:

```powershell
python -m d02.worker.cli report --workspace d02/data/MMHalBench
```

### Bước 10 – Chạy kiểm thử

```powershell
python -m unittest discover -s d02/tests -v
```

## 5. Các báo cáo được tạo

Mỗi workspace có sáu báo cáo tổng hợp:

| File | Nội dung |
|---|---|
| `source_inventory_report.json` | Số nguồn, dataset, model, run, ảnh và mẫu |
| `data_quality_report.json` | Trạng thái dữ liệu, ảnh, inference, validation và duplicate |
| `annotation_report.json` | Phân bố nhãn, trạng thái duyệt và tính nhất quán |
| `split_report.json` | Thống kê `prompt_dev` và `evaluation` |
| `leakage_report.json` | Kết quả kiểm tra giao nhau và ảnh gần trùng |
| `quality_gate_report.json` | Kết quả 12 quality gates |

## 6. Một số lệnh CLI hữu ích

| Lệnh | Chức năng |
|---|---|
| `list-adapters` | Liệt kê adapter |
| `register-source` | Đăng ký nguồn vào manifest |
| `ingest` | Nhập nguồn và tạo inventory |
| `export-template` | Xuất template annotation |
| `import-annotations` | Nhập file annotation |
| `review` | Duyệt hoặc phân xử annotation |
| `check-readiness` | Thống kê mức sẵn sàng chia tập |
| `split` | Chia `prompt_dev` và `evaluation` |
| `check-leakage` | Kiểm tra data leakage |
| `report` | Tạo lại báo cáo |
| `ui` | Khởi chạy giao diện gán nhãn |

---

Với cấu trúc workspace độc lập, cùng một quy trình CLI có thể được sử dụng cho MMHalBench, HallusionBench, POPE và các nguồn dữ liệu tương thích khác.
