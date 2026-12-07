# D02 – Tài liệu bàn giao và tổng kết đầu ra

> **Task:** D02 – Detect  
> **Phạm vi bàn giao:** Pipeline dữ liệu, annotation, split và báo cáo chất lượng  
> **Ngày cập nhật:** 07/12/2026

---

## 1. Tổng quan đầu ra

D02 cung cấp một pipeline xử lý dữ liệu đa nguồn và ba workspace benchmark đã được đưa qua các bước ingest, chuẩn hóa, annotation/review, chia tập và kiểm tra chất lượng.

| Workspace | Benchmark | Model | Mẫu inventory | Mẫu đã duyệt | Prompt dev | Evaluation |
|---|---|---|---:|---:|---:|---:|
| `MMHalBench` | MMHal-Bench | Qwen3-VL-4B-Instruct | 96 | 96 | 48 | 48 |
| `HallusionBench` | HallusionBench | SmolVLM2-2.2B-Instruct | 34 | 26 | 12 | 14 |
| `POPE` | POPE | Phi-4-multimodal-instruct | 900 | 900 | 632 | 268 |

Mỗi workspace được lưu độc lập tại `d02/data/<workspace>/`.

## 2. Thành phần bàn giao

### 2.1. Mã nguồn pipeline

Thư mục `d02/worker/` bao gồm các module:

- `registry.py`: quản lý nguồn dữ liệu.
- `adapters/`: đọc các định dạng benchmark và inference.
- `ingest.py`: nhập dữ liệu từ registry.
- `validate.py`: kiểm tra cấu trúc và trạng thái mẫu.
- `normalize.py`: chuẩn hóa bản ghi.
- `image_identity.py`: định vị và xác minh ảnh, tạo image identity.
- `deduplicate.py`: phát hiện quan hệ duplicate.
- `inventory.py`: xây dựng và lưu inventory.
- `annotation.py`: xuất template và nhập annotation.
- `annotation_review.py`: kiểm duyệt, phát hiện bất đồng và thống kê đồng thuận.
- `split.py`: chia tập theo nhóm.
- `leakage.py`: kiểm tra data leakage.
- `report.py`: tạo báo cáo và quality gates.
- `pipeline.py`: điều phối các bước xử lý.
- `cli.py`: giao diện dòng lệnh.

### 2.2. Giao diện annotation

`d02/annotator.html` kết hợp với `d02/worker/ui_server.py` cung cấp giao diện gán nhãn trên trình duyệt.

Các chức năng chính:

- Nạp dữ liệu từ workspace.
- Hiển thị ảnh, câu hỏi, câu trả lời và thông tin tham chiếu.
- Nhập nhãn, lý do và bằng chứng.
- Hỗ trợ gợi ý nháp.
- Phóng to và xoay ảnh để kiểm tra chi tiết.
- Lưu annotation về workspace.
- Hỗ trợ chế độ local server và mở HTML offline.

### 2.3. Bộ kiểm thử

`d02/tests/` có 9 module kiểm thử với 17 test case, bao phủ các nhóm chức năng chính từ registry đến UI server và pipeline đầu-cuối.

Kết quả lần xác minh gói ngày 07/12/2026: **17/17 tests passed**.

### 2.4. Tài liệu

Thư mục `d02/docs/` gồm sáu tài liệu:

1. `D02_INITIAL_ASSESSMENT.md`
2. `D02_ANNOTATION_GUIDELINES.md`
3. `D02_DATA_DICTIONARY.md`
4. `D02_PIPELINE_GUIDE.md`
5. `D02_TEST_REPORT.md`
6. `D02_HANDOVER.md`

## 3. Quy chuẩn dữ liệu được áp dụng

### 3.1. Đơn vị annotation

Annotation đánh giá bộ ba:

```text
Image + Question + Model Response
```

Ba nhãn D02:

- `correct`
- `false_premise`
- `unclear`

Mỗi annotation được lưu cùng `reason`, `evidence` và thông tin người đánh giá.

### 3.2. Định danh và truy xuất nguồn gốc

Mỗi bản ghi được định danh bằng:

```text
record_uid = run_id + "::" + sample_id
```

Các trường `source_id`, `original_source_path`, `dataset_id`, `model_id` và `run_id` duy trì liên kết từ mẫu chuẩn hóa về nguồn dữ liệu.

### 3.3. Chia tập dữ liệu

- `prompt_dev`: dùng trong phát triển prompt và logic detector.
- `evaluation`: dùng để đánh giá detector trên tập tách biệt.

D02 chia theo nhóm ảnh và các quan hệ định danh liên quan để các mẫu dùng chung ảnh/nhóm không bị phân tán giữa hai tập.

## 4. Kết quả bàn giao theo workspace

### 4.1. MMHalBench

- Dataset: `Shengcao1006/MMHal-Bench`
- Model: `Qwen/Qwen3-VL-4B-Instruct`
- 96/96 mẫu đã được duyệt.
- Phân bố nhãn: 75 `correct`, 17 `false_premise`, 4 `unclear`.
- `prompt_dev`: 48 mẫu.
- `evaluation`: 48 mẫu.
- Leakage findings: 0.
- Quality gates: 12/12 PASS.

### 4.2. HallusionBench

- Dataset: `rayguan/HallusionBench`
- Model: `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- 34 mẫu được nhập vào inventory; 26 mẫu đã được duyệt và đưa vào split.
- Phân bố nhãn đã duyệt: 13 `correct`, 13 `false_premise`.
- `prompt_dev`: 12 mẫu.
- `evaluation`: 14 mẫu.
- Leakage findings: 0.
- Quality gates: 12/12 PASS.

### 4.3. POPE

- Dataset: `lmms-lab-encoder/POPE`
- Model: `microsoft/Phi-4-multimodal-instruct`
- 900/900 mẫu đã được duyệt.
- Phân bố nhãn: 779 `correct`, 121 `false_premise`.
- `prompt_dev`: 632 mẫu.
- `evaluation`: 268 mẫu.
- 426 image identities.
- Leakage findings: 0.
- Quality gates: 12/12 PASS.

## 5. File đầu ra dành cho các task tiếp theo

Trong mỗi workspace, hai file quan trọng nhất để sử dụng dữ liệu là:

| File | Mục đích sử dụng |
|---|---|
| `splits/prompt_dev.jsonl` | Dữ liệu phát triển prompt, heuristic và logic detector |
| `splits/evaluation.jsonl` | Dữ liệu đánh giá detector trên tập riêng biệt |

Các file hỗ trợ:

| File | Vai trò |
|---|---|
| `sample_inventory.jsonl` | Bản ghi chuẩn hóa đầy đủ |
| `source_registry.json` | Thông tin nguồn dữ liệu |
| `splits/split_manifest.json` | Cấu hình và ánh xạ chia tập |
| `splits/leakage_report.json` | Kết quả kiểm tra leakage |
| `reports/annotation_report.json` | Phân bố nhãn và trạng thái annotation |
| `reports/data_quality_report.json` | Chất lượng dữ liệu |
| `reports/quality_gate_report.json` | Kết quả 12 quality gates |

### 5.1. Các trường quan trọng trong JSONL

Mỗi dòng trong `prompt_dev.jsonl` và `evaluation.jsonl` chứa các nhóm trường:

- **Định danh:** `record_uid`, `run_id`, `sample_id`, `source_id`.
- **Nguồn:** `dataset_id`, `model_id`, `original_source_path`.
- **Đầu vào detector:** `resolved_image_path`, `question`, `response`, `metadata`.
- **Ground Truth:** `label`, `reason`, `evidence`, `review_status`.
- **Chia tập:** `split`, `split_version`, `split_group_id`, `split_reason`.

`benchmark_evaluation` (nếu có trong nguồn) là thông tin đánh giá benchmark, không phải nhãn Ground Truth D02.

## 6. Kết quả kiểm soát chất lượng

| Kiểm tra | MMHalBench | HallusionBench | POPE |
|---|---|---|---|
| Leakage audit | PASS | PASS | PASS |
| Leakage findings | 0 | 0 | 0 |
| Quality gates | 12/12 PASS | 12/12 PASS | 12/12 PASS |
| Split mode | `official_approved` | `official_approved` | `official_approved` |

Các báo cáo được lưu trong `reports/` và `splits/` của từng workspace, cho phép kiểm tra lại số liệu trực tiếp từ file JSON.

## 7. Lệnh sử dụng nhanh

Liệt kê adapter:

```powershell
python -m d02.worker.cli list-adapters
```

Khởi chạy giao diện annotation:

```powershell
python -m d02.worker.cli ui --workspace d02/data/MMHalBench
```

Tạo lại báo cáo:

```powershell
python -m d02.worker.cli report --workspace d02/data/MMHalBench
```

Chạy bộ kiểm thử:

```powershell
python -m unittest discover -s d02/tests -v
```

---

D02 bàn giao pipeline xử lý dữ liệu, công cụ annotation, quy chuẩn dữ liệu, ba workspace benchmark cùng các tập `prompt_dev` và `evaluation`. Các đầu ra đều có manifest và báo cáo để duy trì khả năng truy xuất, tái sử dụng và kiểm tra chất lượng.
