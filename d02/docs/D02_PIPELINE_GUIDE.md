# D02 Pipeline Guide — Hướng dẫn cài đặt và vận hành trên Windows & VS Code

> Hướng dẫn chi tiết dành cho thành viên phụ trách Task D02 trên **Windows + VS Code + PowerShell**.  
> Mọi lệnh dưới đây khớp trực tiếp với CLI `python -m d02.worker.cli` và công cụ `d02/annotator.html` hiện có trong gói `d02/`.

---

## 1. Yêu cầu môi trường (theo `README.md`)

| Công cụ     | Phiên bản tối thiểu         | Phiên bản đã kiểm tra trên máy |
| ------------- | ------------------------------- | ------------------------------------- |
| Python        | `3.11+`                       | `3.14.3`                            |
| Node.js       | `22.12+` (nếu chạy API/Web) | `v24.14.0`                          |
| npm           | đi kèm Node.js                | `11.9.0`                            |
| Git & VS Code | bản hiện hành                | -                                     |

---

## 2. Chuẩn bị môi trường trong VS Code (PowerShell)

1. Mở **VS Code** → `File` → `Open Folder...` → chọn thư mục gốc dự án `vlm-evaluation-platform-work-detect`.
2. Mở Terminal trong VS Code (`Ctrl + ~`), kiểm tra góc phải terminal đang chọn **PowerShell**.
3. Kiểm tra phiên bản Python:

```powershell
python --version
```

4. Tạo và kích hoạt môi trường ảo `.venv` (khuyên dùng; `.venv/` đã có trong `.gitignore`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

*(Nếu PowerShell báo lỗi chặn script `Activate.ps1`, chạy lệnh sau một lần cho user hiện tại rồi kích hoạt lại:)*

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

5. Cài Pillow (tùy chọn nhưng **khuyên dùng** để kiểm tra toàn vẹn ảnh JPEG/PNG và tính `dHash` tìm ảnh gần giống — pipeline vẫn chạy được nếu thiếu Pillow bằng fallback kiểm tra header):

```powershell
pip install pillow
```

6. Kiểm tra CLI D02 hoạt động:

```powershell
python -m d02.worker.cli list-adapters
```

---

## 3. Chuẩn bị dữ liệu ngoài Git

Repo gốc có `.gitignore` chặn `/data/` và `/artifacts/`, đồng thời `d02/.gitignore` chặn `data/`, `artifacts/` và `__pycache__/`. **Tuyệt đối không** đưa ảnh thật, kết quả inference nội bộ hoặc báo cáo nội bộ lên Git.

Nên tạo thư mục con theo từng bộ dữ liệu trong `d02\data\` (ví dụ `d02\data\MMHalBench`):

```powershell
New-Item -ItemType Directory -Force -Path d02\data\MMHalBench
```

Đặt file dữ liệu nguồn (ví dụ `qwen3_mmhal_responses.json`, `response_template.json`, `inference_config.json`) và thư mục `images\` vào `d02\data\MMHalBench\` (hoặc trỏ tới thư mục ngoài repo qua `--source-path` và `--image-root`).

---

## 4. Quy trình chạy từng bước bằng CLI & UI thực tế

### Bước 1: Kiểm tra các adapter hỗ trợ

```powershell
python -m d02.worker.cli list-adapters
```

Kết quả hiện có: `hallusion_bench`, `mmhal_eval`, `mmhal_inference`, `pope`, `run_bundle`, `tabular`.

### Bước 2: Đăng ký nguồn dữ liệu vào `manifest.json`

Ví dụ với gói dữ liệu **Qwen3 MMHal-Bench** đã đặt trong `d02\data\MMHalBench\`:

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
  --run-id "qwen3-mmhal-run-001" `
  --overwrite
```

Khi có thêm nguồn thứ 2 (ví dụ `SmolVLM2` theo format `run_bundle`, hoặc `POPE`, `HallusionBench`), gọi lại `register-source` với `--source-id` khác (không dùng `--overwrite` cho nguồn mới):

```powershell
python -m d02.worker.cli register-source `
  --manifest d02/data/MMHalBench/manifest.json `
  --source-id mmhal-smolvlm2-run002 `
  --adapter run_bundle `
  --source-path "d02/data/SmolVLM2/smolvlm2_bundle.json" `
  --image-root "d02/data/MMHalBench/images"
```

### Bước 3: Nhập dữ liệu, kiểm tra ảnh, phát hiện trùng lặp & tạo Inventory

```powershell
python -m d02.worker.cli ingest --manifest d02/data/MMHalBench/manifest.json --workspace d02/data/MMHalBench
```

Đầu ra tự động sinh trong `d02/data/MMHalBench/`:

- `source_registry.json`
- `sample_inventory.jsonl` (giữ đủ mọi mẫu kể cả thiếu ảnh/lỗi/queued)
- `duplicate_clusters.json`
- `reports/source_inventory_report.json`
- `reports/data_quality_report.json`
- `reports/annotation_report.json`
- `reports/quality_gate_report.json`

### Bước 4: Xuất Annotation Template & Gán nhãn ảnh

```powershell
python -m d02.worker.cli export-template --workspace d02/data/MMHalBench
```

File xuất ra:
- `d02/data/MMHalBench/annotation_template.csv` (mã hóa `utf-8-sig`)
- `d02/data/MMHalBench/annotation_template.jsonl`

#### Cách A — Gán nhãn bằng Auto Server UI (Khuyên dùng)
1. Chạy lệnh:
   ```powershell
   python -m d02.worker.cli ui --workspace d02/data/MMHalBench
   ```
2. Trình duyệt tự mở tại `http://127.0.0.1:8765/`, hiển thị badge xanh **`Auto Server`** và tự nạp sẵn toàn bộ ảnh, câu hỏi, câu trả lời mô hình cùng `reference` / `question_type` / `image_content`.
3. Nhập mã người đánh giá vào ô **Người chấm** ở thanh trên cùng.
4. *(Tùy chọn hỗ trợ nhanh)* Bấm **🤖 Gợi ý nháp hàng loạt** để tạo bản nháp từ `reference` / `benchmark_evaluation` (các ca đã làm trước đó được giữ nguyên; các ca khó sẽ để trống ở mục `Chưa xong`).
5. Rà soát trực tiếp trên ảnh (có thanh **Zoom 100%–250%**, **↻ Xoay 90°**, click phóng to toàn màn hình), chỉnh sửa lý do/bằng chứng, lọc `Chưa xong (cần xem)` và `Nháp tự động (cần duyệt)` để kiểm tra lại toàn bộ mẫu.
6. Bấm **💾 Lưu workspace** để ghi thẳng về `d02/data/MMHalBench/annotations_import.csv` (và `needs_review.csv` nếu có mẫu lỗi). Sau đó bấm `Ctrl + C` tại PowerShell để dừng server.

#### Cách B — Mở file HTML offline (`file://`)
1. Mở trực tiếp `d02/annotator.html` bằng Chrome/Edge.
2. Bấm **⚡ Chọn thư mục data** và chọn `d02/data/MMHalBench` (hoặc kéo thả `sample_inventory.jsonl` / `annotation_template.csv` và chọn ảnh thủ công).
3. Gán nhãn, rồi bấm **⬇ Tải CSV** để lưu thành `annotations_import.csv`.

#### Cách C — Gán nhãn bằng Excel
Không sửa các cột `annotation_id`, `sample_id`, `run_id`, `dataset_id`, `model_id`, `question`, `response`. Chỉ điền 4 cột: `label` (`correct` / `false_premise` / `unclear`), `reason`, `evidence`, `annotator_id`. Lưu lại dưới định dạng **CSV UTF-8 (Comma delimited)**.

### Bước 5: Nhập file Annotation đã gán nhãn

Có thể nhập 1 hoặc nhiều file của nhiều người đánh giá cùng lúc:

```powershell
python -m d02.worker.cli import-annotations --workspace d02/data/MMHalBench --files d02/data/MMHalBench/annotations_import.csv
```

Nếu có 2 người chấm, truyền cả 2 file (`--files ann_1.csv ann_2.csv`). Khi có bất đồng nhãn giữa 2 người, hệ thống **không ghi đè**, tự giữ cả 2 bản ghi trong `annotations_history` và đánh dấu `DISPUTED`.

### Bước 6: Kiểm duyệt / Phân xử (Human-in-the-loop)

Duyệt từng ca đạt chuẩn (hoặc phân xử ca `DISPUTED`):

```powershell
python -m d02.worker.cli review `
  --workspace d02/data/MMHalBench `
  --record-uid "qwen3-mmhal-run-001::df62a56fdc1bb12b" `
  --decision APPROVED `
  --reviewer-id "<ma_nguoi_duyet_that>" `
  --notes "Da doi chieu anh goc"
```

Nếu phân xử ca bất đồng `DISPUTED`, truyền thêm `--final-label`, `--final-reason`, `--final-evidence`.

Để duyệt hàng loạt tất cả các ca `PENDING` không bị bất đồng (`DISPUTED`) sau khi kiểm tra xong:

```powershell
python -m d02.worker.cli review `
  --workspace d02/data/MMHalBench `
  --all-pending `
  --decision APPROVED `
  --reviewer-id "<ma_nguoi_duyet_that>" `
  --notes "Da doi chieu toan bo mau PENDING"
```

### Bước 7: Kiểm tra mức sẵn sàng trước khi chia tập

```powershell
python -m d02.worker.cli check-readiness --workspace d02/data/MMHalBench
```

Xem số lượng nhóm độc lập, phân bố nhãn, cảnh báo mẫu quá ít và tỷ lệ khuyến nghị trước khi quyết định `--eval-ratio`.

### Bước 8: Chia tập `prompt_dev` / `evaluation` & kiểm tra Data Leakage

```powershell
python -m d02.worker.cli split --workspace d02/data/MMHalBench --eval-ratio 0.4 --seed 42 --split-version v1.0
```

Khi có thêm nguồn mới và muốn giữ nguyên phân chia `evaluation` cũ:

```powershell
python -m d02.worker.cli split --workspace d02/data/MMHalBench --eval-ratio 0.4 --seed 42 --split-version v1.1 --existing-manifest d02/data/MMHalBench/splits/split_manifest.json
```

### Bước 9: Kiểm tra lại Leakage & Xuất báo cáo tổng hợp

```powershell
python -m d02.worker.cli check-leakage `
  --prompt-dev d02/data/MMHalBench/splits/prompt_dev.jsonl `
  --evaluation d02/data/MMHalBench/splits/evaluation.jsonl `
  --out d02/data/MMHalBench/splits/leakage_report.json

python -m d02.worker.cli report --workspace d02/data/MMHalBench
```

### Bước 10: Chạy bộ kiểm thử tự động của D02

```powershell
python -m unittest discover -s d02/tests -v
```

---

## 5. Bảng xử lý 11 lỗi thường gặp

| Lỗi                                             | Nguyên nhân phổ biến                                                                                                | Cách xử lý                                                                                                                                                     |
| ------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ModuleNotFoundError`                            | Chạy Python sai thư mục gốc repo hoặc chưa kích hoạt `.venv`.                                                 | `cd` về `vlm-evaluation-platform-work-detect`, chạy `.\.venv\Scripts\Activate.ps1`, chạy dạng `python -m d02.worker.cli ...`.                                |
| `FileNotFoundError`                              | Đường dẫn `--manifest`, `--source-path`, `--workspace` hoặc `--image-root` sai hoặc thiếu dấu ngoặc kép khi có dấu cách. | Luôn bọc đường dẫn có dấu cách trong `"..."`, kiểm tra lại file bằng `Test-Path`.                                                                        |
| `JSONDecodeError`                                | File nguồn JSON bị cắt cụt, thiếu dấu ngoặc hoặc sửa tay lỗi cú pháp.                                       | Mở file nguồn kiểm tra bằng VS Code JSON validator; nguồn lỗi sẽ bị cô lập trong `data_quality_report.json` để sửa riêng.                                |
| `UnicodeDecodeError`                             | Lưu CSV trên Windows bằng ANSI (`CSV (MS-DOS)`) làm hỏng tiếng Việt.                                           | Trong Excel chọn **Save As → CSV UTF-8 (Comma delimited) (*.csv)**. Pipeline đọc bằng `utf-8-sig`.                                                          |
| `Invalid schema`                                 | File `run_bundle` sai `schema_version` (khác `"1.0"`) hoặc thiếu `samples`.                                  | Kiểm tra file bằng `python -m worker <file.json>` hoặc chọn đúng `--adapter`.                                                                                  |
| `Missing image` (`missing_file` / `unverified`)  | Quên truyền `--image-root` hoặc tên file trong `image_ref` không khớp file trên đĩa.                       | Bổ sung `--image-root` chỉ tới thư mục chứa ảnh; kiểm tra `image_filename` hoặc `image_src` trong metadata.                                               |
| `Duplicate ID`                                   | Trùng `source_id` trong manifest hoặc trùng `run_id + sample_id` trong dữ liệu.                                | Với manifest dùng `source_id` riêng cho từng run (hoặc `--overwrite` nếu cố ý cập nhật); với sample trùng UID xem `duplicate_clusters.json`.           |
| `Invalid annotation`                             | Nhãn không thuộc `{correct, false_premise, unclear}` hoặc viết hoa/dư khoảng trắng.                           | Chuẩn hóa chính xác chữ thường `correct`, `false_premise`, `unclear`.                                                                                       |
| `Missing evidence` / `evidence_equals_model_response` | Để trống `reason`/`evidence` hoặc copy nguyên câu trả lời của mô hình vào ô `evidence`.              | Ghi rõ chi tiết quan sát được trên ảnh làm bằng chứng độc lập với `response`.                                                                           |
| `Split leakage`                                  | Hai mẫu dùng chung ảnh/nhóm bị tách sang 2 file thủ công hoặc ảnh chưa có SHA-256 hợp lệ.                 | Không sửa tay file `prompt_dev.jsonl`/`evaluation.jsonl`; luôn chạy `cli split` và kiểm tra bằng `cli check-leakage`.                                     |
| `PermissionError`                                | Đang mở file CSV trong Excel nên Windows khóa ghi file.                                                           | Đóng cửa sổ Excel đang mở file CSV rồi chạy lại lệnh xuất/nhập hoặc bấm **💾 Lưu workspace**.                                                           |
