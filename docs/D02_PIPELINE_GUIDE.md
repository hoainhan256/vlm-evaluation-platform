# D02 Pipeline Guide — Hướng dẫn cài đặt và vận hành trên Windows & VS Code

> Hướng dẫn chi tiết dành cho thành viên phụ trách Task D02 trên **Windows + VS Code + PowerShell**.
> Mọi lệnh dưới đây khớp trực tiếp với CLI `python -m worker.d02.cli` đã triển khai trong repo.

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
python -m worker.d02.cli list-adapters
```

---

## 3. Chuẩn bị dữ liệu ngoài Git

Repo có `.gitignore` chặn `/data/` và `/artifacts/`. **Tuyệt đối không** đưa ảnh thật, kết quả inference nội bộ hoặc báo cáo nội bộ vào `contracts/`, `apps/` hay `worker/`.

Tạo thư mục làm việc chuẩn tại `data\d02`:

```powershell
New-Item -ItemType Directory -Force -Path data\d02
```

Bạn có thể để ảnh và file kết quả gốc ở một thư mục riêng trên máy (ví dụ `D:\du-lieu-d02\...`) rồi trỏ đường dẫn vào `data\d02\manifest.json`, **không cần copy nhân bản hàng trăm MB ảnh vào repo**.

---

## 4. Quy trình chạy từng bước bằng CLI thực tế

### Bước 1: Kiểm tra các adapter hỗ trợ

```powershell
python -m worker.d02.cli list-adapters
```

Kết quả hiện có: `hallusion_bench`, `mmhal_eval`, `mmhal_inference`, `pope`, `run_bundle`, `tabular`.

### Bước 2: Đăng ký nguồn dữ liệu vào `manifest.json`

Trước tiên, khai báo thư mục chứa dữ liệu trên máy của bạn (thay đường dẫn cho đúng máy, thư mục này nằm ngoài Git):

```powershell
$SrcDir = "D:\du-lieu-d02\Qwen3"   # ví dụ, hãy đổi thành đường dẫn thật của bạn
```

Ví dụ với gói dữ liệu **Qwen3 MMHal-Bench** (`qwen3_mmhal_responses.json` + `response_template.json` + `inference_config.json` + thư mục `images`):

```powershell
python -m worker.d02.cli register-source `
  --manifest data/d02/manifest.json `
  --source-id mmhal-qwen3-run001 `
  --adapter mmhal_inference `
  --source-path "$SrcDir\Qwen3_MMHalBench_Inference\results\qwen3_mmhal_responses.json" `
  --dataset-source-path "$SrcDir\response_template.json" `
  --config-source-path "$SrcDir\Qwen3_MMHalBench_Inference\results\inference_config.json" `
  --image-root "$SrcDir\images" `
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
python -m worker.d02.cli register-source `
  --manifest data/d02/manifest.json `
  --source-id mmhal-smolvlm2-run002 `
  --adapter run_bundle `
  --source-path "C:\path\to\smolvlm2_bundle.json" `
  --image-root "$SrcDir\images"
```

### Bước 3: Nhập dữ liệu, kiểm tra ảnh, phát hiện trùng lặp & tạo Inventory

```powershell
python -m worker.d02.cli ingest --manifest data/d02/manifest.json --workspace data/d02
```

Đầu ra tự động sinh trong `data/d02/`:

- `source_registry.json`
- `sample_inventory.jsonl` (giữ đủ mọi mẫu kể cả thiếu ảnh/lỗi/queued)
- `duplicate_clusters.json`
- `reports/source_inventory_report.json`
- `reports/data_quality_report.json`
- `reports/annotation_report.json`
- `reports/quality_gate_report.json`

### Bước 4: Xuất Annotation Template (CSV mở được trực tiếp bằng Excel tiếng Việt)

```powershell
python -m worker.d02.cli export-template --workspace data/d02
```

File xuất ra:

- `data/d02/annotation_template.csv` (mã hóa `utf-8-sig`)
- `data/d02/annotation_template.jsonl`

> **Lưu ý khi gán nhãn trên Excel:** Không sửa các cột `annotation_id`, `sample_id`, `run_id`, `dataset_id`, `model_id`, `question`, `response`. Chỉ điền 4 cột: `label` (`correct` / `false_premise` / `unclear`), `reason`, `evidence`, `annotator_id`. Lưu lại dưới định dạng **CSV UTF-8 (Comma delimited)**.

### Bước 5: Nhập file Annotation đã gán nhãn

Có thể nhập 1 hoặc nhiều file của nhiều người đánh giá cùng lúc:

```powershell
python -m worker.d02.cli import-annotations --workspace data/d02 --files data/d02/ann_nguoi1.csv data/d02/ann_nguoi2.csv
```

Nếu có bất đồng nhãn giữa 2 người, hệ thống **không ghi đè**, tự giữ cả 2 bản ghi trong `annotations_history` và đánh dấu `DISPUTED`.

### Bước 6: Kiểm duyệt / Phân xử (Human-in-the-loop)

Duyệt từng ca đạt chuẩn (hoặc phân xử ca `DISPUTED`):

```powershell
python -m worker.d02.cli review `
  --workspace data/d02 `
  --record-uid "qwen3-mmhal-run-001::df62a56fdc1bb12b" `
  --decision APPROVED `
  --reviewer-id "lead_d02" `
  --notes "Da doi chieu anh goc"
```

Nếu phân xử ca bất đồng `DISPUTED`, truyền thêm `--final-label`, `--final-reason`, `--final-evidence`.

Để duyệt hàng loạt tất cả các ca `PENDING` không bị bất đồng (`DISPUTED`) sau khi kiểm tra xong:

```powershell
python -m worker.d02.cli review `
  --workspace data/d02 `
  --all-pending `
  --decision APPROVED `
  --reviewer-id "lead_d02" `
  --notes "Da doi chieu toan bo mau PENDING"
```

### Bước 7: Kiểm tra mức sẵn sàng trước khi chia tập

```powershell
python -m worker.d02.cli check-readiness --workspace data/d02
```

Xem số lượng nhóm độc lập, phân bố nhãn, cảnh báo mẫu quá ít và tỷ lệ khuyến nghị trước khi quyết định `--eval-ratio`.

### Bước 8: Chia tập `prompt_dev` / `evaluation` & kiểm tra Data Leakage

```powershell
python -m worker.d02.cli split --workspace data/d02 --eval-ratio 0.4 --seed 42 --split-version v1.0
```

Khi có thêm nguồn mới và muốn giữ nguyên phân chia `evaluation` cũ:

```powershell
python -m worker.d02.cli split --workspace data/d02 --eval-ratio 0.4 --seed 42 --split-version v1.1 --existing-manifest data/d02/splits/split_manifest.json
```

### Bước 9: Kiểm tra lại Leakage & Xuất báo cáo tổng hợp

```powershell
python -m worker.d02.cli check-leakage `
  --prompt-dev data/d02/splits/prompt_dev.jsonl `
  --evaluation data/d02/splits/evaluation.jsonl `
  --out data/d02/splits/leakage_report.json

python -m worker.d02.cli report --workspace data/d02
```

### Bước 10: Chạy bộ kiểm thử tự động của D02

```powershell
python -m unittest discover -s tests/d02 -v
```

---

## 5. Bảng xử lý 11 lỗi thường gặp

| Lỗi                                                  | Nguyên nhân phổ biến                                                                                                                      | Cách xử lý                                                                                                                                                  |
| ----------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `ModuleNotFoundError`                               | Chạy Python sai thư mục gốc repo hoặc chưa kích hoạt `.venv`.                                                                       | `cd` về `vlm-evaluation-platform-work-detect`, chạy `.\.venv\Scripts\Activate.ps1`, chạy dạng `python -m worker.d02.cli ...`.                      |
| `FileNotFoundError`                                 | Đường dẫn `--manifest`, `--source-path` hoặc `--image-root` sai hoặc gõ thiếu dấu ngoặc kép khi có dấu cách (`week 2`). | Luôn bọc đường dẫn có dấu cách trong `"..."`, kiểm tra lại file bằng `Test-Path`.                                                              |
| `JSONDecodeError`                                   | File nguồn JSON bị cắt cụt, thiếu dấu ngoặc hoặc sửa tay lỗi cú pháp.                                                             | Mở file nguồn kiểm tra bằng VS Code JSON validator; nguồn lỗi sẽ bị cô lập trong `data_quality_report.json` để sửa riêng.                      |
| `UnicodeDecodeError`                                | Lưu CSV trên Windows bằng ANSI (`CSV (MS-DOS)`) làm hỏng tiếng Việt.                                                                 | Trong Excel chọn **Save As → CSV UTF-8 (Comma delimited) (*.csv)**. Pipeline đọc bằng `utf-8-sig`.                                                |
| `Invalid schema`                                    | File `run_bundle` sai `schema_version` (khác `"1.0"`) hoặc thiếu `samples`.                                                        | Kiểm tra file bằng `python -m worker <file.json>` hoặc chọn đúng `--adapter`.                                                                        |
| `Missing image` (`missing_file` / `unverified`) | Quên truyền `--image-root` hoặc tên file trong `image_ref` không khớp file trên đĩa.                                             | Bổ sung `--image-root` chỉ tới thư mục chứa ảnh; kiểm tra `image_filename` hoặc `image_src` trong metadata.                                     |
| `Duplicate ID`                                      | Trùng `source_id` trong manifest hoặc trùng `run_id + sample_id` trong dữ liệu.                                                      | Với manifest dùng `source_id` riêng cho từng run (hoặc `--overwrite` nếu cố ý cập nhật); với sample trùng UID xem `duplicate_clusters.json`. |
| `Invalid annotation`                                | Nhãn không thuộc `{correct, false_premise, unclear}` hoặc viết hoa/dư khoảng trắng.                                                 | Chuẩn hóa chính xác chữ thường `correct`, `false_premise`, `unclear`.                                                                             |
| `Missing evidence`                                  | Để trống `reason`/`evidence` hoặc copy nguyên câu trả lời của mô hình vào ô `evidence`.                                    | Ghi rõ chi tiết quan sát được trên ảnh làm bằng chứng độc lập với `response`.                                                                 |
| `Split leakage`                                     | Hai mẫu dùng chung ảnh/nhóm bị tách sang 2 file thủ công hoặc ảnh chưa có SHA-256 hợp lệ.                                       | Không sửa tay file `prompt_dev.jsonl`/`evaluation.jsonl`; luôn chạy `cli split` và kiểm tra bằng `cli check-leakage`.                           |
| `PermissionError`                                   | Đang mở file `annotation_template.csv` trong Excel nên Windows khóa ghi file.                                                           | Đóng cửa sổ Excel đang mở file CSV rồi chạy lại lệnh xuất/nhập.                                                                                    |
