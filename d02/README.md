# D02 – Detect – Tập đối chiếu ảnh & Pipeline Curation

Thư mục `d02/` đóng gói gọn toàn bộ mã nguồn, công cụ gán nhãn, kiểm thử và tài liệu cho đầu việc **D02** trong một thư mục độc lập:

- `worker/`: Mã nguồn Python của pipeline D02 (18 module + gói `adapters/`, chạy qua `python -m d02.worker.cli ...` hoặc `python -m d02.worker ...`).
- `annotator.html`: Công cụ gán nhãn ảnh trên trình duyệt, hỗ trợ **Auto Server** (`python -m d02.worker.cli ui`), nạp 1 lần cả thư mục offline (`⚡ Chọn thư mục data`), **🤖 Gợi ý nháp hàng loạt** từ `reference` / `benchmark_evaluation`, zoom/xoay ảnh và kiểm tra trực tiếp quy tắc bằng chứng.
- `tests/`: Bộ kiểm thử unit, CLI và UI server, chạy với dữ liệu giả lập trong GitHub Actions.
- `docs/`: 6 tài liệu chuẩn hóa, hướng dẫn vận hành, báo cáo kiểm thử và bàn giao (`D02_INITIAL_ASSESSMENT.md`, `D02_ANNOTATION_GUIDELINES.md`, `D02_DATA_DICTIONARY.md`, `D02_PIPELINE_GUIDE.md`, `D02_TEST_REPORT.md`, `D02_HANDOVER.md`).
- `data/`: Nơi lưu dữ liệu thực tế theo từng workspace/bộ dữ liệu (ví dụ `d02/data/MMHalBench/`). Thư mục này được [`.gitignore`](.gitignore) loại trừ hoàn toàn khỏi Git.

---

## Quy trình chạy nhanh trên Windows (PowerShell)

Trong môi trường Python 3.11 trở lên, cài phụ thuộc bằng `python -m pip install -r d02/requirements.txt`.

Chạy từ thư mục gốc repository (thay `--workspace d02/data/MMHalBench` nếu muốn tách riêng theo bộ dữ liệu; mặc định CLI dùng `d02/data`):

1. **Đăng ký nguồn dữ liệu** (ví dụ `Qwen/Qwen3-VL-4B-Instruct` trên `MMHal-Bench`):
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

2. **Nhập dữ liệu, kiểm tra ảnh & xuất template gán nhãn:**
   ```powershell
   python -m d02.worker.cli ingest --manifest d02/data/MMHalBench/manifest.json --workspace d02/data/MMHalBench
   python -m d02.worker.cli export-template --workspace d02/data/MMHalBench
   ```

3. **Gán nhãn ảnh bằng `d02/annotator.html`:**
   - **Cách nhanh nhất (Auto Server):** trình duyệt tự mở, tự nạp sẵn `annotation_template.csv` + `sample_inventory.jsonl` (`reference`, `metadata`) + ảnh thật từ thư mục đã đăng ký, có nút **🤖 Gợi ý nháp hàng loạt** và **💾 Lưu workspace** ghi thẳng về `annotations_import.csv`:
     ```powershell
     python -m d02.worker.cli ui --workspace d02/data/MMHalBench
     ```
   - **Hoặc mở offline (`file://`):** nhấp đúp `d02/annotator.html` → bấm **⚡ Chọn thư mục data** (chọn `d02/data/MMHalBench`) → bấm **⬇ Tải CSV** để xuất `annotations_import.csv`.

4. **Nhập nhãn, kiểm duyệt, chia tập chống rò rỉ & xuất báo cáo:**
   ```powershell
   python -m d02.worker.cli import-annotations --workspace d02/data/MMHalBench --files d02/data/MMHalBench/annotations_import.csv
   python -m d02.worker.cli review --workspace d02/data/MMHalBench --all-pending --decision APPROVED --reviewer-id "<ma_nguoi_duyet>"
   python -m d02.worker.cli check-readiness --workspace d02/data/MMHalBench
   python -m d02.worker.cli split --workspace d02/data/MMHalBench --eval-ratio 0.4 --seed 42 --split-version v1.0
   python -m d02.worker.cli check-leakage --prompt-dev d02/data/MMHalBench/splits/prompt_dev.jsonl --evaluation d02/data/MMHalBench/splits/evaluation.jsonl --out d02/data/MMHalBench/splits/leakage_report.json
   python -m d02.worker.cli report --workspace d02/data/MMHalBench
   ```

5. **Chạy kiểm thử tự động:**
   ```powershell
   python -m unittest discover -s d02/tests -v
   ```

Xem hướng dẫn chi tiết tại [`docs/D02_PIPELINE_GUIDE.md`](docs/D02_PIPELINE_GUIDE.md), quy chuẩn gán nhãn tại [`docs/D02_ANNOTATION_GUIDELINES.md`](docs/D02_ANNOTATION_GUIDELINES.md), từ điển dữ liệu tại [`docs/D02_DATA_DICTIONARY.md`](docs/D02_DATA_DICTIONARY.md), báo cáo kiểm thử tại [`docs/D02_TEST_REPORT.md`](docs/D02_TEST_REPORT.md) và hiện trạng bàn giao tại [`docs/D02_HANDOVER.md`](docs/D02_HANDOVER.md).
