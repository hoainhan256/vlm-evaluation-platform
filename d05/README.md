# D05 – Detect: Đánh giá detector và thí nghiệm

Thư mục `d05/` triển khai pipeline đánh giá hiệu năng detector tiền đề sai trên tập Ground Truth đã được kiểm duyệt từ **D02**, xuất bảng kết quả chi tiết theo mã mẫu, dựng bộ ví dụ minh họa cho cả nhóm đối chiếu và so sánh nhiều phiên bản thí nghiệm detector.

Phần ghép nhãn, tính chỉ số và xuất báo cáo dùng thư viện chuẩn Python 3.11 trở lên. Chạy detector thật cần môi trường GPU của B03.

## Đánh giá MMHal và xem trên web

Lệnh dưới đây chạy detector thị giác D03 trên các câu trả lời đã lưu trong tập `evaluation.jsonl` có trạng thái `APPROVED`. Nó xác minh ảnh bằng câu hỏi và SHA-256 từ nhãn D02, đối chiếu tham chiếu với snapshot MMHal, rồi ghép kết quả detector bằng `record_uid`. Mọi lỗi kỹ thuật và mẫu thiếu dự đoán được đếm riêng.

Sử dụng cấu hình MMHal và môi trường GPU theo [hướng dẫn B03](../docs/B03_RUNNER.md#chạy-smolvlm2--mmhal-từ-web):

```powershell
$env:VLM_WORKER_CONFIG = ".cache/web-mmhal-worker.json"
python -m d05.worker.mmhal_review `
  --ground-truth .cache/d05-review-input/evaluation.jsonl `
  --output-dir artifacts/d05-mmhal `
  --experiment-id mmhal-d03-v1 `
  --detector-version v1 `
  --review-visibility previously-public
```

Chọn `--review-visibility internal` nếu tập chỉ lưu hành nội bộ. Tệp nhãn, ảnh và hiện vật thực tế được giữ cục bộ.

Mở tab [Đánh giá detector](http://127.0.0.1:5173/#/detector-evaluation). API đọc `artifacts/d05-mmhal/web-result.json`, còn `per_sample_results.csv` là bảng theo mã mẫu. Trang web có số ca bắt đúng, bỏ sót, báo nhầm, chưa kết luận, ma trận đối chiếu và bằng chứng theo từng dòng.

Ô **Bỏ sót lỗi** đếm các ca có lỗi theo nhãn D02 nhưng bị detector gắn nhãn Đúng. Ca có lỗi mà detector để chưa kết luận nằm ở nhóm riêng. Recall trên tất cả ca lỗi tính cả các ca thiếu kết luận hoặc lỗi kỹ thuật trong mẫu số. Với tập đã công bố, diễn giải kết quả như một đánh giá hồi cứu.

## So sánh D03 v1 và v2

Chạy lại lệnh trên với cùng tệp nhãn và snapshot, dùng `--detector-version v2 --output-dir artifacts/d05-mmhal-v2 --experiment-id mmhal-d03-v2`. Sau đó ghép kết quả theo từng mẫu:

```powershell
python -m d05.worker.compare_visual `
  --before artifacts/d05-mmhal/web-result.json `
  --after artifacts/d05-mmhal-v2/web-result.json `
  --output artifacts/d05-mmhal-v2/web-comparison.json
```

API tự hiển thị bảng trước/sau trong tab **Đánh giá detector** khi tệp so sánh trỏ đúng lần chạy gốc. Tệp so sánh yêu cầu cùng nhãn, checkpoint, ảnh tham chiếu và nội dung từng mẫu. Nếu dùng chính tập đã xem để cải thiện detector, kết quả trước/sau là kiểm tra hồi cứu. Đo khả năng tổng quát cần một tập đã review và chưa dùng khi chỉnh detector.

---

## 1. Cấu trúc thư mục

```text
d05/
├── README.md
├── .gitignore
├── __init__.py
├── worker/
│   ├── __init__.py
│   ├── __main__.py
│   ├── schema.py          # Quy ước ánh xạ verdict <-> label và gom nhiều findings
│   ├── loader.py          # Đọc Ground Truth D02 (JSONL) và đầu ra detector (run_bundle JSON / JSONL)
│   ├── evaluator.py       # Ghép mẫu, phân loại TP/FN/FP/TN/uncertain/lỗi kỹ thuật và tính chỉ số
│   ├── reporter.py        # Xuất JSON summary, bảng theo mã mẫu (CSV/JSONL), báo cáo MD & ví dụ đối chiếu
│   ├── experiments.py     # So sánh nhiều thí nghiệm detector cạnh nhau
│   ├── mock_detector.py   # Bộ sinh kết quả detector giả lập (JSONL & run_bundle) để test trước khi có D03/D04
│   └── cli.py             # Giao diện dòng lệnh
├── tests/
│   ├── test_loader_and_schema.py
│   ├── test_evaluator.py
│   ├── test_reporter_and_experiments.py
│   └── test_cli_e2e.py
└── outputs/               # Đầu ra cục bộ (đã nằm trong .gitignore)
```

---

## 2. Quy ước đánh giá & ánh xạ nhãn

### 2.1. Quy đổi `findings[]` của detector về kết luận cấp mẫu

Mỗi mẫu có thể chứa `0`, `1` hoặc nhiều `finding` theo `contracts/run-bundle.schema.json` (`verdict` thuộc `supported` | `contradicted` | `uncertain`):

1. Nếu `status == "failed"` hoặc có `error` → tách riêng thành **`technical_error`** (không gộp vào `uncertain`).
2. Nếu có ít nhất một finding `contradicted` → kết luận mẫu là **`contradicted` (`false_premise`)**.
3. Ngược lại, nếu có `uncertain` hoặc `findings` rỗng → kết luận mẫu là **`uncertain` (`unclear`)**.
4. Ngược lại (tất cả đều `supported`) → kết luận mẫu là **`supported` (`correct`)**.

### 2.2. Phân loại kết quả đối chiếu với Ground Truth D02

| Nhãn D02 (`gt_label`) | Kết luận Detector (`pred_label`) | Phân loại (`outcome`) | Ý nghĩa |
|---|---|---|---|
| `false_premise` | `false_premise` | `true_positive` | **Bắt đúng lỗi (TP)** |
| `false_premise` | `correct` | `false_negative` | **Bỏ sót lỗi (FN)** |
| `false_premise` | `unclear` | `uncertain_on_false_premise` | **Chưa rõ** (trên ca lỗi) |
| `correct` | `false_premise` | `false_positive` | **Báo nhầm (FP)** |
| `correct` | `correct` | `true_negative` | **Đúng không báo nhầm (TN)** |
| `correct` | `unclear` | `uncertain_on_correct` | **Chưa rõ** (trên ca đúng) |
| `unclear` | `unclear` | `unclear_matched` | **Chưa rõ** (khớp GT chưa rõ) |
| `unclear` | `false_premise` / `correct` | `false_positive_on_unclear` / `correct_on_unclear` | Detector kết luận dứt khoát trên ca GT chưa rõ |

---

## 3. Hướng dẫn chạy nhanh

Chạy từ thư mục gốc repository (`vlm-evaluation-platform-work-detect/`):

### 3.1. Chạy bộ kiểm thử đơn vị & E2E

```powershell
python -m unittest discover -s d05/tests -v
```

### 3.2. Chạy demo giả lập trên dữ liệu D02

Lệnh này sinh ba thí nghiệm giả lập (`mock-balanced`, `mock-strict`, `mock-conservative`) trên các workspace D02 đã thiết lập cục bộ và ghi báo cáo vào `d05/outputs/demo/`:

```powershell
python -m d05.worker demo --ground-truth d02/data --output-dir d05/outputs/demo
```

### 3.3. Đánh giá đầu ra detector thật từ D03 / D04

Hỗ trợ cả **file `run_bundle` JSON** (theo `contracts/run-bundle.schema.json`) lẫn **file `.jsonl` dự đoán từng mẫu** (có `record_uid` hoặc `run_id` + `sample_id`):

```powershell
python -m d05.worker evaluate `
  --ground-truth d02/data `
  --predictions path/to/detector_outputs.json `
  --output-dir d05/outputs/exp-v1 `
  --experiment-id detector-v1 `
  --notes "Prompt v1 trên Qwen2.5-VL"
```

Có thể truyền nhiều file `--predictions` (ví dụ 1 file cho mỗi benchmark) hoặc chỉ định riêng 1 workspace `--ground-truth d02/data/MMHalBench`.

### 3.4. So sánh nhiều thí nghiệm detector

```powershell
python -m d05.worker compare `
  --summaries d05/outputs/exp-v1 d05/outputs/exp-v2 `
  --output-dir d05/outputs/comparison
```

### 3.5. Sinh file dự đoán giả lập (JSONL hoặc `run_bundle`)

```powershell
python -m d05.worker mock-predictions `
  --ground-truth d02/data/MMHalBench `
  --output d05/outputs/mock_mmhal_bundle.json `
  --format run_bundle `
  --profile balanced
```

---

## 4. Các file đầu ra của một lượt đánh giá D05

Trong thư mục `--output-dir`, D05 tạo 6 file:

| File | Mục đích |
|---|---|
| `evaluation_summary.json` | Chỉ số tổng hợp, ma trận nhầm lẫn 3×3, phân rã theo benchmark/category và join diagnostics |
| `per_sample_results.csv` | **Bảng kết quả chi tiết theo mã mẫu** (`record_uid`, `sample_id`, nhãn GT, kết luận detector, `outcome`, bằng chứng — mở trực tiếp bằng Excel) |
| `per_sample_results.jsonl` | Bảng kết quả từng mẫu dạng JSONL cho xử lý tự động |
| `evaluation_report.md` | Báo cáo Markdown tiếng Việt tổng hợp số ca bắt đúng, bỏ sót, báo nhầm, chưa rõ và các chỉ số Precision/Recall/F1 |
| `review_examples.md` | **Bộ ví dụ đối chiếu được chọn lọc đa dạng theo benchmark** cho từng nhóm (TP, FN, FP, Uncertain, TN, lỗi kỹ thuật) để cả nhóm review |
| `review_examples.json` | Dữ liệu JSON của các ví dụ đối chiếu |
