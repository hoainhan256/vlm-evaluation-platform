# B06 — Evaluator

`worker.evaluators` cung cấp các hàm ghép mẫu dùng chung, bộ chấm theo benchmark, công cụ kiểm tra điểm và trình nhập artifact nguồn.

## API dùng chung

`join_worker_outputs(worker_outputs, evaluation_inputs)` ghép kết quả worker với `EvaluationInput` bằng `sample_id` chính xác. Hàm từ chối ID trùng, thiếu hoặc không xác định, trạng thái không hợp lệ và mẫu completed không có response. Các `EvaluationRecord` trả về có reference chỉ dành cho bước đánh giá; không đưa chúng vào suy luận model.

`evaluate_records(records, protocol=..., scorer=...)` áp dụng bộ chấm cho các mẫu completed; mẫu queued, running và failed không được chấm. Các hàm chấm theo dataset gồm `score_pope_records` và `score_hallusionbench_records`.

## Quy tắc theo dataset

- **POPE:** `prediction` và reference phải được chuẩn hóa thành đúng `yes` hoặc `no`. Bộ chấm tính TP/TN/FP/FN, accuracy, precision, recall, F1, tỷ lệ trả lời yes, FPR và FNR cho toàn bộ mẫu cũng như từng nhóm Random/Popular/Adversarial. Bộ chấm từ chối câu trả lời tự do mơ hồ, không tự đoán cách phân tích.
- **HallusionBench:** dùng bộ phân tích Yes/No xác định của dự án và tính aAcc, fAcc, qAcc cùng các chỉ số theo nhóm nguồn. Quy tắc này được gắn nhãn `unverified_draft_rule_based` / `alternative_evaluation_rule_based`; không coi là cách chấm chính thức có GPT-4 hỗ trợ của benchmark.
- **MMHal:** dùng điểm nguồn dạng số nguyên đã lưu trong khoảng 0–6 và ngưỡng `<3` đã ghi nhận. Không gọi một judge khác và không suy ra điểm từ nội dung response/reference.

## Nhập artifact pilot đã sao chép

Chạy từ thư mục gốc VLM Evaluation Platform:

```powershell
python -m worker.evaluators import-artifacts `
  --benchmark-root D:/CODE_HKDN/vlm-hallucination-benchmark `
  --output-dir artifacts/b06-imported-pilots
```

Lệnh đọc CSV pilot POPE dùng chung có 900 dòng, các file đánh giá HallusionBench từ `origin/benchmark/hallusionbench` (hoặc working tree đã checkout), và sổ điểm MMHal đã lưu. Lệnh tạo chín file Run Bundle v1.0 riêng biệt cùng `b06_import_audit.json`. Đầu ra nằm trong thư mục `artifacts/` đã được ignore; file nguồn chỉ được đọc. Chỉ dùng `--overwrite` khi chủ động tạo lại các file đầu ra đó.

`sample_id` của POPE được tạo từ `question_id` chuẩn trong CSV suy luận, rồi đối chiếu với category, ID và question trong dòng báo cáo (ví dụ `pope-adversarial-21`, không phải chỉ số dòng đầu ra `20`).

Các bundle giữ nguyên phạm vi dữ liệu thực tế: POPE có 900 mẫu chung cho mỗi model, HallusionBench có 34 mẫu cho mỗi model, MMHal có 96 mẫu cho mỗi model. Báo cáo POPE ghi chú prompt suy luận và tiền xử lý có khác biệt. Báo cáo MMHal cho biết chưa xác nhận các điểm số này dùng giao thức hoàn toàn giống nhau. HallusionBench dùng giao thức thay thế dựa trên quy tắc đã nêu rõ. Đây là kết quả pilot, không phải các lượt chạy benchmark chính thức đầy đủ.

## Kiểm tra Run Bundle MMHal đã lưu

```powershell
python -m worker.evaluators audit-mmhal data/bundles/smolvlm2-mmhal.bundle.json `
  --expected-count 96 --expected-total 315 --expected-below 34
```

Các giá trị kỳ vọng là tùy chọn để đối chiếu; lệnh không dùng chúng làm dữ liệu nguồn. Điểm bị thiếu vẫn được giữ là thiếu và được báo cáo cho các mẫu completed. Công cụ kiểm tra và trình nhập artifact ghi nhận sai khác, không sửa bundle đầu vào hoặc file kết quả nguồn.

## Chấm lại Run Bundle cũ

```powershell
python -m worker.evaluators evaluate-bundle data/bundles/old-pope.bundle.json
```

Mặc định, lệnh ghi một file `*.evaluated.bundle.json` riêng. Lệnh chỉ thay đổi `samples[].evaluation` và `benchmark`; bundle nguồn, predictions, references, findings và progress được giữ nguyên. POPE yêu cầu response nhị phân đã chuẩn hóa. HallusionBench dùng bộ phân tích thay thế được gắn nhãn ở trên. MMHal tính lại chỉ số tổng hợp từ điểm từng mẫu đã lưu, không chấm văn bản model lần nữa.
