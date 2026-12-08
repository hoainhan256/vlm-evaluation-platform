# B06 Evaluator

`worker.evaluators` provides shared sample joining, benchmark scorers, score audits, and a source-artifact importer.

## Shared API

`join_worker_outputs(worker_outputs, evaluation_inputs)` joins worker records with `EvaluationInput` by exact `sample_id`. It rejects duplicate, missing, and unknown IDs, invalid statuses, and completed outputs without a response. Returned `EvaluationRecord` objects contain references for evaluation only; keep them out of model inference.

`evaluate_records(records, protocol=..., scorer=...)` applies a scorer to completed records and leaves queued, running, and failed records unevaluated. Dataset-specific scorer entry points are `score_pope_records` and `score_hallusionbench_records`.

## Dataset protocols

- **POPE:** `prediction` and reference must already be normalized to exactly `yes` or `no`. The scorer computes TP/TN/FP/FN, accuracy, precision, recall, F1, yes ratio, FPR and FNR overall and by Random/Popular/Adversarial. Ambiguous free text is rejected; it does not silently invent a parser.
- **HallusionBench:** ports the project's deterministic Yes/No parser and computes aAcc, fAcc and qAcc plus source subgroup metrics. The protocol remains labeled `unverified_draft_rule_based` / `alternative_evaluation_rule_based`; it is not represented as the benchmark's GPT-4-assisted official scoring.
- **MMHal:** uses persisted integer source scores on a 0–6 scale and the saved `<3` threshold. It does not call another judge or infer scores from response/reference text.

## Chấm MMHal trên web

1. Mở một lượt MMHal đã kết thúc từ tab **Theo dõi**. Chọn **Tải gói chấm JSON**. Tệp gồm hướng dẫn, mã lượt chạy, dấu vân tay đầu ra, nhãn nội dung ảnh, câu hỏi, đáp án tham chiếu và câu trả lời nguyên văn của từng mẫu có đầu ra.
2. Gửi tệp cho GPT-6 và yêu cầu trả JSON theo hướng dẫn trong gói. Dán toàn bộ JSON vào ô **Kết quả GPT-6 (JSON)** rồi chọn **Lưu điểm và xem kết quả**. Web không kết nối tài khoản ChatGPT hoặc gọi API giám khảo.
3. B06 kiểm tra các mã mẫu, tính tổng, điểm trung bình và tỷ lệ dưới 3 trên số mẫu có điểm. Từng dòng hiển thị điểm, ngưỡng và lý do trả về. Dùng bộ lọc **Điểm MMHal dưới 3** để xem các mẫu bị gắn cờ. Mẫu lỗi kỹ thuật được giữ riêng.

Giao thức `mmhal-gpt6-chat-import-v1` lưu điểm GPT-6 do người dùng nhập. Gói chấm giữ các trường đầu vào và thang độ đầy đủ/ảo giác của [script MMHal-Bench gốc](https://huggingface.co/datasets/Shengcao1006/MMHal-Bench/blob/main/eval_gpt4.py). Kết quả sử dụng giám khảo và cách chạy của dự án. Đầu vào không hợp lệ được báo lỗi để sửa và nhập lại.

Điểm và lý do nằm trong `mmhal-evaluation.json` dưới thư mục hiện vật của lượt chạy. Bundle suy luận gốc được giữ nguyên. Khi đầu ra gốc đổi sau một lần chạy lại, web cần một gói chấm tương ứng với đầu ra mới.

## Import cloned pilot artifacts

From the VLM Evaluation Platform root:

```powershell
python -m worker.evaluators import-artifacts `
  --benchmark-root D:/CODE_HKDN/vlm-hallucination-benchmark `
  --output-dir artifacts/b06-imported-pilots
```

The command reads the shared 900-row POPE pilot CSV, HallusionBench evaluation files from `origin/benchmark/hallusionbench` (or the checked-out working tree), and the MMHal saved score ledger. It writes nine independent Run Bundle v1.0 files and `b06_import_audit.json`. Output goes under the ignored `artifacts/` directory; source artifacts are read-only. Use `--overwrite` only when intentionally regenerating those output files.

POPE `sample_id` is built using canonical `question_id` from the source inference CSV, cross-checked against the report row's category, ID, and question (for example `pope-adversarial-21`, not the output row index `20`).

The bundles preserve their actual scopes: POPE has 900 common rows per model, HallusionBench has 34 rows per model, and MMHal has 96 rows per model. POPE's report notes that inference prompts and preprocessing differ. The MMHal report says its scores are not established as identical-protocol comparisons. HallusionBench uses the explicitly alternative rule-based protocol. These are pilot results, not full official benchmark runs.

## Audit a saved MMHal Run Bundle

```powershell
python -m worker.evaluators audit-mmhal data/bundles/smolvlm2-mmhal.bundle.json `
  --expected-count 96 --expected-total 315 --expected-below 34
```

Expected values are optional assertions; the command does not treat them as source data. Missing scores remain missing and are reported for completed samples. The audit and artifact importer record discrepancies and never modify input bundles or source result files.

## Re-evaluate a historical Run Bundle

```powershell
python -m worker.evaluators evaluate-bundle data/bundles/old-pope.bundle.json
```

The command writes a separate `*.evaluated.bundle.json` by default. It changes only `samples[].evaluation` and `benchmark`; the source bundle, predictions, references, findings, and progress are preserved. POPE requires normalized binary responses. HallusionBench uses the labeled alternative parser above. MMHal recomputes summary metrics from already-saved per-sample scores and never judges model text again.
