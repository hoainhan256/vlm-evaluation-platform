# B05 Dataset Adapters và Historical Run Importer

Gói `worker.datasets` chuẩn hóa đầu vào dữ liệu cho **MMHal-Bench**, **POPE** và **HallusionBench**, đồng thời cung cấp công cụ chuyển đổi kết quả chạy lịch sử sang định dạng `contracts/run-bundle.schema.json` phiên bản `1.0`.

## Ranh giới trách nhiệm

- **B05 sở hữu:** Danh mục dataset (`list_dataset_descriptors`), đọc/chuẩn hóa mẫu (`MMHalDatasetAdapter`, `POPEDatasetAdapter`, `HallusionBenchDatasetAdapter`), tách cứng đầu vào suy luận không chứa đáp án (`ModelInput`) với đầu vào chấm điểm (`EvaluationInput`), và nhập đáp án lịch sử (`source: "imported"`, để trống `evaluation: null` và `benchmark: null`).
- **Không lấn sang B06 / B03:** Việc chấm điểm POPE, HallusionBench và nhập/đối chiếu điểm judge MMHal thuộc **B06** (`samples[].evaluation`, `benchmark`). Điều phối tiến trình chạy thuộc **B03**.

## Điểm nối cho các đầu việc

### 1. B01 & B02 — Truy vấn danh mục dataset
```python
from worker.datasets import list_dataset_descriptors

descriptors = list_dataset_descriptors()
```

### 2. B03, B04 & D04 — Đọc mẫu suy luận (không rò rỉ `reference`)
```python
from pathlib import Path
from worker.datasets import build_queued_bundle, get_dataset_adapter

adapter = get_dataset_adapter("mmhal")
loaded = adapter.load_dataset(
    Path("artifacts/datasets/mmhal/response_template.json"),
    artifact_root=Path("artifacts"),
    sample_ids=["mmhal-000", "mmhal-017", "mmhal-081"],
    require_images=True,
)

bundle = build_queued_bundle(
    run_id="run-001",
    model_id="HuggingFaceTB/SmolVLM2-2.2B-Instruct",
    model_label="SmolVLM2 2.2B Instruct",
    dataset_info=loaded.info,
    samples=loaded.samples,
)

for sample in loaded.samples:
    model_input = sample.to_model_input()
    gen_kwargs = model_input.to_generation_kwargs(max_new_tokens=256)
    request = model_input.to_generation_request(max_new_tokens=256)
```

### 3. B06 & D02 — Quy ước định danh và lấy đáp án tham chiếu
```python
eval_map = adapter.load_evaluation_map(Path("artifacts/datasets/mmhal/response_template.json"))
item = eval_map["mmhal-000"]
```

| Dataset (`dataset.id`) | Quy ước `sample_id` | Quy ước `image_ref` | Khóa chính trong `samples[].metadata` |
|---|---|---|---|
| `mmhal` | `mmhal-000` .. `mmhal-095` (giữ ID 0-based hoặc 1-based gốc từ nguồn) | `datasets/mmhal/images/<filename>` | `source_index` (`0..95`), `question_type`, `question_topic`, `image_id`, `image_content`, `image_src` |
| `pope` | `pope-{strategy}-{question_id}` | `datasets/pope/images/<image_name>` | `strategy` (`random` \| `popular` \| `adversarial`), `question_id`, `image_name` |
| `hallusionbench` | `hb-{category}-{subcategory}-{set_id}-{figure_id}-{question_id}-v{visual_input}` | `datasets/hallusionbench/images/<relpath>` hoặc `null` khi `visual_input == 0` | `group_id`, `question_group_id` (`qAcc`), `figure_group_id` (`fAcc`), `pair_key`, `figure_key` (khi `visual_input > 0`), `difficulty` (tùy chọn), `category`, `subcategory`, `visual_input`, `set_id`, `figure_id`, `question_id`, `modality` (`image_text` \| `text_only`) |

Các khóa đáp án gốc (`reference`, `gt_answer`, `gt_answer_details`, `ground_truth`, `label`, `answer`) bị chặn hoàn toàn khỏi `metadata`. Với HallusionBench, `gt_answer_details` được cấp riêng qua `EvaluationInput.reference_details`.

### 4. Giao diện cho runner, model adapter và evaluator

- **B03 (Runner):** `adapter.load_dataset(...)` trả về `LoadedDataset(info, samples)` kèm revision để kiểm tra fingerprint khi resume. `build_queued_bundle(...)` khởi tạo bundle ở trạng thái `queued`. Với `require_images=False`, runner có thể xử lý lỗi thiếu ảnh theo từng mẫu. Pilot B03 cần cập nhật fixture MMHal dùng ID từ `mmhal-000` cho nguồn thiếu ID trước khi ghép.
- **B04 (Model Adapter):** `ModelInput.to_generation_request(max_new_tokens=...)` trả về trực tiếp `worker.model_adapters.GenerationRequest` không kèm trường tham chiếu.
- **B06 (Evaluator):** `import_historical_run(...)` hỗ trợ `raw_prediction`, `raw_output`, `raw_response` ngoài các khóa `response`/`model_answer`/`prediction`/`output`/`model_output` và kiểm tra khớp `question` giữa file kết quả với mẫu chuẩn; đầu ra tương thích với `evaluate_historical_bundle(...)`, `join_worker_outputs(...)`, `score_pope_records(...)` và `score_hallusionbench_records(...)`.

## Sử dụng CLI

```powershell
python -m worker.datasets list

python -m worker.datasets inspect --dataset pope --source artifacts/datasets/pope --strategy adversarial --limit 5

python -m worker.datasets import-run `
  --dataset mmhal `
  --responses data/raw/smolvlm2_mmhal_responses.json `
  --template artifacts/datasets/mmhal/response_template.json `
  --run-id smolvlm2-mmhal-baseline `
  --model-id HuggingFaceTB/SmolVLM2-2.2B-Instruct `
  --model-label "SmolVLM2 2.2B Instruct" `
  --model-revision be92141c8d0ceb98596a923c308ac2bbb4a7c466 `
  --output data/bundles/smolvlm2-mmhal.bundle.json

python -m worker data/bundles/smolvlm2-mmhal.bundle.json
python -m unittest discover -s worker/tests -v
```
