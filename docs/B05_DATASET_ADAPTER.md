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
# Mỗi phần tử gồm: id ("mmhal" | "pope" | "hallusionbench"), label, supports_text_only, strategies, default_subpath
```

### 2. B03, B04 & D04 — Đọc mẫu suy luận (không rò rỉ `reference`)
```python
from pathlib import Path
from worker.datasets import build_queued_bundle, get_dataset_adapter

adapter = get_dataset_adapter("mmhal")
loaded = adapter.load_dataset(
    Path("artifacts/datasets/mmhal/response_template.json"),
    artifact_root=Path("artifacts"),
    sample_ids=["mmhal-001", "mmhal-017", "mmhal-081"],  # Lọc sớm trước khi kiểm tra file ảnh
    require_images=True,
)

# Khởi tạo run-bundle trạng thái queued
bundle = build_queued_bundle(
    run_id="run-001",
    model_id="HuggingFaceTB/SmolVLM2-2.2B-Instruct",
    model_label="SmolVLM2 2.2B Instruct",
    dataset_info=loaded.info,  # Tự gán revision sha256:<12hex> nếu không truyền tay (phục vụ khóa tái sử dụng D04)
    samples=loaded.samples,
)

# Chuyển sang GenerationRequest của B04 mà tuyệt đối không kèm reference
for sample in loaded.samples:
    model_input = sample.to_model_input()
    gen_kwargs = model_input.to_generation_kwargs(max_new_tokens=256)
    # Hoặc gọi model_input.to_generation_request(max_new_tokens=256) khi đã ghép nhánh B04
```

### 3. B06 & D02 — Quy ước định danh và lấy đáp án tham chiếu
```python
eval_map = adapter.load_evaluation_map(Path("artifacts/datasets/mmhal/response_template.json"))
item = eval_map["mmhal-001"]  # EvaluationInput(sample_id, question, reference, metadata, reference_details)
```

| Dataset (`dataset.id`) | Quy ước `sample_id` | Quy ước `image_ref` | Khóa chính trong `samples[].metadata` |
|---|---|---|---|
| `mmhal` | `mmhal-000` .. `mmhal-095` khi template thiếu ID, khớp hồ sơ baseline. Giữ ID tường minh của nguồn. | `datasets/mmhal/images/<filename>` | `source_index` (`0..95`), `question_type`, `question_topic`, `image_id`, `image_content`, `image_src` |
| `pope` | `pope-{strategy}-{question_id}` | `datasets/pope/images/<image_name>` | `strategy` (`random` \| `popular` \| `adversarial`), `question_id`, `image_name` |
| `hallusionbench` | `hb-{category}-{subcategory}-{set_id}-{figure_id}-{question_id}-v{visual_input}` | `datasets/hallusionbench/images/<relpath>` hoặc `null` khi `visual_input == 0` | `group_id` (cấp set / chia tập D02), `question_group_id` (`qAcc`), `figure_group_id` (`fAcc`), `category`, `subcategory`, `visual_input`, `set_id`, `figure_id`, `question_id`, `modality` (`image_text` \| `text_only`) |

Các khóa đáp án gốc (`reference`, `gt_answer`, `gt_answer_details`, `ground_truth`, `label`, `answer`) bị chặn hoàn toàn khỏi `metadata`. Với HallusionBench, `gt_answer_details` được cấp riêng qua `EvaluationInput.reference_details`.

## Sử dụng CLI

```powershell
# Liệt kê các dataset đã đăng ký
python -m worker.datasets list

# Kiểm tra nhanh cấu trúc nguồn dữ liệu ngoài Git (hỗ trợ --strategy, --sample-id, --offset, --limit, --require-images)
python -m worker.datasets inspect --dataset pope --source artifacts/datasets/pope --strategy adversarial --limit 5

# Nhập kết quả chạy lịch sử (1 file đã điền hoặc ghép responses + template; hỗ trợ --sample-id, --offset, --limit, --require-images) sang run-bundle v1.0
python -m worker.datasets import-run `
  --dataset mmhal `
  --responses data/raw/smolvlm2_mmhal_responses.json `
  --template artifacts/datasets/mmhal/response_template.json `
  --run-id smolvlm2-mmhal-baseline `
  --model-id HuggingFaceTB/SmolVLM2-2.2B-Instruct `
  --model-label "SmolVLM2 2.2B Instruct" `
  --model-revision be92141c8d0ceb98596a923c308ac2bbb4a7c466 `
  --output data/bundles/smolvlm2-mmhal.bundle.json

# Kiểm tra lại bằng starter CLI và bộ unit test
python -m worker data/bundles/smolvlm2-mmhal.bundle.json
python -m unittest discover -s worker/tests -v
```
