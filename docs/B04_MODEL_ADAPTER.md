# B04 Model adapter và pilot SmolVLM2

B04 chuẩn hóa cách runner gọi một model. SmolVLM2 là adapter đầu tiên để thử trên GPU. Một adapter API sau này có thể triển khai cùng giao diện mà không cần sửa hàm gọi model. B04 không thêm scheduler, evaluator, detector hoặc API web.

## Điểm nối với B03

- Import `ModelAdapter`, `GenerationRequest` và `GenerationResult` từ `worker.model_adapters`.
- B03 tạo adapter từ cấu hình cho phép, đọc `adapter.identity` một lần cho metadata của run, rồi gọi `adapter.generate(request)` cho từng mẫu. Khởi tạo một instance cho nhóm mẫu dùng cùng model và gọi `adapter.close()` trong `finally`.
- Request gồm `sample_id`, `question`, đường dẫn ảnh do runner đã resolve và `max_new_tokens`. Giao diện cho phép đường dẫn ảnh trống để adapter khác hỗ trợ text-only. Adapter SmolVLM2 trong B04 hỗ trợ một ảnh cục bộ và báo lỗi rõ nếu thiếu ảnh.
- Kết quả có `sample_id`, `raw_response` chưa chỉnh sửa, thời gian chạy và các trường đếm token, lý do dừng nếu có. B03 ghi `raw_response` vào `samples[].response` và giữ telemetry ở nơi thích hợp. `ModelAdapterError` là lỗi mà runner có thể ghi nhận cho lượt chạy hoặc mẫu. Adapter không nhận nhãn hay đáp án tham chiếu.
- Với model qua API, cùng interface có thể trả `model_revision` hoặc `generated_tokens` là null khi provider không cung cấp. B04 có adapter giả để kiểm thử interface này. Kết nối dịch vụ API thật có thể bổ sung sau.

```python
from pathlib import Path

from worker.model_adapters import GenerationRequest
from worker.model_adapters.smolvlm2 import SmolVLM2Adapter, SmolVLM2Config

adapter = SmolVLM2Adapter(SmolVLM2Config(cache_dir=Path(".cache/hf")))
try:
    identity = adapter.identity
    result = adapter.generate(GenerationRequest("sample-001", "What do you see?", Path("data/image.jpg")))
finally:
    adapter.close()
```

## Chạy pilot

Cần Python 3.11, GPU NVIDIA hỗ trợ BF16 và PyTorch CUDA tương thích với GPU. Trong môi trường Python đã cài PyTorch CUDA, cài thêm:

```powershell
python -m pip install -r worker/requirements-smolvlm2.txt
```

Chuẩn bị manifest JSON cục bộ gồm **3–8** phần tử. Mỗi phần tử có đúng ba trường. Đường dẫn ảnh có thể là đường dẫn tuyệt đối hoặc tương đối tính từ manifest. Lấy câu hỏi và ảnh thật từ cùng revision dataset để chạy pilot. Ví dụ dưới đây minh họa một phần tử:

```json
{"sample_id": "sample-001", "question": "What do you see?", "image_path": "../data/image.jpg"}
```

```powershell
python -m worker.b04_pilot --samples .cache/mmhal-inputs.json --cache-dir C:/path/to/hf-hub --output .cache/mmhal-pilot.json
python -m unittest discover -s worker/tests -v
```

Adapter dùng revision model và processor cố định. Pilot mặc định đọc cache cục bộ. Thêm `--allow-download` khi cần tải checkpoint từ Hugging Face. Dùng tên file đầu ra mới cho mỗi pilot. Kết quả JSON ghi metadata model, thiết lập sinh, câu trả lời thô hoặc lỗi theo mã mẫu, số token và độ trễ tính cả tiền xử lý. Điểm benchmark được thực hiện ở B06. Giữ ảnh, manifest nhập và đầu ra thô của dataset thật ngoài repo công khai.

Nguồn checkpoint và hướng dẫn processor tại [model card SmolVLM2-2.2B-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct).

## Biên bản pilot B04

Ngày 03/12/2026. Pilot đọc MMHal-Bench revision `f5f49a938f45ed99e235b8519ba28f76832a2add`. Đã kiểm tra SHA-256 của template và ba ảnh theo provenance của snapshot. RTX 5060 dùng CUDA 12.8, BF16, SDPA và tối đa 256 token mới, với PyTorch 2.11.0+cu128 và Transformers 5.23.0.

| Mẫu | Trạng thái | Token sinh | Đáp án thô khớp baseline đã lưu |
|---|---|---:|---|
| mmhal-001 | completed | 13 | Có |
| mmhal-017 | completed | 11 | Có |
| mmhal-081 | completed | 24 | Có |

Đủ 3/3 đầu ra. Cả ba dừng ở token kết thúc. Model và processor revision là `be92141c8d0ceb98596a923c308ac2bbb4a7c466`. SHA-256 của JSON kết quả nội bộ là `03a4c78661d178857229f9231573fbdff8de6e0c2b88144ff05f76ddefae54fb`. Phép thử này kiểm tra tính tương thích của adapter với suy luận thật. Điểm số và chất lượng phát hiện thuộc các bước đánh giá riêng.
