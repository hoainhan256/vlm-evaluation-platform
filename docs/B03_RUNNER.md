# B03 — Runner Python (pilot)

Runner Python nhận job `infer`, gọi `ModelAdapter` của B04 và ghi run-bundle v1 cùng sidecar. Dùng Python 3.11. API B02 lưu job vào MongoDB hoặc bộ nhớ và chuyển từng job cho runner. Web dùng API để lấy danh mục, gửi job và đọc tiến độ.

## Chạy SmolVLM2 × MMHal từ web

Chuẩn bị Python có PyTorch CUDA và [phụ thuộc SmolVLM2](B04_MODEL_ADAPTER.md#chạy-pilot). Dùng snapshot MMHal chứa `response_template.json` và thư mục `images/`. Tạo JSON cấu hình cục bộ, ví dụ `.cache/web-mmhal-worker.json`:

```json
{
  "datasets": {
    "mmhal": {
      "source": "C:/private/mmhal/response_template.json",
      "image_dir": "C:/private/mmhal/images",
      "revision": "f5f49a938f45ed99e235b8519ba28f76832a2add"
    }
  }
}
```

Điền đúng snapshot và revision đã chuẩn bị. Từ thư mục gốc repo, đặt các biến rồi chạy:

```powershell
$env:VLM_PYTHON = "C:/path/to/venv/Scripts/python.exe"
$env:VLM_WORKER_CONFIG = ".cache/web-mmhal-worker.json"
$env:VLM_HF_CACHE_DIR = "C:/path/to/huggingface/hub"
$env:VLM_ARTIFACT_ROOT = "artifacts/web-pilot"
$env:VITE_BENCHMARK_BACKEND = "http"
$env:STORAGE_MODE = "mongo"
$env:MONGODB_DB = "vlm_web_pilot"
npm ci
npm run dev
```

Mở [Tạo benchmark](http://127.0.0.1:5173/#/create), chọn **SmolVLM2 2.2B Instruct**, **MMHal-Bench** và **3 mẫu đầu tiên**. Với snapshot chuẩn, web hiển thị `mmhal-000` đến `mmhal-002`. Nhấn nút tạo rồi xem trạng thái và câu trả lời ở tab **Theo dõi**. Chỉ chạy lại được những mẫu đã báo lỗi. Job và run dùng chung mã định danh giữa API và worker.

MongoDB lưu job và trạng thái. Runner ghi bundle thực tế cùng sidecar vào `VLM_ARTIFACT_ROOT`. Giữ nguyên database và thư mục này qua lần mở lại để xem kết quả đã lưu. Đặt `STORAGE_MODE=fixture` nếu muốn lưu job tạm trong bộ nhớ. Pilot chạy một tiến trình API cục bộ với tối đa một job Python cùng lúc. Khởi động lại API khi thay đổi cấu hình dataset. Không cần chạy `worker:mock` cho luồng GPU.

### Chạy Qwen3-VL và Phi-4 trên MMHal

Hai model xuất hiện trong danh mục HTTP. Qwen3-VL dùng Python CUDA của worker với Transformers có `Qwen3VLForConditionalGeneration`. Phi-4 dùng môi trường Python riêng vì notebook dùng Transformers 4.48.2 và mã model do Microsoft cung cấp. Cài PyTorch CUDA và torchvision tương thích với GPU trong môi trường Phi-4 trước, sau đó cài các thư viện sau:

```powershell
$env:VLM_PHI4_PYTHON = "C:/path/to/phi4-venv/Scripts/python.exe"
& $env:VLM_PHI4_PYTHON -m pip install "transformers==4.48.2" "accelerate==1.3.0" "peft==0.13.2" "pillow>=11,<12" backoff soundfile scipy
```

Dùng chung `VLM_HF_CACHE_DIR` cho checkpoint. Đặt `VLM_ALLOW_DOWNLOAD=1` để cho phép worker tải checkpoint lần đầu, hoặc tải trước đúng revision rồi khởi động lại API. Revision được báo trong danh mục và trong sidecar của lần chạy. Chọn model, MMHal-Bench và **Toàn bộ dataset** để chạy 96 mẫu.

| Model | Kiểu số | Ảnh | Giải mã |
| --- | --- | --- | --- |
| Qwen3-VL 4B Instruct | BF16 | Cạnh dài tối đa 1024 px, LANCZOS, làm tròn số pixel như notebook Kaggle | Greedy, tối đa 512 token mới |
| Phi-4 Multimodal Instruct | FP16 | Thumbnail tối đa 720 × 720 px, LANCZOS | Greedy, tối đa 256 token mới, attention eager |

Worker tự giới hạn trọng số trên GPU theo VRAM còn trống và offload phần còn lại. Với lượt có thể vượt một giờ, đặt `VLM_INFERENCE_TIMEOUT_MS` theo thời lượng dự kiến rồi khởi động lại API trước khi gửi job. Hai bộ kết quả lịch sử không ghi mã commit của checkpoint, nên mã đã ghim cho lượt chạy web được ghi riêng.

## Chạy nguồn Hugging Face qua Local hoặc Kaggle

Luồng Hub mặc định bật khi chạy `npm run dev`. Làm theo [README](../README.md#chạy-trên-máy-thành-viên) để cài Python. API tự tìm Python trong `.venv` của repo hoặc dùng `VLM_PYTHON` đã cấu hình. Bật MongoDB để giữ trạng thái job qua các lần khởi động và dùng Kaggle.

```powershell
$env:STORAGE_MODE = "mongo"
$env:MONGODB_DB = "vlm_hub_benchmark"
$env:VLM_KAGGLE_USERNAME = "ten-tai-khoan-kaggle"
npm run dev
```

Để chạy Local, cài PyTorch và `worker/requirements-hub.txt` theo README. Worker chọn CUDA nếu có hoặc CPU khi thiếu GPU. Model Hugging Face thông thường cần tương thích với `AutoModelForImageTextToText`, có trọng số Safetensors và nạp được với `trust_remote_code=False`. Phi-4 có adapter riêng dùng revision Microsoft được ghim. Nếu chạy Phi-4 Local, cài môi trường riêng như phần trên rồi đặt `VLM_PHI4_PYTHON`. Khi chọn Kaggle, notebook cài đúng bộ phụ thuộc của model. Kiểm tra Hub xác minh metadata và tối đa 5 dòng đầu. Worker kiểm tra tải model và dữ liệu của phạm vi đã chọn khi chạy.

Để chạy Kaggle, cài `python -m pip install "kaggle>=2.2.5,<3" six`, rồi đăng nhập bằng `kaggle auth login` hoặc lưu token trong cấu hình cá nhân của CLI. Chạy các lệnh trong cùng môi trường Python hoặc đặt `VLM_KAGGLE_CLI` thành đường dẫn tới `kaggle.exe`. Đặt `VLM_KAGGLE_USERNAME` bằng tên từ URL hồ sơ Kaggle, bật MongoDB và khởi động lại API. Kaggle cần quyền tạo notebook có Internet và GPU. API gửi notebook riêng tư cho một lượt, tải theo phiên bản đã lưu và kiểm tra SHA-256 cấu hình, danh sách mẫu và từng ảnh trước khi nhập. Khi tải lỗi, dùng **Tải lại kết quả Kaggle**. Các thành viên có thể dùng GPU Kaggle và vẫn cần Python cục bộ để tổng hợp điểm POPE/HallusionBench và chạy Detect. [Tài liệu Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md)

Mỗi lượt chọn vị trí bắt đầu và số mẫu liên tiếp. Web hiển thị cả số mẫu của split và giới hạn hệ thống. Mặc định cho phép tới 10.000 mẫu mỗi lượt và có thể giảm bằng `VLM_HUB_MAX_SAMPLES` trong `.env`. Số mẫu chọn được phụ thuộc vào số dòng còn lại kể từ vị trí bắt đầu. Với split lớn hơn giới hạn của hệ thống, chia thành nhiều khoảng. Thời hạn chạy mặc định là một giờ và có thể cấu hình qua `VLM_INFERENCE_TIMEOUT_MS`. Mỗi job Detect mặc định kiểm tra tối đa 100 mẫu đầu có ảnh và câu trả lời. Có thể chọn từng mẫu khác từ trang chi tiết. Web tự chọn giao thức và cột cho các nguồn sau.

| Dataset | Split | Cách chấm |
| --- | --- | --- |
| `Shengcao1006/MMHal-Bench` | `default/test` | Nhập điểm GPT-6 theo rubric MMHal |
| `lmms-lab-encoder/POPE` | `default/test` hoặc một nhóm trong `Full` | Binary B06 theo nhóm có mẫu hợp lệ. Đầu ra không hợp lệ có bộ đếm riêng và bị loại khỏi các chỉ số binary. |
| `lmms-lab-encoder/HallusionBench` | `default/image` hoặc `default/non_image` | Cách chấm dựa trên quy tắc của dự án. aAcc, fAcc và qAcc tính trên phạm vi pilot; cặp thiếu số hàng tối thiểu bị bỏ qua. |
| `MMMU/MMMU_Pro` | `standard (4 options)/test`, `standard (10 options)/test`, `vision/test` | `mmmu-pro-direct-v1` đối chiếu ký tự của lựa chọn. Accuracy tính trên các mẫu model đã trả lời, gồm cả đầu ra sai định dạng. |

MMMU-Pro Standard đặt ảnh vào đúng vị trí được đánh dấu trong câu hỏi và các phương án. Với Vision, model đọc câu hỏi và lựa chọn từ ảnh. Mẫu nhiều ảnh có bản ghép để xem trên web. Lượt MMMU-Pro hiển thị ảnh, lựa chọn và kết quả chấm theo mẫu. D03 hiện dành cho các giao thức đã hỗ trợ kiểm tra nội dung câu trả lời. Giao thức trắc nghiệm này dùng cho pilot và ghi riêng với kết quả leaderboard. [Định dạng MMMU-Pro](https://huggingface.co/datasets/MMMU/MMMU_Pro)

Với repo Hub công khai khác, chọn cấu hình, split và ánh xạ cột trên web. Worker đọc cột Image có byte ảnh nhúng từ phiên bản đã ghim. Chọn **Có / Không** nếu có nhãn chuẩn hoặc chọn **Chỉ suy luận** để giữ đầu ra thô. Chạy bằng Hub ghi lại cấu hình, ảnh và đầu ra của lượt chạy. Từ **Theo dõi**, mở chi tiết để đọc ảnh đã lưu và dùng D03. Trên máy CPU, detector dùng SmolVLM2 500M, và ghi rõ phiên bản detector trong kết quả. Các cấu hình chạy lại notebook MMHal cũ vẫn có hướng dẫn ở phần trên.

## Chạy job giả lập

Tạo file cấu hình chỉ dành cho worker ở ngoài repo công khai. Đường dẫn tương đối được tính từ thư mục chứa file cấu hình:

```json
{
  "artifact_root": "C:/vlm-artifacts/runs",
  "datasets": {
    "mmhal": {
      "source": "datasets/mmhal/response_template.json",
      "artifact_root": "C:/vlm-artifacts"
    }
  }
}
```

Thư mục dataset, ảnh, cấu hình worker, run bundle, trọng số model và log phải nằm ngoài Git. Đặt biến `VLM_WORKER_CONFIG` hoặc truyền `--config`:

```powershell
python -m worker.runner --job worker/tests/fixtures/b03_job_create.json --config C:/private/vlm-worker.json
python -m worker.runner --job worker/tests/fixtures/b03_job_resume.json --config C:/private/vlm-worker.json
```

Các model giả có ID `fake-ok`, `fake-flaky` (cứ mỗi mẫu thứ hai sẽ lỗi) và `fake-load-error`. `smolvlm2-2.2b-instruct` nằm trong allowlist và chỉ import adapter B04 khi cần; mặc định model dùng revision B04 đã ghim và cache cục bộ. Có thể cấu hình runtime bằng `VLM_DEVICE`, `VLM_HF_CACHE_DIR` và `VLM_ALLOW_DOWNLOAD=1`. Job không được tự chọn đường dẫn checkpoint.

`--artifact-root` ghi đè thư mục đầu ra. Nếu không có, runner lần lượt dùng `VLM_ARTIFACT_ROOT`, `artifact_root` trong worker config, rồi `artifacts/runs`. Khi resume, chỉ dùng `--run-bundle` nếu đường dẫn có dạng `<artifact-root>/<run_id>/run-bundle.json`.

## Job cục bộ phiên bản 0.1

Định dạng fixture chỉ dành cho pilot B03, chưa phải hợp đồng API đã duyệt của B02. Job chứa sample ID chuẩn, model ID trong allowlist, dataset ID và `max_new_tokens`; job không chứa đường dẫn file. `mode=create` tạo bundle v1 ở trạng thái queued qua B05; `mode=resume` yêu cầu bundle hiện có và fingerprint sidecar phải khớp. Job retry phải chỉ rõ job trước bằng `retry_of` và các ID lỗi bằng `retry_sample_ids`. Mẫu completed không bị chạy lại.

## Lưu trữ và khôi phục

Thư mục của mỗi run gồm:

- `run-bundle.json`: bundle theo schema v1, được thay thế nguyên tử sau mỗi mẫu.
- `meta.json`: sidecar phiên bản 0.1 gồm identity model/processor, revision dataset, cấu hình sinh, fingerprint đầu vào, số lần thử và các job ID.
- `events.jsonl`: các sự kiện vòng đời mẫu và telemetry nối tiếp theo từng dòng. File không chứa prompt, reference, raw response, đường dẫn cục bộ hoặc token/key.
- `.runner.lock`: khóa theo từng run ở cấp hệ điều hành; được nhả khi tiến trình thoát.

Fingerprint run bao gồm revision model và processor, revision dataset, cấu hình sinh, câu hỏi, sample ID chuẩn, image reference và hash nội dung ảnh. Nếu fingerprint khác, runner dừng resume mà không ghi đè bundle. Sau khi khởi động lại, mẫu `running` được đưa về `queued`; đầu ra đã hoàn tất được giữ nguyên. Khi một mẫu lỗi, runner ghi nhận lỗi rồi tiếp tục các mẫu sau. Trạng thái run là `failed` nếu có mẫu lỗi, `completed` nếu toàn bộ mẫu được yêu cầu hoàn tất, còn lại là `queued` hoặc `running`.

Pilot ghi lại toàn bộ bundle sau mỗi mẫu và phù hợp với run nhỏ (tối đa 100 mẫu). Lưu trữ từng mẫu ở quy mô lớn và nhận job qua Mongo/HTTP thuộc phần tích hợp B02.

## Lệnh kiểm tra

```powershell
python -m unittest discover -s worker/tests -v
python -m worker contracts/examples/premise-demo.json
npm test
npm run build
```

Python test dùng dataset tạm và model giả; không cần GPU, trọng số hoặc artifact dataset thật.
