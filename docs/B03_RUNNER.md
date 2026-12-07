# B03 — Runner Python (pilot)

Package này chạy job `infer` từ fixture JSON cục bộ, gọi `ModelAdapter` của B04 và ghi run-bundle v1 cùng sidecar riêng. Dùng Python 3.11. Pilot hiện chưa lấy job từ MongoDB của B02: mock worker B02 đang tự nhận job queued, còn payload job dùng chung chưa có cấu hình tạo dataset/model. Các port lưu trữ cục bộ giúp thử nghiệm độc lập trong lúc nhóm thống nhất cách tích hợp.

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
