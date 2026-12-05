# Hợp đồng dữ liệu phiên bản 1

`run-bundle.schema.json` là schema kiểm tra bundle kết quả. `examples/premise-demo.json` là dữ liệu giả lập được cả hai nhóm dùng để phát triển độc lập.

| Phần | Bên ghi | Bên đọc |
|---|---|---|
| `run_id`, `model`, `dataset`, `progress` | Runner hoặc trình nhập | API, giao diện |
| `samples[].response`, `status`, `error` | Adapter và runner | Evaluator, detector, giao diện |
| `samples[].reference`, `metadata`, `image_ref` | Dataset adapter | Pipeline theo quyền cần thiết |
| `samples[].evaluation`, `benchmark` | Evaluator | Giao diện benchmark |
| `samples[].findings` | Detector | Giao diện detect |

Khóa mẫu là `run_id + sample_id`. `image_ref` có thể là null với đầu vào chỉ có văn bản. Với ảnh thật, dùng tham chiếu do backend quản lý. `evaluation: null` nghĩa là chưa có kết quả chấm. `findings: []` nghĩa là chưa có phát hiện được lưu. Kết luận `uncertain` giữ riêng các trường hợp thiếu bằng chứng. `benchmark.metrics` có nhãn, giá trị và đơn vị, để POPE, HallusionBench và MMHal có thể giữ cách tính riêng. Giá trị `ratio` được lưu dưới dạng tỷ lệ 0–1.

Dataset adapter giữ thông tin theo từng bộ, ví dụ group ID của HallusionBench, chiến lược POPE và danh sách nội dung ảnh MMHal. Runner chỉ truyền dữ liệu được phép vào prompt của model. Các trường tham chiếu dùng ở bước chấm hoặc kiểm tra theo giao thức.

## API đang chạy

### Run Bundle APIs

| Phương thức | Đường dẫn | Phản hồi |
|---|---|---|
| GET | `/api/health` | Trạng thái API và chế độ lưu |
| GET | `/api/runs` | `{ runs: [...] }`, mỗi phần tử bỏ mảng mẫu |
| GET | `/api/runs/:runId` | Bundle đầy đủ đã lưu |
| GET | `/api/runs/:runId/samples/:sampleId` | Một mẫu hoặc HTTP 404 |

### Job APIs

| Phương thức | Đường dẫn | Chức năng |
|---|---|---|
| POST | `/api/jobs` | Tạo Job mới |
| GET | `/api/jobs` | Lấy danh sách Job |
| GET | `/api/jobs/:jobId` | Lấy chi tiết Job |
| PATCH | `/api/jobs/:jobId/status` | Cập nhật trạng thái Job |

### Tạo Job

Request:

```json
{
  "kind": "infer",
  "run_id": "demo-premise-001",
  "sample_ids": ["demo-001", "demo-002"],
  "options": {}
}
```

Quy định:

- `kind`: bắt buộc, nhận một trong `infer`, `evaluate`, `detect`.
- `run_id`: bắt buộc, phải tồn tại trong MongoDB.
- `sample_ids`: bắt buộc, là mảng không rỗng, không chứa ID trùng lặp; các sample phải thuộc Run tương ứng.
- `options`: object tùy chọn, mặc định `{}`.

Khi thành công, API trả HTTP `201` và Job mới với trạng thái ban đầu `queued`.

### Job Status

Các trạng thái:

- `queued`: đang chờ xử lý.
- `running`: đang được xử lý.
- `completed`: xử lý thành công.
- `failed`: xử lý thất bại.

Các chuyển đổi hợp lệ:

```text
queued -> running
running -> completed
running -> failed
```

Hai trạng thái `completed` và `failed` là trạng thái kết thúc.

### Job Data Structure

Job được lưu trong MongoDB collection `jobs`, gồm:

| Field | Ý nghĩa |
|---|---|
| `job_id` | ID duy nhất của Job |
| `kind` | Loại tác vụ |
| `run_id` | ID của Run Bundle |
| `sample_ids` | Danh sách sample cần xử lý |
| `options` | Cấu hình bổ sung |
| `status` | Trạng thái Job |
| `created_at` | Thời điểm tạo |
| `updated_at` | Thời điểm cập nhật |
| `result` | Kết quả xử lý |
| `error` | Thông tin lỗi nếu thất bại |

### Cập nhật trạng thái Job

Chuyển sang `running`:

```json
{
  "status": "running"
}
```

Chuyển sang `completed`:

```json
{
  "status": "completed",
  "result": {
    "processed_samples": 2
  }
}
```

Chuyển sang `failed`:

```json
{
  "status": "failed",
  "error": "Processing failed."
}
```

API kiểm tra trạng thái và quy tắc chuyển đổi trước khi cập nhật. Request không hợp lệ trả HTTP `400`, Job không tồn tại trả HTTP `404`, chuyển trạng thái không hợp lệ trả HTTP `409`.

### Mock Worker

Mock Worker mô phỏng quá trình xử lý Job bằng MongoDB:

1. Tìm Job có trạng thái `queued`.
2. Nhận Job và chuyển sang `running`.
3. Mô phỏng thời gian xử lý.
4. Kiểm tra Run và các sample được yêu cầu.
5. Lưu kết quả giả lập và chuyển sang `completed`.
6. Nếu xử lý gặp lỗi, lưu thông tin lỗi và chuyển sang `failed`.

Chạy Worker:

```powershell
npm run worker:mock -w @vlm/api
```

Worker sử dụng MongoDB collection `jobs` và `run_bundles`, kiểm tra Job định kỳ mỗi 2 giây.

**Lưu ý:** Đây là Mock Worker phục vụ phát triển và kiểm thử luồng Job. Nó chưa thực hiện inference, evaluation hoặc detection bằng mô hình AI thật.

### Kiểm thử

Chạy toàn bộ API và Worker tests:

```powershell
npm test
```

Chạy tại thư mục gốc repository.

Job API và Mock Worker hiện sử dụng MongoDB khi cấu hình `STORAGE_MODE=mongo`. Payload hiện tại yêu cầu `run_id` đã tồn tại; việc tạo Run mới từ cấu hình cần được thống nhất riêng giữa API và Worker trước khi tích hợp.
