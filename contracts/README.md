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

| Phương thức | Đường dẫn | Phản hồi |
|---|---|---|
| GET | `/api/health` | Trạng thái và chế độ lưu |
| GET | `/api/runs` | `{ runs: [...] }`, mỗi phần tử bỏ mảng mẫu |
| GET | `/api/runs/:runId` | Bundle đầy đủ đã lưu |
| GET | `/api/runs/:runId/samples/:sampleId` | Một mẫu hoặc HTTP 404 |

API ghi và job là phần tiếp theo. Đề xuất payload tạo job gồm `kind` (`infer`, `evaluate`, `detect`), `run_id` hoặc cấu hình tạo lượt chạy, danh sách `sample_ids` và tùy chọn tương ứng. Hai đầu mối thống nhất schema job trước khi nối UI với worker.
