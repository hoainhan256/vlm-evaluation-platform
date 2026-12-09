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

Khi bật pilot B03, `GET /api/models` trả `{ models }` và `GET /api/datasets` trả `{ datasets }`. Mỗi dataset trả `sample_ids` theo thứ tự nguồn để web ánh xạ vị trí từ 1 sang mã mẫu chính xác.

Các endpoint `GET /api/hugging-face/search?kind=model|dataset&q=`, `GET /api/hugging-face/splits?dataset=` và `GET /api/hugging-face/preview?dataset=&config=&split=` khám phá nguồn công khai. Search nhận tên, repo ID hoặc link Hugging Face và trả `repos`, `results` có `issue` nếu phát hiện nguồn chưa dùng được, cùng cờ `exact` cho tra cứu trực tiếp. Preview trả thêm `preset` khi có sẵn giao thức và ánh xạ cột. `POST /api/hugging-face/check` nhận `{ model, dataset, config, split, protocol, columns }`. Giao thức chấp nhận `inference`, `yes-no`, `mmhal`, `pope`, `hallusionbench` và `mmmu-pro`. Ba giao thức cuối dùng đúng repo và ánh xạ preset. Với MMMU-Pro, `columns.options` là cột danh sách lựa chọn. Kết quả mẫu lưu `metadata.options` và `metadata.image_count`. Phản hồi kiểm tra có `compatible`, `errors`, `rowsChecked` và revision do Hub trả về khi có.

`GET /api/hugging-face/execution` trả nơi chạy đã được cấu hình và `max_samples`. `POST /api/hugging-face/jobs` nhận các trường của endpoint kiểm tra thêm `execution`, `count` (1 đến `max_samples`), vị trí tùy chọn `offset` (từ 0), `model_revision` và `dataset_revision`. API kiểm tra lại trước khi gửi job và trả HTTP 409 nếu revision đã đổi. Xem tiến độ qua `GET /api/jobs/:id` và kết quả qua `GET /api/runs/:runId`. Dùng `POST /api/hugging-face/jobs/:id/collect` cho lượt Kaggle thất bại khi chưa nhập kết quả. API dùng lại notebook và phiên bản đã lưu.

Gửi `POST /api/jobs` với `kind: "infer"`, `config: { model_id, dataset_id }`, `sample_ids` và tùy chọn `selection` để tạo lượt chạy. Để thử lại mẫu lỗi, gửi `kind: "infer"`, `run_id` và các `sample_ids` cần chạy lại. Phản hồi 201 là đối tượng job. `GET /api/jobs` trả `{ jobs }`, còn `GET /api/jobs/:jobId` trả một job. Job có `job_id`, `run_id`, `status`, `phase`, model, dataset, mã mẫu, tiến độ và lỗi nếu có. API đọc bundle qua các endpoint trong bảng. Các trường nhận đường dẫn, checkpoint và cấu hình Worker không thuộc payload của web.

Với lượt MMHal đã kết thúc, `GET /api/runs/:runId/mmhal-judging` trả dữ liệu chấm và mã SHA-256 của bundle gốc. `POST` cùng đường dẫn nhận `{ run_id, run_fingerprint, judge, scores }`. Mỗi phần tử `scores` mang `sample_id`, điểm nguyên `score` từ 0 đến 6 và `explanation`. API yêu cầu đúng một điểm cho mỗi mẫu có đầu ra, gắn điểm với đúng phiên bản bundle, rồi trả bản Run Bundle đã chấm. Các endpoint đọc run và mẫu trả phần đánh giá đã lưu khi nó còn khớp với bundle gốc.

Với lượt MMHal do worker tạo, `POST /api/runs/:runId/detect` tạo job Detect và trả 201. Gửi `{}` để dùng các mẫu đã có câu trả lời hoặc `{ sample_ids }` để chọn mẫu. Nếu chọn mẫu inference đã lỗi, D04 thêm job thử lại đúng các mẫu còn thiếu và ghi `depends_on` cho job Detect. `GET` cùng đường dẫn trả `{ job, detector, errors }`. Lỗi kỹ thuật của detector tách khỏi lỗi suy luận và khác trạng thái thiếu bằng chứng `uncertain`.

`GET /api/runs/:runId/samples/:sampleId/image` trả ảnh gốc đã đối chiếu fingerprint của B03 hoặc ảnh PNG của lượt Hub đã đối chiếu với `metadata.image_sha256`. Detect dùng được trên mẫu Hub có ảnh và câu trả lời đã lưu. Các endpoint đọc run và mẫu trộn findings D04 cùng điểm B06 khi còn khớp đầu vào. Bundle suy luận gốc được giữ nguyên.
