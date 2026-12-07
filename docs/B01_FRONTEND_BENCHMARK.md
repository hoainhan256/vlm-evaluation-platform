# B01: Giao diện tạo và theo dõi benchmark

Tài liệu cho người review B01 và những người nối B02, B03, B04, B05 vào giao diện này.

## Giao diện làm được gì

| Tab | Địa chỉ | Chức năng |
|---|---|---|
| Kết quả | `#/results` | Màn hình cũ, không đổi hành vi. Vẫn là tab mặc định. |
| Tạo benchmark | `#/create` | Chọn model chạy trên máy, dataset và phạm vi mẫu. Kiểm tra đầu vào, hiện tóm tắt và cảnh báo, rồi tạo job. |
| Theo dõi | `#/monitor`, `#/monitor/<job_id>` | Danh sách job, trạng thái, thanh tiến độ, dải trạng thái từng mẫu, lỗi cấp job và cấp mẫu, chạy lại mẫu lỗi, bảng đầu ra. |

Phạm vi mẫu có năm cách chọn: N mẫu đầu tiên, N mẫu ngẫu nhiên (có seed, cùng seed cho cùng tập mẫu), một khoảng vị trí, danh sách vị trí (ví dụ `1-5, 9, 12-15`) và toàn bộ dataset. Vị trí bắt đầu từ 1.

Đối chiếu tiêu chí nghiệm thu B01 trong `docs/PHAN_CONG.md`:

- Chọn model, dataset, phạm vi: có (tab Tạo benchmark).
- Hiển thị tiến độ, lỗi và kết quả: có (tab Theo dõi). Điểm benchmark chỉ hiện khi bundle có `benchmark`, hiện chưa có evaluator nên giao diện ghi rõ "Chưa có điểm".
- Dùng fixture khi API ghi đang phát triển: có (backend giả lập, bên dưới).

## Dùng thử trong vài phút

```powershell
npm ci
npm run dev
```

Mở `http://127.0.0.1:5173`, chọn tab **Tạo benchmark**. Ba model giả để thử luồng chạy:

| Model | Hiệu ứng |
|---|---|
| Model giả (luôn thành công) | Job đi qua Đang chờ, Đang chạy, Hoàn tất. |
| Model giả (lỗi một số mẫu) | Mẫu thứ 2, 5, 8... của job bị lỗi, job kết thúc Thất bại. Nút "Chạy lại N mẫu lỗi" chạy riêng các mẫu đó và chúng thành công. |
| Model giả (lỗi khi nạp model) | Job thất bại ngay sau bước nạp model, mọi mẫu lỗi. |

Lưu ý: nếu máy chưa có file `.env` ở thư mục gốc, một số phiên bản Node 22 làm `npm run dev` của API dừng với lỗi `ENOENT ... .env` (xem mục "Vấn đề đã gặp"). Cách tránh: `Copy-Item .env.example .env`.

## Cấu trúc mã

Mã mới nằm trong `apps/web/src/benchmark/`. `apps/web/src/main.jsx` chỉ đổi phần vỏ: thêm thanh tab, định tuyến theo `#`, đổi tên `App` cũ thành `ResultsView` và chuyển thẻ `<header>` ra vỏ chung.

| Tệp | Vai trò |
|---|---|
| `catalog.js` | Danh mục model và dataset dạng **fixture**, mã mẫu fixture. |
| `selection.js` | Phân tích, kiểm tra và quy đổi phạm vi mẫu thành danh sách vị trí. |
| `jobs.js` | Nhãn trạng thái, dựng payload job, tính tiến độ, gom ô cho dải trạng thái. |
| `mockBackend.js` | Backend giả lập chạy trong trình duyệt. |
| `httpBackend.js` | Client gọi API thật, cùng giao diện với backend giả lập. |
| `client.js` | Chọn backend theo `VITE_BENCHMARK_BACKEND`. |
| `CreateBenchmarkView.jsx`, `MonitorView.jsx`, `BackendNotice.jsx` | Giao diện. |
| `usePolling.js`, `format.js`, `errors.js` | Hook polling, định dạng hiển thị, lỗi dùng chung. |
| `benchmark.css` | Kiểu dáng, dùng lại bảng màu của `styles.css`. |

Mọi màn hình chỉ nói chuyện với một đối tượng backend có các hàm `getCatalog`, `createJob`, `listJobs`, `getJob`, `getRun`. Đổi backend không cần sửa màn hình.

## Backend giả lập

- Chạy hoàn toàn trong trình duyệt, lưu job trong `localStorage` nên tải lại trang vẫn còn. Nút "Xóa dữ liệu giả lập" xóa sạch.
- Lịch chạy của mỗi job được tính một lần khi tạo, trạng thái tại thời điểm hiện tại suy ra từ lịch đó. Nhờ vậy kiểm thử được bằng đồng hồ giả.
- Mô phỏng đúng ràng buộc pilot: một job chạy tại một thời điểm, job sau ở trạng thái Đang chờ.
- Mọi đầu ra bắt đầu bằng `[giả lập]`. Bundle `getRun` trả về đúng schema v1 và được test đối chiếu với `validateBundle` của API ở nhiều thời điểm.
- Kiểm tra lại payload như một máy chủ thật sẽ làm (model chưa tải về, mã mẫu sai, mẫu đã có đầu ra...) và trả `ApiError` với mã HTTP tương ứng.

## Nối API thật

Đặt `VITE_BENCHMARK_BACKEND=http` trong `apps/web/.env.local` (mẫu: `apps/web/.env.example`) rồi khởi động lại `npm run dev`. Khi API chưa có endpoint, giao diện hiện thông báo lỗi "API không tồn tại." thay vì sập.

### Đề xuất hợp đồng cho B02 (CHƯA ĐƯỢC DUYỆT)

`contracts/README.md` mới chỉ đề xuất payload tạo job. Phần dưới là những gì giao diện B01 đang giả định. Theo `CONTRIBUTING.md`, thay đổi hợp đồng cần người của cả hai nhóm xem. B01 **không** sửa `contracts/` hay `apps/api/`.

| Phương thức | Đường dẫn | Phản hồi |
|---|---|---|
| GET | `/api/models` | `{ models: [Model] }` |
| GET | `/api/datasets` | `{ datasets: [Dataset] }` |
| POST | `/api/jobs` | Job vừa tạo |
| GET | `/api/jobs` | `{ jobs: [Job] }` |
| GET | `/api/jobs/:jobId` | `Job` |
| GET | `/api/runs/:runId` | Bundle đầy đủ (đã có) |

Lỗi trả dạng `{ "error": "thông báo tiếng Việt" }`, như các endpoint hiện có. Giao diện hiện nguyên văn thông báo này.

**Payload tạo job mới**

```json
{
  "kind": "infer",
  "config": { "model_id": "smolvlm2-2.2b-instruct", "dataset_id": "mmhal" },
  "selection": { "mode": "random", "count": 5, "seed": 42 },
  "sample_ids": ["mmhal-003", "mmhal-019", "mmhal-040", "mmhal-051", "mmhal-077"]
}
```

`selection` là phần bổ sung để truy vết cách chọn mẫu, B02 có thể lưu hoặc bỏ qua. `sample_ids` đã được giải thành danh sách cụ thể.

**Payload chạy lại các mẫu chưa có đầu ra**

```json
{ "kind": "infer", "run_id": "run-0001", "sample_ids": ["mmhal-002", "mmhal-005"] }
```

**Job** (trường bắt buộc: `job_id`, `kind`, `run_id`, `status`, `model`, `dataset`, `progress`)

```json
{
  "job_id": "job-0001", "kind": "infer", "run_id": "run-0001", "retry_of": null,
  "status": "queued | running | completed | failed",
  "phase": "queued | loading_model | inference | done",
  "created_at": "2026-12-04T07:35:05Z", "started_at": null, "finished_at": null,
  "model": { "id": "...", "label": "...", "revision": null },
  "dataset": { "id": "...", "label": "..." },
  "selection": { "mode": "first", "count": 5 },
  "progress": { "requested": 5, "outputs": 0, "failed": 0, "running": 0 },
  "error": null
}
```

- Bốn giá trị `status` trùng schema run-bundle. `phase`, `retry_of`, `selection`, `error` là tùy chọn.
- Thời gian nhận số mili-giây epoch hoặc chuỗi ISO 8601.
- `progress.failed` và `progress.running` là tùy chọn. Nếu thiếu, giao diện hiển thị 0 mẫu lỗi.
- Job kết thúc Thất bại khi có ít nhất một mẫu lỗi (khớp ràng buộc `validateBundle`: bundle `completed` phải đủ đầu ra). Mẫu lỗi có `status: "failed"` và `error` trong bundle.

**Model** `{ id, label, family, kind: "local" | "fake", params, repo, revision, requires_gpu, availability: "ready" | "not_installed" }`

**Dataset** `{ id, label, description, total, total_confirmed, id_prefix }`

## Kiểm thử

```powershell
npm test         # API và web
npm run build
```

`apps/web/test/` dùng `node:test` có sẵn của Node, không thêm phụ thuộc. Bao gồm: phạm vi mẫu (biên, seed, lỗi nhập), vòng đời job giả lập (đồng hồ giả, hàng đợi một job, lỗi nạp model, chạy lại không tính lặp), kiểm tra payload, lưu trữ, client HTTP với `fetch` giả và đối chiếu bundle với `validateBundle`.

Ngoài test tự động, giao diện đã được chạy thử bằng Chromium (Playwright) với đầy đủ kịch bản: nhập sai, tạo job, theo dõi tiến độ theo thời gian thực, lỗi theo mẫu, chạy lại, tải lại trang, xóa dữ liệu, màn hình 390 px và chế độ `http`. Không có lỗi console. Kịch bản này chưa nằm trong repo.

## Giới hạn đã biết và việc cần quyết định

1. **Danh mục là fixture.** Số mẫu của POPE (9000) và HallusionBench (1129) là ước lượng, giao diện gắn nhãn "ước lượng". B05 cần xác nhận theo bản dữ liệu nhóm dùng. MMHal 96 mẫu lấy từ `docs/PHAN_CONG.md`. Tên repo SmolVLM2 và trạng thái "chưa tải về máy" của bản 256M là dữ liệu minh họa, B04 cung cấp danh mục thật.
2. **Mã mẫu.** Fixture dùng `<tiền tố>-<số thứ tự>` (ví dụ `mmhal-007`) và chỉ chọn theo vị trí. Với dataset lớn, B05 cần cho biết cách liệt kê mã mẫu thật, hoặc API nhận `selection` và tự giải.
3. **Chưa có hủy job.** Hợp đồng chưa định nghĩa trạng thái hủy nên giao diện không có nút này.
4. **Khóa tái sử dụng đầu ra** (`docs/ARCHITECTURE.md`) gồm cấu hình sinh. Giao diện chưa có ô nhập cấu hình sinh. B03 và B04 cần quyết định tham số nào hiển thị.
5. **Chỉ job `infer`.** Chấm điểm (`evaluate`) và detect (`detect`) do B06 và nhóm Detect nối vào sau. Khi bundle có `benchmark`, tab Theo dõi đã hiển thị các chỉ số.
6. **Không dùng được tab Kết quả cho job giả lập**, vì chúng chỉ tồn tại trong trình duyệt. Với API thật, run nằm trong `/api/runs` nên tab Kết quả đọc được.
7. **Polling.** Giao diện hỏi lại mỗi giây khi có job đang hoạt động, mỗi 5 giây khi rảnh. Với số lượng mẫu rất lớn, B02 nên phân trang `GET /api/runs/:id` (đã ghi trong `docs/ARCHITECTURE.md`); bảng mẫu hiện chỉ hiển thị 50 dòng mỗi lần nhưng vẫn nhận cả bundle.
8. `main.jsx` còn hàm `formatMetric` cũ. Bản trong `benchmark/format.js` có cùng quy ước. Nên gộp về một chỗ khi D01 sửa `main.jsx`.

## Vấn đề đã gặp ngoài phạm vi B01

`apps/api` chạy `node --env-file-if-exists=../../.env --watch src/server.js`. Trên Node 22.23 khi **không có** file `.env`, cờ `--watch` cố theo dõi file không tồn tại và tiến trình dừng với `ENOENT`, kéo theo `concurrently --kill-others` tắt luôn web. README ghi tạo `.env` là tùy chọn nên đây là lỗi cho người mới. Không sửa trong B01. Người phụ trách B02 nên xem lại (ví dụ bỏ `--env-file-if-exists` hoặc yêu cầu `.env`).
