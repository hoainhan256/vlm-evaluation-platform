# VLM Evaluation Platform

Bộ khung website thực tập để chạy benchmark mô hình thị giác ngôn ngữ và kiểm tra từng câu trả lời dựa trên ảnh. React hiển thị kết quả. API Node.js đọc dữ liệu từ fixture hoặc MongoDB. Phần Python dành cho pipeline benchmark và detector.

## Bắt đầu trong năm phút

Cần Node.js 22.12 trở lên, npm và Python 3.11 trở lên. Bản demo mặc định chạy được với CPU và dùng fixture JSON tại chỗ.

```powershell
npm ci
npm run dev
```

Mở [website local](http://127.0.0.1:5173), chọn `demo-001`, rồi chuyển sang `demo-002` và `demo-003` để xem ba trạng thái kiểm tra. API chạy tại [127.0.0.1:3001](http://127.0.0.1:3001/api/health). Nhấn Ctrl+C để dừng hai tiến trình.

Giao diện có ba tab **Kết quả**, **Tạo benchmark** và **Theo dõi**. Mặc định, hai tab tạo và theo dõi dùng backend giả lập trong trình duyệt.

Để chạy SmolVLM2 thật từ hai tab này, cấu hình API và worker theo [hướng dẫn pilot SmolVLM2 × MMHal](docs/B03_RUNNER.md#chạy-smolvlm2--mmhal-từ-web). Sau khi có đầu ra, dùng mục **Chấm MMHal bằng GPT-6** ở tab **Theo dõi** để tải gói chấm, nhập điểm và xem kết quả từng mẫu. Xem [hướng dẫn B06](docs/B06_EVALUATOR.md#chấm-mmhal-trên-web).

Trong **Theo dõi**, chọn **Mở ảnh và kiểm tra từng mẫu**, sau đó bấm **Kiểm tra các mẫu đã có đầu ra**. Detect đọc ảnh MMHal gốc và kiểm tra chi tiết trong câu trả lời đã lưu. Có thể dùng Detect ngay khi có đáp án, kể cả khi chưa chấm điểm B06. [Hướng dẫn D03 và D04](d03/README.md)

Tab **Đánh giá detector** hiển thị số ca bắt đúng, bỏ sót, báo nhầm và chưa kết luận trên tập có nhãn D02. [Hướng dẫn chạy D05](d05/README.md#đánh-giá-mmhal-và-xem-trên-web)

## Dùng MongoDB đã cài trên máy

1. Kiểm tra dịch vụ MongoDB đã chạy và sửa `MONGODB_URI` nếu khác địa chỉ mặc định. Nếu chưa cài MongoDB và có Docker, chạy `docker compose up -d mongo`.
2. Trong thư mục gốc, sao chép `.env.example` thành `.env`. Đặt `STORAGE_MODE=mongo`.
3. Chạy `npm run seed` để nạp fixture vào database riêng `vlm_evaluation`, rồi chạy `npm run dev`. Seed có thể gọi lại và giữ các bản ghi đã có.

```powershell
Copy-Item .env.example .env
# Chỉnh STORAGE_MODE=mongo trong .env
npm run seed
npm run dev
```

MongoDB tùy chọn cho local development. Cấu hình Compose công bố cổng chỉ trên máy local. Khi triển khai web dùng chung, đội cần cấu hình xác thực và quản lý kết nối riêng.

## Kiểm tra trước khi mở PR

```powershell
npm test
npm run build
python -m worker contracts/examples/premise-demo.json
```

Đọc [ý tưởng và pipeline](docs/PIPELINE.md), [bảng 11 công việc](docs/PHAN_CONG.md), [quy trình đóng góp](CONTRIBUTING.md), [kiến trúc](docs/ARCHITECTURE.md) và [hợp đồng dữ liệu/API](contracts/README.md). Nếu dùng trợ lý AI, hãy cung cấp mã việc và yêu cầu đọc [AGENTS.md](AGENTS.md).

Xem [giao diện benchmark B01](docs/B01_FRONTEND_BENCHMARK.md), [adapter model B04](docs/B04_MODEL_ADAPTER.md) và [adapter dataset B05](docs/B05_DATASET_ADAPTER.md).

Repo công khai lưu mã, tài liệu và fixture giả lập. Ảnh dataset thật, trọng số, báo cáo nội bộ, khóa API và kết quả chưa duyệt nằm ngoài Git. Với dữ liệu thử từ dự án trước, ghi repo/commit nguồn, phạm vi và quyền sử dụng trước khi nhập vào môi trường riêng của nhóm.
