# VLM Evaluation Platform

Bộ khung website thực tập để chạy benchmark mô hình thị giác ngôn ngữ và kiểm tra từng câu trả lời dựa trên ảnh. React hiển thị kết quả. API Node.js đọc dữ liệu từ fixture hoặc MongoDB. Phần Python dành cho pipeline benchmark và detector.

## Chạy trên máy thành viên

Cần Node.js 22.12 trở lên và Python 3.11 trở lên. Có thể mở web ngay sau `npm ci` và `npm run dev` để xem dữ liệu mẫu. Để suy luận và Detect trên máy, tạo môi trường Python một lần. Nếu dùng GPU NVIDIA, chọn đúng bản PyTorch CUDA theo máy trước khi chạy lệnh cài các gói còn lại. [Hướng dẫn cài PyTorch](https://pytorch.org/get-started/locally/)

```powershell
npm ci
python -m venv .venv
.\.venv\Scripts\python -m pip install torch torchvision
.\.venv\Scripts\python -m pip install -r worker/requirements-hub.txt
npm run dev
```

Mở [website local](http://127.0.0.1:5173), chọn `demo-001`, rồi chuyển sang `demo-002` và `demo-003` để xem ba trạng thái kiểm tra. API chạy tại [127.0.0.1:3001](http://127.0.0.1:3001/api/health). Nhấn Ctrl+C để dừng hai tiến trình.

1. Mở **Tạo benchmark → Tìm trên Hugging Face**. Chọn model và dataset có sẵn hoặc tìm repo công khai. Sau khi chọn split, web tự chọn cột và giao thức của MMHal, POPE và HallusionBench.
2. Bấm **Kiểm tra tương thích**, chọn **Local** hoặc **Kaggle** và nhập số mẫu. Bắt đầu với **SmolVLM2 500M** và 1–3 mẫu. Kaggle cần đăng nhập CLI và MongoDB một lần trên máy chạy web. [Cấu hình Local và Kaggle](docs/B03_RUNNER.md#chạy-nguồn-hugging-face-qua-local-hoặc-kaggle)
3. Xem từng câu trả lời và điểm ở **Theo dõi**. Với MMHal, tải gói chấm, nhờ GPT-6 trả JSON và nhập điểm. [Hướng dẫn chấm MMHal](docs/B06_EVALUATOR.md#chấm-mmhal-trên-web)
4. Chọn **Mở ảnh và kiểm tra từng mẫu** để chạy Detect trên ảnh và câu trả lời đã lưu. Nút này dùng được trước khi nhập điểm MMHal. Mẫu HallusionBench chỉ có văn bản vẫn có kết quả benchmark theo giao thức đã chọn. [Hướng dẫn D03 và D04](d03/README.md)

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
