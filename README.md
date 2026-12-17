# VLM Evaluation Platform

Website thực tập để benchmark mô hình thị giác ngôn ngữ, lưu kết quả từng mẫu và kiểm tra câu trả lời dựa trên ảnh.

## Chạy trên máy thành viên

Cần Git, Node.js 22.12 trở lên và Python 3.11 trở lên. Dùng MongoDB để lưu lịch sử lượt chạy và bật Kaggle.

### 1. Lấy mã nguồn và cài thư viện

Các lệnh dưới đây dùng PowerShell. Nếu đã clone, mở thư mục repo rồi chạy `git switch main` và `git pull --ff-only`.

```powershell
git clone https://github.com/hoainhan256/vlm-evaluation-platform.git
cd vlm-evaluation-platform
npm.cmd ci
python -m venv .venv
.\.venv\Scripts\python -m pip install torch torchvision
.\.venv\Scripts\python -m pip install -r worker/requirements-hub.txt
```

Trên macOS hoặc Linux, dùng `npm` và `./.venv/bin/python`. Với GPU NVIDIA, dùng bộ chọn PyTorch để lấy lệnh cài CUDA phù hợp và chạy lệnh đó bằng Python trong `.venv`. Kiểm tra CUDA bằng `python -c "import torch; print(torch.cuda.is_available())"` trong cùng môi trường. [Hướng dẫn cài PyTorch](https://pytorch.org/get-started/locally/)

### 2. Khởi động MongoDB và cấu hình web

- Nếu máy Windows đã cài MongoDB dưới dạng dịch vụ, kiểm tra bằng `Get-Service MongoDB`. Khi thấy `Stopped`, mở PowerShell với quyền Administrator và chạy `Start-Service MongoDB`.
- Nếu dùng Docker, mở Docker Desktop hoặc khởi động Docker Engine rồi chạy `docker compose up -d mongo` từ thư mục repo.

Tạo `.env` một lần. Nếu đã có file này, giữ cấu hình hiện tại và chỉ sửa các dòng cần thiết.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Mở `.env` và đặt `STORAGE_MODE=mongo`. Giữ `MONGODB_URI=mongodb://127.0.0.1:27017` nếu MongoDB chạy ở cổng mặc định. Nếu chỉ thử giao diện hoặc lượt Local ngắn, có thể dùng `STORAGE_MODE=fixture`. Chế độ này giữ danh sách job trong bộ nhớ. Có thể chạy `npm.cmd run seed` để nạp các ví dụ khi dùng MongoDB.

### 3. Kết nối Kaggle nếu muốn chạy GPU từ xa

Thực hiện một lần với tài khoản Kaggle của bạn. Tài khoản cần dùng được GPU và Internet trong notebook.

```powershell
.\.venv\Scripts\python -m pip install "kaggle>=2.2.5,<3" six
.\.venv\Scripts\kaggle.exe auth login
.\.venv\Scripts\kaggle.exe quota
```

Sau khi xác nhận đăng nhập trong trình duyệt, thêm hai dòng sau vào `.env` và thay giá trị bằng tên từ URL hồ sơ Kaggle và đường dẫn CLI trên máy bạn.

```dotenv
VLM_KAGGLE_USERNAME=ten-ho-so-kaggle
VLM_KAGGLE_CLI=C:/duong-dan/vlm-evaluation-platform/.venv/Scripts/kaggle.exe
```

Trên Windows, PowerShell lấy đường dẫn bằng `(Resolve-Path .\.venv\Scripts\kaggle.exe).Path`. Trên macOS hoặc Linux, CLI nằm trong `.venv/bin/kaggle`. Giữ thông tin đăng nhập trong cấu hình cá nhân của CLI. [Tài liệu Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md)

### 4. Mở web và chạy pilot

```powershell
npm.cmd run dev
```

Mở [web tại cổng 5173](http://127.0.0.1:5173). [API tại cổng 3001](http://127.0.0.1:3001/api/health) sẽ trả `"storage":"mongo"` khi kết nối đúng. Giữ terminal mở trong lúc sử dụng. Nhấn **Ctrl+C** để dừng web và API.

1. Vào **Tạo benchmark → Hugging Face**. Dán ID `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` và bấm **Tìm**. Làm tương tự với dataset `Shengcao1006/MMHal-Bench`. Web tự chọn split `default / test` và giao thức MMHal. Bạn cũng có thể tìm theo tên rồi bấm **Chọn** trong danh sách kết quả.
2. Bấm **Kiểm tra tương thích**. Chọn **Local** hoặc **Kaggle**, đặt vị trí bắt đầu **1** và số mẫu **1–3**, rồi bấm **Bắt đầu chạy**. Với dataset công khai khác, chọn cột ảnh, câu hỏi và nhãn khi web yêu cầu. [Các giao thức và split hỗ trợ](docs/B03_RUNNER.md#chạy-nguồn-hugging-face-qua-local-hoặc-kaggle)
3. Mở **Theo dõi** để xem tiến độ. **Chờ GPU Kaggle** nghĩa là notebook đã vào hàng đợi. Số mẫu của lượt Kaggle cập nhật sau khi web tải kết quả về. Lượt Local có thể chạy trong lúc Kaggle chờ. Khi quay lại web, dùng cùng database và thư mục `artifacts` để mở lịch sử và kết quả.
4. Với MMHal, ở **Theo dõi**, tải gói chấm, nhờ GPT-6 trả JSON theo rubric rồi nhập lại. Với POPE, HallusionBench và MMMU-Pro, web dùng giao thức tương ứng. [Hướng dẫn chấm MMHal](docs/B06_EVALUATOR.md#chấm-mmhal-trên-web)
5. Mở **Detect ảo giác**, chọn mô hình, dataset và lượt chạy đã lưu. Web tự phân loại từng câu hỏi và chọn một hoặc nhiều phép kiểm theo nhiệm vụ. Chọn số mẫu hoặc kiểm tra toàn bộ mẫu còn lại, sau đó mở mẫu bị đánh dấu mâu thuẫn trong **Tổng hợp phát hiện**. D03 chạy trên máy cục bộ. [Hướng dẫn D03 và D04](d03/README.md)

Nếu Kaggle bị mờ, kiểm tra `.env`, trạng thái MongoDB và đường dẫn Kaggle CLI rồi khởi động lại web. Nếu Kaggle đã chạy xong nhưng tải lỗi, dùng **Tải lại kết quả Kaggle** trong **Theo dõi**. Tab **Đánh giá detector** đọc báo cáo D05 có sẵn trên máy. [Hướng dẫn chạy D05](d05/README.md#đánh-giá-mmhal-và-xem-trên-web)

## Kiểm tra trước khi mở PR

```powershell
npm test
npm run build
python -m worker contracts/examples/premise-demo.json
```

Đọc [ý tưởng và pipeline](docs/PIPELINE.md), [bảng 11 công việc](docs/PHAN_CONG.md), [quy trình đóng góp](CONTRIBUTING.md), [kiến trúc](docs/ARCHITECTURE.md) và [hợp đồng dữ liệu/API](contracts/README.md). Nếu dùng trợ lý AI, hãy cung cấp mã việc và yêu cầu đọc [AGENTS.md](AGENTS.md).

Xem [giao diện benchmark B01](docs/B01_FRONTEND_BENCHMARK.md), [adapter model B04](docs/B04_MODEL_ADAPTER.md) và [adapter dataset B05](docs/B05_DATASET_ADAPTER.md).

Repo công khai lưu mã, tài liệu và fixture giả lập. Ảnh dataset thật, trọng số, báo cáo nội bộ, khóa API và kết quả chưa duyệt nằm ngoài Git. Với dữ liệu thử từ dự án trước, ghi repo/commit nguồn, phạm vi và quyền sử dụng trước khi nhập vào môi trường riêng của nhóm.
