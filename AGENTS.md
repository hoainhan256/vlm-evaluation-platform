# Hướng dẫn cho người phát triển và trợ lý AI

Đây là website thực tập đánh giá mô hình thị giác ngôn ngữ. React và Node.js đọc kết quả mẫu từ JSON hoặc MongoDB. Worker Python có adapter dataset, import kết quả cũ và adapter SmolVLM2 chạy pilot qua dòng lệnh. Luồng tạo benchmark trên web hiện dùng mô phỏng. Điều phối job thật, chấm và detect tự động đang triển khai.

## Đọc trước khi sửa

1. [README](README.md) để chạy demo.
2. [Ý tưởng và pipeline](docs/PIPELINE.md) để hiểu luồng mục tiêu.
3. [Hợp đồng dữ liệu](contracts/README.md), [schema](contracts/run-bundle.schema.json) và [fixture](contracts/examples/premise-demo.json) để biết dữ liệu giữa các phần.
4. [Bảng phân công](docs/PHAN_CONG.md) và issue ứng với mã việc.
5. [Quy trình đóng góp](CONTRIBUTING.md) trước khi tạo PR.

## Quy tắc thực hiện

- Làm theo mã việc được giao. Dùng fixture hoặc adapter giả nếu phần được nhóm khác phát triển chưa sẵn sàng.
- Tách suy luận, chấm benchmark và phát hiện lỗi. Detector có thể đọc đầu ra chưa chấm. Lỗi kỹ thuật, ca thiếu bằng chứng và lỗi có bằng chứng có ý nghĩa khác nhau.
- Giữ câu trả lời thô, ID mẫu và thông tin nguồn. Giữ điểm theo từng giao thức. Đáp án tham chiếu phục vụ chấm và kiểm tra theo giao thức, không được đưa vào prompt suy luận.
- Khi cần đổi API hoặc schema dùng chung, ghi thay đổi, cập nhật fixture và nhờ đầu mối hai nhóm review. Đi qua PR theo quy trình dự án.
- Repo công khai chỉ chứa mã, tài liệu và fixture được phép công bố. Giữ khóa API, ảnh dataset thật, trọng số và kết quả nội bộ ngoài Git.
- Kiểm tra theo phạm vi thay đổi. Với bộ khung, chạy `npm test`, `npm run build` và `python -m worker contracts/examples/premise-demo.json`. Ghi rõ kết quả đến từ fixture hay một lần chạy model thật.
