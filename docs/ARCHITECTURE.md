# Kiến trúc và ranh giới triển khai

```text
React ──HTTP──> Node.js API ──> MongoDB / kho artifact
                     │
                     └── job ──> Python worker ──> GPU hoặc API
```

React hiển thị tiến độ, điểm theo giao thức và bằng chứng. Node sở hữu API, quản lý job và vị trí đọc artifact. Python sở hữu logic dataset, mô hình, chấm điểm và detector. MongoDB lưu cấu hình, trạng thái và kết quả. Dùng thư mục artifact ngoài Git cho ảnh, log lớn và trọng số.

## Luồng mục tiêu

1. **Suy luận** tạo đáp án theo model và các mẫu người dùng chọn. Dùng lại đầu ra nếu khóa nhận dạng bao gồm model/revision, dữ liệu/revision, ID, ảnh, prompt và cấu hình sinh đều khớp.
2. **Chấm benchmark** đọc đáp án đã có rồi chấm theo giao thức. Mỗi evaluator giữ chỉ số gốc của bộ dữ liệu và số mẫu được chấm.
3. **Detect** đọc câu trả lời có sẵn cùng ảnh/câu hỏi. Nếu thiếu câu trả lời, tạo job suy luận cho các mẫu thiếu trước. Có thể lưu phát hiện dù chưa có điểm benchmark.

Hàng đợi mục tiêu dùng collection jobs với quyền nhận job nguyên tử, trạng thái riêng và lưu tiến độ theo mẫu. Pilot chạy một job GPU tại một thời điểm. Motif này cho phép API chạy trên máy khác với worker. Ghi riêng lỗi kỹ thuật, trường hợp thiếu bằng chứng và kết luận detector.

## Phạm vi bộ khung

Starter API hiện đọc `run_bundles` trong MongoDB hoặc cùng dữ liệu từ fixture. UI liệt kê lượt chạy và hiển thị từng mẫu. Python hiện có lệnh kiểm tra bundle. Trước khi chạy lớn, B02 và B03 quyết định cách lưu run/sample tách riêng và truy xuất phân trang để tránh đưa cả dataset vào một document. Luồng job, upload, inference, evaluator và detector đều có đầu việc riêng trong bảng phân công.

Trước khi có upload hoặc gọi API từ môi trường chia sẻ, triển khai giới hạn kích thước tệp, kiểm tra định dạng và phân quyền. Ghi rõ dữ liệu nào gửi tới API bên ngoài và giữ khóa ở phía máy chủ. Chỉ nạp checkpoint/adapter do dự án cho phép.
