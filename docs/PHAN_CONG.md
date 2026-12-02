# Bảng đăng ký 11 công việc

Mỗi người chọn một mã việc. Nhắn nhóm trưởng theo mẫu **Họ tên – mã việc – thời điểm có thể demo đầu tiên**. Nhóm Benchmark có 6 việc và nhóm Detect có 5 việc. Mỗi đầu việc cần một người phụ trách và một người khác review.

| Mã | Nhóm | Công việc | Tiêu chí nghiệm thu | Họ tên |
|---|---|---|---|---|
| B01 | Benchmark | Frontend tạo và theo dõi benchmark | Chọn model, dataset, phạm vi. Hiển thị tiến độ, lỗi và kết quả. Dùng fixture khi API ghi đang phát triển. | |
| B02 | Benchmark | API Node.js và MongoDB dùng chung | Tạo job, giữ trạng thái, trả kết quả theo run và mẫu. Dùng worker giả mô phỏng queued, running, completed và failed. | |
| B03 | Benchmark | Python runner và lưu đầu ra | Nhận job, gọi adapter, ghi từng mẫu. Có thể tiếp tục sau lỗi mà không tính lặp mẫu. Kiểm tra trước bằng model giả. | |
| B04 | Benchmark | Adapter model | Chạy SmolVLM2 trên 3–8 mẫu có GPU, lưu model revision và đầu ra thô. Định nghĩa cùng giao diện để nối model API sau. | |
| B05 | Benchmark | Adapter dataset và nhập dữ liệu | Chuẩn hóa MMHal trước, rồi POPE và HallusionBench. Giữ mã mẫu, metadata riêng và chỉ cấp đáp án tham chiếu cho bước đánh giá. | |
| B06 | Benchmark | Evaluator và kiểm chứng điểm | Tái tính POPE, HallusionBench theo giao thức của lượt chạy cũ. Với MMHal, nhập lại điểm nguồn và kiểm tra 96 câu, tổng 315 và 34 câu dưới 3 cho SmolVLM2. | |
| D01 | Detect | Frontend tra cứu và giải thích từng ca | Hiển thị ảnh, câu hỏi, câu trả lời, chi tiết bị gắn cờ, bằng chứng và trạng thái chưa kết luận. Khởi động bằng fixture chung mà chưa cần B02. | |
| D02 | Detect | Chuẩn bị tập đối chiếu ảnh | Chọn ca đúng, ca lỗi tiền đề và ca chưa rõ từ các lượt đã lưu. Ghi lý do và tách mẫu chỉnh prompt với mẫu đánh giá theo ảnh hoặc nhóm. | |
| D03 | Detect | Detector tiền đề sai | Đọc ảnh và câu trả lời đã có. Xuất khẳng định, kết luận và bằng chứng theo schema. Có demo với một ca lỗi, một ca đúng và một ca chưa rõ. | |
| D04 | Detect | Nối detector vào worker | Chạy detector với đầu ra đã có. Nếu thiếu đầu ra, khai báo phụ thuộc vào job suy luận đúng các mẫu được chọn. Ban đầu kiểm tra với bundle giả. | |
| D05 | Detect | Đánh giá detector và thí nghiệm | Báo số ca bắt đúng, bỏ sót, báo nhầm và chưa rõ trên tập đã review. Lưu bảng theo mã mẫu và dựng ví dụ để cả nhóm đối chiếu. | |

## Bắt đầu song song

1. Mỗi người chạy demo theo [README](../README.md), sau đó mở issue theo mã việc. Hai nhóm chọn một đầu mối tích hợp trong số người đã nhận việc.
2. B01 và D01 dùng fixture để dựng giao diện. B02, B03, B04 và D04 thống nhất schema job và thử bằng adapter giả. B05, B06, D02 và D05 dùng xuất liệu lịch sử trong môi trường nhóm. D03 thử trên các mẫu phát triển do D02 bàn giao, hoặc fixture khi chưa có dữ liệu ảnh thật.
3. Mốc đầu tiên là hiển thị một lượt giả lập trên web và xuất được báo cáo kiểm thử detector từ dữ liệu riêng của nhóm. Mốc tiếp theo chạy thật vài mẫu SmolVLM2 và kiểm tra cùng các mẫu đó qua detector.

Theo dõi việc ở GitHub Issues theo trạng thái Cần làm, Đang làm, Chờ review và Đã nghiệm thu. Khi nhóm khác bị chặn, ghi rõ đầu vào nào đang thiếu và dùng fixture giả để phát triển dựa trên hợp đồng đã thống nhất. Cuối mỗi mốc, demo thao tác và chia sẻ cách kiểm tra kết quả.
