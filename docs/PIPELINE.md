# Ý tưởng và pipeline hệ thống

Hệ thống dùng một luồng sinh đáp án cho hai chức năng. **Benchmark** chấm theo giao thức của dataset và tổng hợp chỉ số. **Detect** phân tích từng khẳng định trong câu trả lời để trả cờ và bằng chứng. Hai chức năng dùng được riêng và có thể nối tiếp nhau.

## Luồng benchmark

1. Người dùng chọn model, dataset, phiên bản và phạm vi mẫu. Node.js kiểm tra yêu cầu và tạo lượt chạy.
2. Python runner dùng dataset adapter để đọc mẫu. Nó truyền câu hỏi và ảnh vào model adapter, lưu nguyên văn từng đáp án và trạng thái theo mã mẫu.
3. Evaluator đọc đầu ra cùng tham chiếu. POPE dùng nhãn Yes/No và trả ma trận nhầm lẫn cùng các chỉ số. HallusionBench giữ nhóm theo câu và ảnh, đồng thời ghi rõ giao thức chấm được dùng. MMHal giữ thang 0–6 và tỷ lệ dưới 3. Nhập điểm judge đã lưu là chế độ riêng để tái tổng hợp kết quả nguồn.
4. Giao diện đọc kết quả và hiển thị phạm vi, số câu hoàn tất, số câu được chấm và chỉ số đúng với evaluator.

## Luồng detect

1. Người dùng chọn một mẫu hoặc nhóm mẫu. Hệ thống tìm câu trả lời sẵn có bằng model và revision, phiên bản dữ liệu, mã mẫu, ảnh, prompt và cấu hình sinh.
2. Nếu thiếu đầu ra, tạo job suy luận cho đúng các mẫu còn thiếu. Khi đã có đáp án, chạy detector được chọn mà không cần chấm benchmark.
3. Detector lưu chi tiết được kiểm tra, kết luận và bằng chứng. Ví dụ ở mẫu demo, câu trả lời khẳng định lọ có nhãn. Khi hình cho thấy thân lọ trống, kết luận là `contradicted`. Dùng `uncertain` nếu hình không đủ rõ.
4. Giao diện hiển thị ảnh, câu hỏi, đáp án và nhận xét theo cùng mã mẫu. Đánh giá chất lượng detector là một lần thử riêng trên tập đã review gồm ca đúng, ca sai và ca chưa rõ.

Website có fixture để thử giao diện và [pilot SmolVLM2 × MMHal](B03_RUNNER.md#chạy-smolvlm2--mmhal-từ-web) để chạy suy luận từ web. B06 hỗ trợ [nhập điểm GPT-6](B06_EVALUATOR.md#chấm-mmhal-trên-web). D03/D04 chạy độc lập từ lượt MMHal đã có đáp án và hiển thị [ảnh gốc, lỗi và bằng chứng](../d03/README.md).

D05 dùng [tập đã review của D02](../d05/README.md#đánh-giá-mmhal-và-xem-trên-web), ghép dự đoán theo `record_uid` và hiển thị kết quả đánh giá detector ở một tab riêng.

## Điểm bàn giao theo mã việc

| Mã | Đầu vào có thể dùng ngay | Bàn giao chủ yếu |
|---|---|---|
| B01 | Fixture JSON và API đọc | Luồng giao diện tạo và theo dõi lượt chạy |
| B02 | API đọc, MongoDB và mô phỏng runner | API job và lưu trạng thái, thống nhất với B03 và D04 |
| B03 | Fixture và adapter giả | Runner điều phối và ghi kết quả từng mẫu |
| B04 | Giao diện adapter thống nhất với B03 | Adapter model, kiểm tra đầu tiên bằng SmolVLM2 |
| B05 | Hồ sơ dataset và nguồn được phép dùng | Mẫu chuẩn hóa và metadata theo dataset |
| B06 | Kết quả đã lưu và giao thức từng benchmark | Evaluator và số liệu đối chiếu nguồn |
| D01 | Fixture JSON và API đọc | Màn hình tra câu trả lời và bằng chứng |
| D02 | Hồ sơ chín tổ hợp trong môi trường nhóm | Các mẫu có nhãn đối chiếu và cách chia tập |
| D03 | Fixture và một số ca phát triển từ D02 | Detector tiền đề sai, trả kết quả theo schema |
| D04 | Bundle giả và đặc tả job | Nối detector, chỉ yêu cầu suy luận mẫu còn thiếu |
| D05 | Tập đối chiếu và đầu ra detector | Báo cáo ca bắt đúng, bỏ sót, báo nhầm và chưa rõ |

Xem [tiêu chí nghiệm thu đầy đủ](PHAN_CONG.md). Viết test hoặc dùng fixture ở ranh giới đầu vào và đầu ra để tiếp tục làm việc khi phần bên kia đang phát triển.

## Mẫu nhờ trợ lý AI hỗ trợ

> Tôi nhận việc B04 trong repo này. Đọc AGENTS.md, docs/PIPELINE.md, docs/PHAN_CONG.md và contracts/README.md. Kiểm tra mã đã có rồi triển khai phần thuộc B04. Dùng giao diện đã thống nhất với B03 hoặc adapter giả cho phần còn thiếu. Chạy kiểm tra liên quan và báo rõ phần nào đã chạy thật. Chỉ sửa các tệp cần cho đầu việc này.
