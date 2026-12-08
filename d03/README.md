# D03 và D04 — Kiểm tra câu trả lời theo ảnh

## Dùng trên web

1. Chạy [pilot SmolVLM2 × MMHal](../docs/B03_RUNNER.md#chạy-smolvlm2--mmhal-từ-web) hoặc chọn một lượt đã lưu.
2. Trong **Theo dõi**, chọn **Mở ảnh và kiểm tra từng mẫu**. Chọn **Kiểm tra các mẫu đã có đầu ra** để dùng lại câu trả lời từ lượt đó. Có thể kiểm tra riêng mẫu đang xem.
3. Xem ảnh gốc, câu trả lời, tham chiếu và thẻ bằng chứng. Lọc **Mâu thuẫn** để tìm chi tiết trái với ảnh, hoặc **Chưa kết luận** để rà soát ca chưa đủ căn cứ.
4. Với mẫu có lỗi suy luận, nút **Suy luận lại và kiểm tra mẫu này** chỉ thử lại mã mẫu được chọn. D04 chờ job B03 rồi mới chạy detector.

## Cách kiểm tra

D03 đưa ảnh gốc và câu hỏi vào một lần đọc mới bằng SmolVLM2 với prompt yêu cầu trả lời ngắn. Prompt kiểm chứng không chứa câu trả lời cũ, tham chiếu hoặc điểm B06. D03 thử trích một chi tiết đơn trị về màu, vị trí trái/phải, số lượng, có/không hoặc người xuất hiện. Nếu kết quả đọc ảnh cùng với tham chiếu xác nhận một giá trị, D03 so giá trị đó với câu trả lời đã lưu. Các tình huống không thể trích rõ một giá trị hoặc các nguồn đối chiếu mâu thuẫn được ghi là `uncertain`.

Phiên bản v2 còn trích phần trả lời trực tiếp khỏi diễn giải dài và kiểm tra thêm thứ tự màu, trong nhà/ngoài trời, vật chứa rỗng và quan hệ trước/sau. Khi hai đáp án gán màu tay cầm khác nhau cho cùng vật, D03 hỏi riêng màu tay cầm trên ảnh. Với số lượng, mâu thuẫn liên quan đến vật chỉ xuất hiện một phần trong khung được giữ ở trạng thái chưa kết luận.

Kết luận áp dụng cho chi tiết được nêu trong thẻ. SmolVLM2 là model đã sinh đáp án và cũng là model đọc ảnh ở lần kiểm chứng, nên mức độ chính xác của detector cần được đo riêng. Điểm B06 và findings Detect dùng hai quy trình độc lập.

D04 đối chiếu fingerprint của mẫu để sử dụng đúng ảnh gốc. Mỗi job lưu các findings và lỗi kỹ thuật trong `d04-detection.json` dưới thư mục hiện vật của lượt chạy. Khi tải kết quả, API đối chiếu chữ ký từng mẫu trước khi hiển thị. Bundle suy luận và tệp kết quả B06 giữ nội dung gốc.

`d03.detector` là baseline văn bản phục vụ fixture. `d03.visual` là phiên bản thị giác v1 dùng làm mốc D05. Luồng web sử dụng `d03.visual_v2` qua `worker.detect_mmhal`.

## Kiểm tra

```powershell
npm test
python -m unittest discover -s worker/tests -v
python -m unittest d03.test_detector worker.test_d04 -v
```
