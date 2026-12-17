# D03 và D04 — Phát hiện theo nhiệm vụ từng câu hỏi

## Dùng trên web

1. Chạy [pilot SmolVLM2 × MMHal](../docs/B03_RUNNER.md#chạy-smolvlm2--mmhal-từ-web) hoặc chọn một lượt đã lưu.
2. Trong **Detect ảo giác**, chọn mô hình, dataset và lượt chạy. Nhập số mẫu cần kiểm tra, chọn toàn bộ mẫu còn lại hoặc kiểm tra riêng mẫu đang xem. Với lượt lớn, web xử lý và lưu từng lô tối đa 100 mẫu.
3. Xem mục **Tổng hợp phát hiện** và mở một mẫu bị đánh dấu mâu thuẫn để xem ảnh gốc, câu trả lời, tham chiếu và thẻ bằng chứng. Dùng bộ lọc **Chưa kết luận** để rà soát ca chưa đủ căn cứ.
4. Với mẫu có lỗi suy luận, nút **Suy luận lại và kiểm tra mẫu này** chỉ thử lại mã mẫu được chọn. D04 chờ job B03 rồi mới chạy detector.

## Tự chọn phép kiểm

1. Bộ phân loại trong [shared/tasks.mjs](../shared/tasks.mjs) chuẩn hóa câu hỏi, nhận dạng từ khóa tiếng Anh và một số mẫu tiếng Việt. Không dùng tên dataset hay tên model để chọn detector.
2. Kiểm tra cấu trúc nhãn, danh sách lựa chọn và mã nhóm. Câu nhị phân và trắc nghiệm dùng [phép đối chiếu](../apps/api/src/protocol-detect.js) tại API. Chỉ các câu mở được chuyển tới [worker thị giác](tasks.py). Một lô có thể đi cả hai đường.
3. Trang Detect hiển thị nhiệm vụ, nhóm mẫu có cảnh báo và bằng chứng. Một mẫu có thể thuộc nhiều nhóm. Không cộng số mẫu của các nhóm để tính tổng. Kết luận mẫu ưu tiên mâu thuẫn, sau đó chưa rõ, sau cùng có hỗ trợ.
4. Kết quả dựa trên nhãn phụ thuộc chất lượng nhãn. Trùng nhãn không kiểm chứng mọi chi tiết trong diễn giải. Kết quả dựa trên đọc ảnh có thể bị ảnh hưởng bởi lỗi của model đọc ảnh.

| Nhiệm vụ | Cách kiểm tra | Giới hạn |
| --- | --- | --- |
| Tồn tại vật thể | Với câu hỏi khẳng định sự hiện diện, Yes khi nhãn No là nghi thêm vật, No khi nhãn Yes là bỏ sót. Tham khảo [POPE](https://aclanthology.org/2023.emnlp-main.20/). | Câu phủ định, đếm, màu và quan hệ cần được phân biệt. |
| Thuộc tính | Kiểm tra màu, một số hình dạng, chất liệu và thuộc tính đơn giản. | Ưu tiên một giá trị tách được. |
| Số lượng | Đọc lại số lượng, chuẩn hóa số và một số từ chỉ số tiếng Anh. | Giữ chưa rõ khi ảnh và nhãn bất đồng. |
| Không gian | Đối chiếu vị trí hoặc quan hệ được hỏi. | Chỉ hỗ trợ một số cách diễn đạt. |
| Chữ trong ảnh | Yêu cầu model đọc nguyên văn, chuẩn hóa hoa thường và khoảng trắng. | Cần đáp án ngắn, giữ số 0 đầu và dấu câu. |
| Nhất quán | Tìm mẫu cùng nhóm, khác hình, nhãn đối lập nhưng giữ nguyên câu trả lời. Tham khảo [HallusionBench](https://tianyi-lab.github.io/HallusionBench/). | Cần ID nhóm chính xác. Không tự suy ra quan hệ từ thứ tự mẫu. |
| Mô tả mở | Tách tối đa bốn khẳng định đếm, tồn tại, vị trí và ba khẳng định màu theo mẫu câu tiếng Anh. Tham khảo [FaithScore](https://aclanthology.org/2024.findings-emnlp.290/). | Chỉ kiểm tra phần tách được. Thiếu tham chiếu thì chưa kết luận. |
| Yes/No và trắc nghiệm | So nhãn hoặc chữ cái. | Sai đáp án chưa đủ bằng chứng quy thành ảo giác. |

## Ánh xạ nguồn Hub mới

- Chọn **Chỉ suy luận** với cột ảnh và câu hỏi. Có thể chọn tham chiếu văn bản để kiểm chứng. Với trắc nghiệm cần thêm danh sách 2–10 chuỗi lựa chọn và tham chiếu A–J tương ứng. Câu hỏi chỉ nên chứa đề bài vì worker sẽ ghép các lựa chọn.
- Với **Có / Không**, có thể chọn đồng thời cột mã nhóm và mã hình (chuỗi hoặc số nguyên). Mỗi nhóm phải chỉ gồm các biến thể của cùng một câu hỏi. Không dùng mã hình làm mã nhóm.
- Các cột bổ sung áp dụng cho lượt chạy mới. Lượt cũ chỉ sử dụng thông tin đã lưu. Việc đọc nguồn, adapter model, loại ảnh và giao thức chấm benchmark vẫn phải tương thích với web.
- Các phép kiểm là quy tắc thử nghiệm của dự án. Đánh giá trên tập nhãn độc lập trước khi công bố hiệu quả. Dữ liệu kiểm thử mô phỏng không đo độ chính xác thị giác.

## Kiểm tra câu trả lời mở

D03 đưa ảnh gốc và câu hỏi vào một lần đọc mới bằng SmolVLM2 với prompt yêu cầu trả lời ngắn. Prompt kiểm chứng không chứa câu trả lời cũ, tham chiếu hoặc điểm B06. D03 thử trích một chi tiết đơn trị về màu, vị trí trái/phải, số lượng, có/không hoặc người xuất hiện. Nếu kết quả đọc ảnh cùng với tham chiếu xác nhận một giá trị, D03 so giá trị đó với câu trả lời đã lưu. Các tình huống không thể trích rõ một giá trị hoặc các nguồn đối chiếu mâu thuẫn được ghi là `uncertain`.

Phiên bản v2 còn trích phần trả lời trực tiếp khỏi diễn giải dài và kiểm tra thêm thứ tự màu, trong nhà/ngoài trời, vật chứa rỗng và quan hệ trước/sau. Khi hai đáp án gán màu tay cầm khác nhau cho cùng vật, D03 hỏi riêng màu tay cầm trên ảnh. Với số lượng, mâu thuẫn liên quan đến vật chỉ xuất hiện một phần trong khung được giữ ở trạng thái chưa kết luận.

Kết luận áp dụng cho chi tiết được nêu trong thẻ. SmolVLM2 có thể đồng thời là model đã sinh đáp án và model đọc ảnh ở lần kiểm chứng, nên mức độ chính xác của detector cần được đo riêng. Điểm B06 và findings Detect dùng hai quy trình độc lập.

D04 giữ các tệp cũ `d04-detection.json` và `d04-protocol-v1.json` riêng và không trộn với kết quả mới. D04 đối chiếu fingerprint của mẫu để sử dụng đúng ảnh gốc. Mỗi job lưu các findings và lỗi kỹ thuật trong `d04-tasks-v1.json` dưới thư mục hiện vật của lượt chạy. Khi tải kết quả, API đối chiếu chữ ký từng mẫu trước khi hiển thị. Bundle suy luận và tệp kết quả B06 giữ nội dung gốc.

`d03.detector` là baseline văn bản phục vụ fixture. `d03.visual` là phiên bản thị giác v1 dùng làm mốc D05. Luồng web sử dụng `apps/api/src/protocol-detect.js` hoặc `d03.claims` qua `worker.detect_mmhal`.

## Phiên bản trước — đối chiếu hồi cứu ngày 14/12/2026

- POPE, Qwen3-VL-4B-Instruct, 900 câu đã lưu. API trả 801 khớp nhãn, 12 FP và 87 FN. Đây là kiểm tra tính nhất quán với nhãn POPE.
- HallusionBench, 34 câu × 3 mô hình từ pilot cũ. Nối theo model_key và sample_id với 38 ca sai đã review. Trong 25 cảnh báo có 8 confirmed, 8 undetermined, 6 not_established và 3 not_attributable. Quy tắc bắt được 8/16 ca confirmed. Chưa có nhãn chắc chắn cho mọi cảnh báo để tính precision đáng tin cậy. Mẫu nhỏ, không phải tập kiểm định độc lập.
- Hai mẫu MMHal thật chỉ dùng để kiểm tra đường đi của dữ liệu qua API và worker. Cần đánh giá lại trên tập có nhãn độc lập trước khi báo cáo độ chính xác. D05 v1/v2 vẫn là số liệu lịch sử.

## Kiểm tra

```powershell
npm test
python -m unittest discover -s worker/tests -v
python -m unittest d03.test_tasks d03.test_claims d03.test_detector worker.test_d04 -v
```
