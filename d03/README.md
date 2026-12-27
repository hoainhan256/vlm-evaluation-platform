# D03 và D04 — Phát hiện theo nhiệm vụ từng câu hỏi

## Dùng trên web

1. Chạy [pilot SmolVLM2 × MMHal](../docs/B03_RUNNER.md#chạy-smolvlm2--mmhal-từ-web) hoặc chọn một lượt đã lưu.
2. Trong **Detect ảo giác**, chọn mô hình, dataset và lượt chạy. Nhập số mẫu cần kiểm tra, chọn toàn bộ mẫu còn lại hoặc kiểm tra riêng mẫu đang xem. Với lượt lớn, web xử lý và lưu từng lô tối đa 100 mẫu.
3. Xem mục **Tổng hợp phát hiện** và mở một mẫu bị đánh dấu mâu thuẫn để xem ảnh gốc, câu trả lời, tham chiếu và thẻ bằng chứng. Dùng bộ lọc **Chưa kết luận** để rà soát ca chưa đủ căn cứ.
4. Với mẫu có lỗi suy luận, nút **Suy luận lại và kiểm tra mẫu này** chỉ thử lại mã mẫu được chọn. D04 chờ job B03 rồi mới chạy detector.

## MMHal riêng cho lượt local và Shengcao1006/MMHal-Bench

### Tri-Jury v1 (Mặc định) · Gemma-4 Local · API Judge (Beeknoee / OpenAI-compatible)

Worker (`worker/detect_mmhal.py`) và giao diện Web (`MMHalDetect.jsx`) hỗ trợ 3 chế độ kiểm chứng MMHal độc lập với điểm benchmark và đáp án chuẩn, mỗi chế độ lưu file sidecar riêng để không lẫn cache:

1. **`tri-jury` (`mmhal-tri-jury-v1`, mặc định — `d04-mmhal-tri-jury-v1.json`):** Hội đồng 3 họ mô hình độc lập đoản mạch (`d03/mmhal_jury.py`): Giám khảo 1 `d03/mmhal_v10.py` (`Qwen3-VL-4B` + `SmolVLM2` + DINO) + Giám khảo 2 `d03/mmhal_atom.py` (`InternVL3.5-8B` + DINO), chỉ gọi Giám khảo 3 `d03/mmhal_gemma4.py` (`Gemma-4-12B-IT` 560-HD Thinking + DINO) khi 1 và 2 bất đồng (`~30%` mẫu). Đỉnh VRAM `<= 7.1 GiB` trên GPU 8 GB.
   - Đánh giá niêm phong trên 192 mẫu `Qwen3 + Phi4` (review GPT-6): **Recall 80.0% (40/50)**, FP 11/115, Precision 78.4%, F1 79.2%, khớp chi tiết 40/40 (100%), bounding box 36/40 (90%).
   - Đối chiếu trên 164 mẫu đồng thuận 2 người độc lập (`κ = 0.7524`): **Recall 64.9% (48/74)**, FP 7/90, **Precision 87.3%**, **F1 74.4%**, `κ = 0.584`.
   - Chuyển giao ngoài họ `SmolVLM2` (96 mẫu): **Recall 91.2% (31/34)**, **Precision 93.9% (2/37 FP)**, **F1 92.5%**, bounding box 31/31 (100%), `0 OOM / 0 TechErr`.
2. **`gemma4-local` (`mmhal-gemma4-vg-v1` — `d04-mmhal-gemma4-local-v1.json`):** Chạy trực tiếp `Gemma-4-12B-IT` 560-HD cục bộ + DINO (`d03/mmhal_gemma4.py`, 1 model duy nhất, `<= 6.6 GiB` VRAM).
3. **`api-judge` (`mmhal-api-judge-v1` — `d04-mmhal-api-judge-v1.json`):** Gọi API tương thích OpenAI (`d03/mmhal_api.py`), tích hợp sẵn cấu hình **Beeknoee miễn phí** (`https://platform.beeknoee.com/v1`, mặc định `bee-tok/deepseek-v4.1-flash-1214`). Đặt `BEEKNOEE_API_KEY` hoặc `MMHAL_API_KEY` trong `.env` (hoặc nhập tạm thời trên giao diện; không lưu vào DB, sidecar hay Git). Ở chế độ đọc ảnh `auto`, hệ thống ưu tiên Vision API trực tiếp và tự động chuyển sang cơ chế VLM cục bộ đọc ảnh mù + API phân tích nếu model API chỉ hỗ trợ văn bản.

### V10 · kiểm chứng từng chi tiết trên ảnh (được giữ nguyên làm Giám khảo 1)

Worker dùng mmhal_v10.verify cho lượt MMHal mới, lưu d04-mmhal-visual-v10.json
riêng. V10 gọi v9, v8 và v6. V7 chỉ là thí nghiệm đối chứng. Mô hình nhận câu hỏi,
ảnh và câu trả lời, không đọc review. V8 kiểm tra một số mệnh đề tiếng Anh về
tồn tại, số lượng và thuộc tính. V9 đối chiếu hai mức cắt cho chữ hoặc màu và
hạ cảnh báo đếm thiếu khi quan sát ban đầu bất đồng. V10 đối chiếu vùng đầu
hoặc số áo với vùng người và loại các liên kết nhập nhằng. Các ngưỡng hình học
là quy tắc thử nghiệm. Hai góc nhìn dùng chung mô hình, có thể cùng sai.

Thử lại các bước bổ sung trên kết quả v6 đã khóa của 192 câu, 96 ảnh chung.
Trong 165 câu có review GPT-6 rõ, v10 trùng 29/50 ca ảo giác, 3 báo nhầm,
6 bỏ sót có kết luận, 39 thiếu bằng chứng (15 dương, 24 âm), 88 âm đúng.
Chỉ 27/29 khớp ít nhất một chi tiết khi rà văn bản. Các ảnh đều đã dùng trong
dự án. Đây là đánh giá hồi cứu, chưa đủ xác nhận khả năng tổng quát.
Không tính thiếu bằng chứng là âm đúng. Điểm benchmark và kết quả detector
là hai phép đo riêng.

### V6 · kiểm tra phạm vi và chi tiết bổ sung

V6 dùng kết quả kiểm tra vùng ảnh của v5, phân biệt số lượng toàn ảnh với số lượng
trong từng nhóm, xử lý câu trả lời ngắn như `0` và dùng SmolVLM2 để đọc lại ảnh
cho một số chi tiết cần xác minh. Kết quả lưu riêng trong `d04-mmhal-visual-v6.json`.
Kiểm tra cờ `partial` khi có bước không hoàn tất. Thiếu bằng chứng cần được thống kê
riêng. Một chi tiết được hỗ trợ không đảm bảo mọi chi tiết trong câu đều đúng.

So sánh hồi cứu trên 192 câu Qwen3 và Phi-4 cùng 96 ảnh MMHal, lấy review GPT-6 cũ
làm mốc sau khi chạy. Có 165 câu đủ nhãn. Từ v5 sang v6, số báo nhầm giảm từ 15
xuống 3, số bắt đúng giảm từ 26 xuống 25 và số thiếu bằng chứng tăng từ 25 lên 42.
Trên 57 ảnh ngoài nhóm phát triển, Qwen3 giảm từ 5 xuống 3 ca bắt đúng, Phi-4 giữ
12 ca. Tập này từng được sử dụng trong dự án nên cần kiểm định độc lập.

### V5 · đối chiếu từng vùng ảnh

Worker dùng kết quả đọc ảnh v4, sau đó tự chọn phép kiểm từ câu hỏi và câu trả lời tiếng Anh.
Không cấp đáp án chuẩn, điểm chấm hay review cho mô hình. Các lượt v5 tạo tệp
`d04-mmhal-visual-v5.json` riêng. Không ghi đè v4. Lần đầu cần tải thêm Grounding DINO Tiny
(revision trong mmhal_models.py). DINO chạy trên CPU. Nút Detect vẫn dùng cùng quy trình.

- Đếm vật thể bằng các hộp DINO sau NMS ở ngưỡng 0,50 và yêu cầu Qwen đếm riêng trên ảnh.
  Chỉ ghi nhận phép đếm khi hai số khớp. Có thể cùng bỏ sót vật bị che hay đếm hộp trùng.
- Với phủ định số lượng dạng no + danh từ số nhiều, kiểm tra tối đa bốn vùng từ 0,28
  với hai mức mở rộng. Không tìm được hộp không chứng minh vật vắng mặt.
- Với hai vật có đáy lệch tối đa 2,5% chiều cao ảnh và đỉnh lệch ít nhất 4%,
  so mép trên để kiểm tra chiều cao biểu kiến. Không suy ra chiều cao vật lý.
- Với một số câu về vật đang cầm, gắn trên tường và mật độ chỗ ngồi, đối chiếu
  hai khung hình với thứ tự lựa chọn đảo ngược. Cả hai dùng cùng một Qwen,
  nên không coi là hai giám khảo độc lập. Nếu bước v4 lỗi định dạng, chỉ giữ
  bằng chứng kiểm tra được và ghi partial. Không tìm được bằng chứng thì báo lỗi kỹ thuật.

Mở mã mẫu để xem vùng, câu gốc, căn cứ và nhận xét ban đầu. Khung đỏ biểu thị
mâu thuẫn dự đoán. Cảnh báo từ VLM chưa có vùng đối chiếu hiển thị riêng.
Khi thiếu ảnh về thời tiết hoặc mô hình từ chối trả lời, giữ trạng thái riêng
để không biến thiếu bằng chứng thành lỗi đã xác nhận. Quy tắc định tuyến chỉ phủ
một số cách diễn đạt. Cần đối chiếu trên ảnh mới và nhãn độc lập trước khi công bố.

### V4 · kiểm chứng tự động trên ảnh (lịch sử)

Dùng Python của worker, cài PyTorch và chạy `python -m pip install -r worker/requirements-smolvlm2.txt`.
Lần đầu cần tải Qwen3-VL-4B-Instruct ở revision ghi trong `mmhal_v4.py` vào
`VLM_HF_CACHE_DIR`. Worker chạy cục bộ kể cả với lượt benchmark từ Kaggle.
Trên CUDA hỗ trợ BF16, worker nạp NF4 qua bitsandbytes. CPU dùng FP32, cần trên
16 GB RAM cho mô hình và bộ nhớ làm việc. Web lưu theo lô tối đa 8 mẫu MMHal
trong `d04-mmhal-visual-v4.json`. V10 hiện là mặc định khi chạy mới.

1. Đọc ảnh và câu hỏi trước khi xem câu trả lời. Giữ quan sát ban đầu để đối chiếu.
2. Đối chiếu từng trích đoạn với ảnh, gồm phủ định và chi tiết phụ. Câu hỏi về
   số lượng yêu cầu vị trí, quan hệ cần đối chiếu hai đối tượng, chữ cần chép lại.
   Đây là chỉ dẫn cho cùng một VLM, chưa có OCR hay bộ đếm độc lập.
3. Chấm riêng câu trả lời trực tiếp bằng ảnh và câu hỏi. Không gửi các câu phụ
   vào lượt này. Lưu kết quả vào audit của sidecar, hiển thị qua metadata.mmhal_audit.
   Không đọc điểm, nhãn, đáp án tham chiếu hay image_content để ra quyết định.
4. Khi định dạng tách ý sai, thử lại một lần và tách riêng ý chính bằng văn bản.
   Với danh sách khẳng định sai định dạng ở lượt thử lại, worker có thể chia
   theo câu. Nếu có cụm trong dấu ngoặc kép, đọc chữ trên ảnh bằng cùng VLM
   mà không cấp câu trả lời. So khớp từ không phân biệt hoa thường, đánh dấu
   gần khớp từ 0,75 để kiểm tra thêm. Ngưỡng thử nghiệm chưa hiệu chuẩn.
   Chỉ giữ trích dẫn tìm thấy trong đầu ra. Thiếu căn cứ → chưa kết luận.
   Lỗi kỹ thuật lưu riêng. Lỗi ý chính không tự tạo cờ ảo giác.
5. Mở **Tổng hợp phát hiện** để xem theo ý chính rồi theo bằng chứng ảnh.
   Một khẳng định mâu thuẫn đủ tạo cảnh báo dù ý chính đúng. Nếu chỉ thấy bằng
   chứng hỗ trợ, vẫn có thể còn chi tiết bị bỏ sót. Mở mã mẫu để xem lý do.

Các nhận định chỉ là dự đoán. Trích đoạn có thể mất ngữ cảnh. Mô hình kiểm tra
cũng có thể đọc ảnh sai, nhất là khi kiểm tra đầu ra của chính Qwen3-VL.
Đánh giá trên ảnh mới với hai người gán nhãn độc lập cho ý chính và từng chi tiết
trước khi công bố độ chính xác. Tách kết quả theo mô hình và loại khẳng định.

### Các phiên bản thử nghiệm v1 và v2

Qwen2.5 1.5B đọc câu hỏi và câu trả lời tiếng Anh để tách khẳng định, giữ trích đoạn
và xử lý một số dạng phủ định. Grounding DINO tiny tìm vùng và loại vùng chồng lấn.
Bằng chứng ghi số vùng vượt 0,20 / 0,35 / 0,50 trên cùng đầu ra, tọa độ pixel
[x1,y1,x2,y2] và điểm SigLIP. Điều kiện thử nghiệm là DINO ≥ 0,35 và SigLIP ≥ 0,50.
Các điểm này chưa hiệu chuẩn. Không thấy vùng không chứng minh vật thể vắng mặt.
Phép kiểm có thể báo mâu thuẫn khi phủ định một vật có bằng chứng, đếm ít hơn
số vùng, sai màu, sai vị trí hoặc phủ định hành động có bằng chứng mạnh.
Khẳng định về OCR, danh tính, nguyên nhân và quan hệ phức tạp có thể chưa kết luận.
Tách câu có thể bỏ sót chi tiết. Một vùng có thể bao cả vật thay vì bộ phận cần kiểm tra.

Phiên bản v2 bổ sung ba phép kiểm cho mẫu tiếng Anh có cấu trúc phù hợp.

- Màu nắp (cap/lid) cần một vùng con riêng, DINO ≥ 0,35, SigLIP màu cao nhất ≥ 0,70 và hơn màu kế tiếp ≥ 0,20.
- Phủ định người ngồi chỉ được hỗ trợ nếu DINO không thấy người ở ngưỡng 0,20 và mỗi vùng ghế đủ rõ. Trên cả vùng gốc lẫn vùng mở rộng 35%, SigLIP phải cho điểm ghế trống ≥ 0,70 và có người ≤ 0,30.
- Với câu mô tả một trong hai vật đỡ có vật chứa và vật bên trong, dùng DINO cho cả ba thành phần. Điểm SigLIP của quan hệ chứa phải ≥ 0,50 và đáy vật chứa phải gần mặt của một trong hai vật đỡ tách biệt.

### Detector MMHal v3

V3 dùng quy tắc cho câu trả lời ngắn về số lượng, màu, kích thước biểu kiến và bối cảnh.
Với câu tự do, Qwen trích xuất thông tin. Bộ chuẩn hóa chỉ đọc mảng JSON đầu tiên,
quy đổi nhãn đồng nghĩa và loại một số cụm chỉ ảnh không mang nội dung.
Các phép kiểm cũ vẫn được dùng cho các khẳng định phù hợp.

- Khi đếm, dùng truy vấn số ít và số nhiều nếu khác nhau, gộp vùng khớp nhau và loại vùng bao nhiều vật.
  Vùng cần DINO ≥ 0,35 và SigLIP ≥ 0,50. Nếu cả hai truy vấn tìm cùng vùng và DINO ≥ 0,50,
  v3 cũng nhận vùng có SigLIP ≥ 0,05. Nếu số vùng ổn định thấp hơn số nêu trong câu,
  cần ít nhất hai vùng và đối chiếu từng vùng với ảnh lật ngang theo IoU > 0,50 trước khi cảnh báo.
  Hai lần đếm vẫn có thể bỏ sót cùng vật thể.
- Với màu, chất liệu và bối cảnh, hai cách diễn đạt phải cùng chọn một giá trị có điểm
  ít nhất 0,10 và gấp đôi ứng viên kế tiếp. Riêng màu, nếu không xác nhận được vùng,
  có thể thử so sánh trên một vùng DINO duy nhất đạt 0,65. Điểm SigLIP không phải xác suất đúng.
- So sánh kích thước dùng hai vùng tách biệt và tỉ số ít nhất 1,35. Góc chụp có thể làm sai lệch.
- Thứ tự kết luận toàn câu là mâu thuẫn, chưa kết luận, hỗ trợ. Lỗi kỹ thuật tách riêng.
  Nhãn đánh giá, điểm benchmark và image_content không phải đầu vào của bộ kiểm chứng.

Kết quả lịch sử của v3 lưu ở `d04-mmhal-grounded-v3.json` cạnh run-bundle.json.
Khi kiểm định lại, khóa split theo ảnh trước khi chỉnh mã và dùng cùng danh sách cho mọi phiên bản.
Giữ nguyên split của đợt đã khóa khi điền phiếu review. Lệnh export bên dưới tạo split mặc định
cho một đợt mới, không tự nhập split từ một đợt kiểm định khác.

### Đối chiếu độc lập

Tạo hai bản phiếu độc lập từ cùng các thư mục lượt chạy, giữ ngoài Git.
Ví dụ với bốn lượt có đủ 96 câu mỗi lượt, thay run1…run4 bằng đường dẫn thật.

```powershell
python -m d03.mmhal_review export .cache/review.csv run1 run2 run3 run4
python -m d03.mmhal_review score .cache/review.csv run1 run2 run3 run4
```

Hai người đọc ảnh gốc và câu trả lời, không xem điểm hay kết quả detector. Điền reviewer_a
và reviewer_b bằng yes (có ảo giác), no hoặc uncertain, phân xử vào adjudicated,
ghi loại và bằng chứng ở types và evidence. Giữ cùng ảnh cùng split qua mọi mô hình.
Dùng cùng nguồn ảnh và quy ước ID. Chuyển các ảnh đã xem khi phát triển sang dev ở mọi lượt,
bao gồm mmhal-000 đến 003. Khóa nhãn và split trước khi đánh giá. Dùng thư mục lượt chạy
nguyên vẹn với kết quả mới đủ mẫu. Báo cáo theo câu gồm Cohen’s kappa, TP/TN/FP/FN,
chưa rõ, lỗi kỹ thuật, precision, recall trên toàn bộ ca dương kể cả bỏ ngỏ và coverage.
Nhãn chưa phân xử được tách riêng. Giá trị null biểu thị mẫu số bằng 0.
Không coi kết quả chạy thử là kiểm định độc lập.

## Tự chọn phép kiểm cho các bộ khác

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

## Chẩn đoán độc lập MMHal

Các lệnh sau chạy ngoại tuyến với dữ liệu nội bộ. Không thay đổi API, detector v3 hay bundle.
Dùng Python của worker, tại gốc repo. Biến $exp là thư mục thí nghiệm chứa split.json
và dev-check.jsonl. $run chứa run-bundle.json và d04-mmhal-grounded-v3.json.
$images là thư mục ảnh gốc. $review là review_288_cases.csv. $audit là thư mục mới chứa
boxes.csv và targets.csv. Không thêm ảnh, nhãn hay kết quả riêng vào Git.

```powershell
python -m d03.mmhal_audit "$run/run-bundle.json" "$exp/split.json" $images "$audit/boxes.csv" "$audit/probes.jsonl"
python -m d03.mmhal_audit_regions "$run/run-bundle.json" "$exp/split.json" $images "$audit/probes.jsonl" "$audit/filtered.jsonl"
python -m d03.mmhal_audit_report $exp $run $review $audit
python -m unittest d03.test_mmhal_audit
```

- split.json chứa SHA-256 của bundle và review ở khóa bundle, review. Mỗi phần tử rows có
  id, split (dev/test), image (SHA-256 ảnh). dev-check.jsonl có id, findings theo cùng schema D03.
- Đợt kiểm tra này lấy 3 ảnh đầu tiên khi sắp xếp tăng dần theo SHA-256 ảnh trong mỗi cặp (split, category).
- boxes.csv có id dạng số, object, negative, x1, y1, x2, y2. Đánh dấu một vật nhìn thấy trên
  ảnh quy đổi về 250 × 200 và một vật đối chứng không thấy trong ảnh. Không mặc định nhãn
  thiếu trong image_content là vật vắng mặt. targets.csv có id, object, kind, value.
  Ghi một khẳng định mục tiêu theo câu hỏi và câu trả lời. Để trống ba trường sau nếu từ chối.
- Baseline lấy từ vựng từ image_content của dev. Tìm cụm danh từ khớp nguyên từ trong
  câu trả lời sau chuẩn hóa số nhiều, bỏ mệnh đề có một số từ phủ định. Cảnh báo nếu
  một cụm không có trong nhãn của ảnh. Không khớp cụm nào thì bỏ ngỏ. Các nhãn có thể
  thiếu, đồng nghĩa hoặc ở mức khái quát khác. Chỉ đo sàng lọc theo mẫu. Không dùng
  quy tắc này để khẳng định một chi tiết sai. Không dùng đáp án hay điểm chuẩn để detect.
- Đo trích xuất bằng khớp bộ ba mục tiêu sau chuẩn hóa. Đây là độ bao phủ mục tiêu gộp
  trích xuất và chuẩn hóa, không đo toàn bộ các khẳng định hoặc tương đương ngữ nghĩa.
- Đo định vị bằng tỷ lệ truy vấn dương có ít nhất một vùng IoU ≥ 0,50 với vùng đánh dấu.
  Báo nhầm là truy vấn âm trả về ít nhất một vùng. Không tính mAP khi chỉ đánh dấu một vật.
  SigLIP dùng đúng vùng đánh dấu và hai truy vấn. Cascade là DINO rồi SigLIP với một
  cách diễn đạt. filtered.jsonl đo riêng hàm regions của v3 trên cùng tên đối chứng.
  Các phép thử vùng không đo được độ chính xác của khẳng định về đếm, màu hoặc quan hệ.
- cases.csv và summary.json đối chiếu theo câu. UP/UN là chưa kết luận trên ca có/không
  có ảo giác. EX là nhãn thiếu hoặc chưa rõ. ERR là lỗi kỹ thuật. Recall = TP/(TP+FN+UP).
  Precision = TP/(TP+FP). Mẫu số 0 được ghi null. thresholds.csv chỉ khảo sát ngưỡng.
  Không chọn ngưỡng trên test rồi dùng chính test để công bố kết quả.
