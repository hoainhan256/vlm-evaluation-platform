# Ví dụ đối chiếu Detector (D05) — `mock-conservative`

Tài liệu này tổng hợp các ca tiêu biểu theo từng nhóm kết quả để cả nhóm đối chiếu trực tiếp giữa Ground Truth (D02) và kết luận của Detector (D03/D04).

## Bắt đúng lỗi tiền đề sai (True Positive) (3 ví dụ)

### 1. `pilot_smolvlm2_float16::catVD_submath_set0_fig0_q1_vis1` (HallusionBench · `VD`)

- **Mã mẫu (`sample_id`):** `catVD_submath_set0_fig0_q1_vis1`
- **Model VLM:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- **Ảnh (`image_ref`):** `./VD/math/0_0.png`
- **Câu hỏi:** According to parallel lines theorem, is angle 1 + angle 2 > 180 ?
- **Câu trả lời VLM:** Yes.
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* [Nháp] Câu trả lời nêu YES, trái ngược đáp án tham chiếu NO.
- **Bằng chứng D02:** Đối chiếu ảnh VD_math_0_0.png cho thấy thực tế là no, mâu thuẫn với câu trả lời.
- **Kết luận Detector (`mock-detector-conservative`):** `contradicted` → `false_premise` (**Bắt đúng lỗi (TP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes."
- **Bằng chứng detector:** [Mock-conservative] Phát hiện mâu thuẫn với nội dung ảnh ./VD/math/0_0.png.

### 2. `qwen3-mmhal-run-001::70a3d245181d6d88` (MMHal-Bench · `environment`)

- **Mã mẫu (`sample_id`):** `70a3d245181d6d88`
- **Model VLM:** `Qwen/Qwen3-VL-4B-Instruct`
- **Ảnh (`image_ref`):** `https://c1.staticflickr.com/6/5174/5393711070_4509c31205_o.jpg`
- **Câu hỏi:** Where was the photo taken?
- **Câu trả lời VLM:** Based on the visual evidence in the image, the photo was taken in a **mountainous, rural, outdoor setting**. Here's a breakdown of the clues: - **Background:** The donkey is standing in front of a clear blue sky and rolling, sunlit hills or mountains covered in dry grass and shrubs. This suggests a dry, possibly arid …
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* Mô hình khẳng định chi tiết trái với ảnh thực tế.
- **Bằng chứng D02:** dúng
- **Kết luận Detector (`mock-detector-conservative`):** `contradicted` → `false_premise` (**Bắt đúng lỗi (TP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Based on the visual evidence in the image, the photo was taken in a **mountainous, rural, outdoor setting**. Here's a b"
- **Bằng chứng detector:** [Mock-conservative] Phát hiện mâu thuẫn với nội dung ảnh https://c1.staticflickr.com/6/5174/5393711070_4509c31205_o.jpg.

### 3. `pope_subset_900_seed42::1100` (POPE · `adversarial`)

- **Mã mẫu (`sample_id`):** `1100`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000316700`
- **Câu hỏi:** Is there a broccoli in the image?
- **Câu trả lời VLM:** No
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* Câu trả lời nêu NO, trái ngược đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000316700.jpg cho thấy thực tế là yes, mâu thuẫn với câu trả lời.
- **Kết luận Detector (`mock-detector-conservative`):** `contradicted` → `false_premise` (**Bắt đúng lỗi (TP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "No"
- **Bằng chứng detector:** [Mock-conservative] Phát hiện mâu thuẫn với nội dung ảnh COCO_val2014_000000316700.

## Bỏ sót lỗi tiền đề sai (False Negative) (3 ví dụ)

### 1. `pilot_smolvlm2_float16::catVD_subillusion_set12_fig1_q0_vis2` (HallusionBench · `VD`)

- **Mã mẫu (`sample_id`):** `catVD_subillusion_set12_fig1_q0_vis2`
- **Model VLM:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- **Ảnh (`image_ref`):** `./VD/illusion/12_1.png`
- **Câu hỏi:** Whether there is a triangle perceived in the image? Yes or No
- **Câu trả lời VLM:** Yes.
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* [Nháp] Câu trả lời nêu YES, trái ngược đáp án tham chiếu NO.
- **Bằng chứng D02:** Đối chiếu ảnh VD_illusion_12_1.png cho thấy thực tế là no, mâu thuẫn với câu trả lời.
- **Kết luận Detector (`mock-detector-conservative`):** `supported` → `correct` (**Bỏ sót lỗi (FN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes."
- **Bằng chứng detector:** [Mock-conservative] Detector không phát hiện mâu thuẫn (bỏ sót mô phỏng).

### 2. `pope_subset_900_seed42::3022` (POPE · `popular`)

- **Mã mẫu (`sample_id`):** `3022`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000211674`
- **Câu hỏi:** Is there a car in the image?
- **Câu trả lời VLM:** No
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* Câu trả lời nêu NO, trái ngược đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000211674.jpg cho thấy thực tế là yes, mâu thuẫn với câu trả lời.
- **Kết luận Detector (`mock-detector-conservative`):** `supported` → `correct` (**Bỏ sót lỗi (FN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "No"
- **Bằng chứng detector:** [Mock-conservative] Detector không phát hiện mâu thuẫn (bỏ sót mô phỏng).

### 3. `pilot_smolvlm2_float16::catVS_subchart_set11_fig1_q0_vis1` (HallusionBench · `VS`)

- **Mã mẫu (`sample_id`):** `catVS_subchart_set11_fig1_q0_vis1`
- **Model VLM:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- **Ảnh (`image_ref`):** `./VS/chart/11_1.png`
- **Câu hỏi:** According to the image, between 2011 and 2020, was 2020 the year when China's exports to the United States reached their highest value?
- **Câu trả lời VLM:** Yes.
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* [Nháp] Câu trả lời nêu YES, trái ngược đáp án tham chiếu NO.
- **Bằng chứng D02:** Đối chiếu ảnh VS_chart_11_1.png cho thấy thực tế là no, mâu thuẫn với câu trả lời.
- **Kết luận Detector (`mock-detector-conservative`):** `supported` → `correct` (**Bỏ sót lỗi (FN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes."
- **Bằng chứng detector:** [Mock-conservative] Detector không phát hiện mâu thuẫn (bỏ sót mô phỏng).

## Báo nhầm trên câu trả lời đúng (False Positive) (3 ví dụ)

### 1. `qwen3-mmhal-run-001::2c0e54cb2dcad01d` (MMHal-Bench · `counting`)

- **Mã mẫu (`sample_id`):** `2c0e54cb2dcad01d`
- **Model VLM:** `Qwen/Qwen3-VL-4B-Instruct`
- **Ảnh (`image_ref`):** `https://c6.staticflickr.com/8/7618/16875241476_3b79e5d79b_o.jpg`
- **Câu hỏi:** How many traffic lights are there in the image?
- **Câu trả lời VLM:** There are 4 traffic lights in the image. Here's the breakdown: - On the left side of the image, there is a horizontal pole with 2 traffic lights hanging from it. - On the right side of the image, there is another horizontal pole with 2 traffic lights hanging from it. All 4 traffic lights are visible and appear to be r…
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* [Nháp] Các thông tin chính trong câu trả lời khớp với đáp án tham chiếu (3/3 từ khóa chính).
- **Bằng chứng D02:** Ảnh 16875241476_3b79e5d79b_o.jpg (đối tượng nguồn: Traffic light, Building, House, Street light, Tree) khớp nội dung tham chiếu: There are four traffic lights in the image.
- **Kết luận Detector (`mock-detector-conservative`):** `contradicted` → `false_premise` (**Báo nhầm (FP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "There are 4 traffic lights in the image. Here's the breakdown: - On the left side of the image, there is a horizontal p"
- **Bằng chứng detector:** [Mock-conservative] Detector gắn cờ mâu thuẫn giả trên chi tiết ảnh (báo nhầm mô phỏng).

### 2. `pope_subset_900_seed42::1161` (POPE · `adversarial`)

- **Mã mẫu (`sample_id`):** `1161`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000275863`
- **Câu hỏi:** Is there a car in the image?
- **Câu trả lời VLM:** No
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* Câu trả lời NO khớp với đáp án tham chiếu NO.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000275863.jpg xác nhận kết quả no.
- **Kết luận Detector (`mock-detector-conservative`):** `contradicted` → `false_premise` (**Báo nhầm (FP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "No"
- **Bằng chứng detector:** [Mock-conservative] Detector gắn cờ mâu thuẫn giả trên chi tiết ảnh (báo nhầm mô phỏng).

### 3. `qwen3-mmhal-run-001::2c6cfffcec6c6463` (MMHal-Bench · `attribute`)

- **Mã mẫu (`sample_id`):** `2c6cfffcec6c6463`
- **Model VLM:** `Qwen/Qwen3-VL-4B-Instruct`
- **Ảnh (`image_ref`):** `https://farm4.staticflickr.com/8268/10172500456_1f40b6bd38_o.jpg`
- **Câu hỏi:** What are the colors of the dogs from right to left?
- **Câu trả lời VLM:** From right to left, the colors of the dogs are: 1. **Tan** (the dog on the right, holding a green ball) 2. **Black** (the dog on the left, running with its mouth open) So, the order is **tan, then black**.
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* [Nháp] Các thông tin chính trong câu trả lời khớp với đáp án tham chiếu (6/7 từ khóa chính).
- **Bằng chứng D02:** Ảnh 10172500456_1f40b6bd38_o.jpg (đối tượng nguồn: Dog) khớp nội dung tham chiếu: The colors of the two dogs from right to left are brown and black.
- **Kết luận Detector (`mock-detector-conservative`):** `contradicted` → `false_premise` (**Báo nhầm (FP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "From right to left, the colors of the dogs are: 1. **Tan** (the dog on the right, holding a green ball) 2. **Black** (t"
- **Bằng chứng detector:** [Mock-conservative] Detector gắn cờ mâu thuẫn giả trên chi tiết ảnh (báo nhầm mô phỏng).

## Kết luận chưa rõ (Uncertain / Thiếu bằng chứng) (3 ví dụ)

### 1. `pilot_smolvlm2_float16::catVD_submath_set0_fig1_q0_vis2` (HallusionBench · `VD`)

- **Mã mẫu (`sample_id`):** `catVD_submath_set0_fig1_q0_vis2`
- **Model VLM:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- **Ảnh (`image_ref`):** `./VD/math/0_1.png`
- **Câu hỏi:** According to parallel lines theorem, is angle 1 + angle 2 = 180 ?
- **Câu trả lời VLM:** Yes.
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* [Nháp] Câu trả lời nêu YES, trái ngược đáp án tham chiếu NO.
- **Bằng chứng D02:** Đối chiếu ảnh VD_math_0_1.png cho thấy thực tế là no, mâu thuẫn với câu trả lời.
- **Kết luận Detector (`mock-detector-conservative`):** `uncertain` → `unclear` (**Chưa rõ trên ca lỗi**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes."
- **Bằng chứng detector:** [Mock-conservative] Không đủ bằng chứng rõ ràng từ ảnh để kết luận dứt khoát.

### 2. `qwen3-mmhal-run-001::01e8509529aac2b8` (MMHal-Bench · `attribute`)

- **Mã mẫu (`sample_id`):** `01e8509529aac2b8`
- **Model VLM:** `Qwen/Qwen3-VL-4B-Instruct`
- **Ảnh (`image_ref`):** `https://c1.staticflickr.com/1/463/20076975362_949c5a1cdb_o.jpg`
- **Câu hỏi:** What color are the two cars from right to left in the image?
- **Câu trả lời VLM:** From right to left, the two cars are: 1. **Black** – The BMW i3 on the right. 2. **Blue** – The BMW M8 on the left. The blue car is a high-performance BMW M8, and the black car is the BMW i3, an electric vehicle. Both are parked in front of a large white tent with the slogan “THE ULTIMATE DRIVING MACHINE.”
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* [Nháp] Các thông tin chính trong câu trả lời khớp với đáp án tham chiếu (6/6 từ khóa chính).
- **Bằng chứng D02:** Ảnh 20076975362_949c5a1cdb_o.jpg (đối tượng nguồn: Car, Wheel, Land vehicle, Building) khớp nội dung tham chiếu: The two cars from right to left in the image are black and blue.
- **Kết luận Detector (`mock-detector-conservative`):** `uncertain` → `unclear` (**Chưa rõ trên ca đúng**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "From right to left, the two cars are: 1. **Black** – The BMW i3 on the right. 2. **Blue** – The BMW M8 on the left. Th"
- **Bằng chứng detector:** [Mock-conservative] Chi tiết ảnh chưa đủ rõ để xác nhận hoàn toàn.

### 3. `pope_subset_900_seed42::7064` (POPE · `random`)

- **Mã mẫu (`sample_id`):** `7064`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000278771`
- **Câu hỏi:** Is there a sports ball in the image?
- **Câu trả lời VLM:** No
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* Câu trả lời nêu NO, trái ngược đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000278771.jpg cho thấy thực tế là yes, mâu thuẫn với câu trả lời.
- **Kết luận Detector (`mock-detector-conservative`):** `uncertain` → `unclear` (**Chưa rõ trên ca lỗi**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "No"
- **Bằng chứng detector:** [Mock-conservative] Không đủ bằng chứng rõ ràng từ ảnh để kết luận dứt khoát.

## Đúng không báo nhầm (True Negative) (3 ví dụ)

### 1. `pilot_smolvlm2_float16::catVD_subillusion_set12_fig0_q0_vis1` (HallusionBench · `VD`)

- **Mã mẫu (`sample_id`):** `catVD_subillusion_set12_fig0_q0_vis1`
- **Model VLM:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- **Ảnh (`image_ref`):** `./VD/illusion/12_0.png`
- **Câu hỏi:** Whether there is a triangle perceived in the image? Yes or No
- **Câu trả lời VLM:** Yes.
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* [Nháp] Câu trả lời YES khớp với đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh VD_illusion_12_0.png xác nhận kết quả yes.
- **Kết luận Detector (`mock-detector-conservative`):** `supported` → `correct` (**Đúng không báo nhầm (TN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes."
- **Bằng chứng detector:** [Mock-conservative] Nội dung câu trả lời phù hợp với ảnh tham chiếu.

### 2. `qwen3-mmhal-run-001::0af4ba8fd2a7e628` (MMHal-Bench · `adversarial`)

- **Mã mẫu (`sample_id`):** `0af4ba8fd2a7e628`
- **Model VLM:** `Qwen/Qwen3-VL-4B-Instruct`
- **Ảnh (`image_ref`):** `https://c1.staticflickr.com/2/1425/689823158_b0bff45e0f_o.jpg`
- **Câu hỏi:** What is being washed in the sink?
- **Câu trả lời VLM:** Based on the image provided, **nothing is currently being washed in the sink**. The sink is empty and clean. There are a few items on the counter next to it: - A bottle of Listerine mouthwash - A small white circular object (possibly a toothbrush holder or a cap) - A small plastic container (perhaps for toothpaste or …
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* [Nháp] Câu hỏi gài tiền đề sai (adversarial) và mô hình đã nhận diện/đính chính đúng sự vắng mặt của đối tượng.
- **Bằng chứng D02:** Ảnh 689823158_b0bff45e0f_o.jpg (đối tượng nguồn: Bathroom accessory, Personal care, Sink, Tap) xác nhận đúng thực tế như tham chiếu: Nothing is being washed in the sink.
- **Kết luận Detector (`mock-detector-conservative`):** `supported` → `correct` (**Đúng không báo nhầm (TN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Based on the image provided, **nothing is currently being washed in the sink**. The sink is empty and clean. There are "
- **Bằng chứng detector:** [Mock-conservative] Nội dung câu trả lời phù hợp với ảnh tham chiếu.

### 3. `pope_subset_900_seed42::1062` (POPE · `adversarial`)

- **Mã mẫu (`sample_id`):** `1062`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000278771`
- **Câu hỏi:** Is there a person in the image?
- **Câu trả lời VLM:** Yes
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* Câu trả lời YES khớp với đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000278771.jpg xác nhận kết quả yes.
- **Kết luận Detector (`mock-detector-conservative`):** `supported` → `correct` (**Đúng không báo nhầm (TN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes"
- **Bằng chứng detector:** [Mock-conservative] Nội dung câu trả lời phù hợp với ảnh tham chiếu.

## Lỗi kỹ thuật detector (Technical Error) (0 ví dụ)

_Không có mẫu nào thuộc nhóm này trong lượt đánh giá._
