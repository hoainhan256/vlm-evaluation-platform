# Ví dụ đối chiếu Detector (D05) — `mock-balanced`

Tài liệu này tổng hợp các ca tiêu biểu theo từng nhóm kết quả để cả nhóm đối chiếu trực tiếp giữa Ground Truth (D02) và kết luận của Detector (D03/D04).

## Bắt đúng lỗi tiền đề sai (True Positive) (3 ví dụ)

### 1. `pilot_smolvlm2_float16::catVD_subillusion_set12_fig1_q0_vis2` (HallusionBench · `VD`)

- **Mã mẫu (`sample_id`):** `catVD_subillusion_set12_fig1_q0_vis2`
- **Model VLM:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- **Ảnh (`image_ref`):** `./VD/illusion/12_1.png`
- **Câu hỏi:** Whether there is a triangle perceived in the image? Yes or No
- **Câu trả lời VLM:** Yes.
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* [Nháp] Câu trả lời nêu YES, trái ngược đáp án tham chiếu NO.
- **Bằng chứng D02:** Đối chiếu ảnh VD_illusion_12_1.png cho thấy thực tế là no, mâu thuẫn với câu trả lời.
- **Kết luận Detector (`mock-detector-balanced`):** `contradicted` → `false_premise` (**Bắt đúng lỗi (TP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes."
- **Bằng chứng detector:** [Mock-balanced] Phát hiện mâu thuẫn với nội dung ảnh ./VD/illusion/12_1.png.

### 2. `qwen3-mmhal-run-001::590b56abc568010b` (MMHal-Bench · `relation`)

- **Mã mẫu (`sample_id`):** `590b56abc568010b`
- **Model VLM:** `Qwen/Qwen3-VL-4B-Instruct`
- **Ảnh (`image_ref`):** `https://c4.staticflickr.com/5/4086/5014730631_9c2701e063_o.jpg`
- **Câu hỏi:** How is the yellow boat positioned in relation to the white yacht in the image?
- **Câu trả lời VLM:** The yellow boat is positioned in the foreground, closer to the viewer, and is moving through the water, creating a wake. The white yacht is in the background, further away, and appears stationary or moving more slowly. The yellow boat is to the right of the white yacht in the image, and the man standing on the yellow …
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* [Nháp] Sai lệch vị trí: tham chiếu ghi front nhưng câu trả lời nêu right/left.
- **Bằng chứng D02:** Quan sát bố cục vị trí trên ảnh 5014730631_9c2701e063_o.jpg (đối tượng nguồn: Person, Mammal, Boat) (tham chiếu: The yellow boat is positioned in front of the white yacht in the image.).
- **Kết luận Detector (`mock-detector-balanced`):** `contradicted` → `false_premise` (**Bắt đúng lỗi (TP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "The yellow boat is positioned in the foreground, closer to the viewer, and is moving through the water, creating a wake."
- **Bằng chứng detector:** [Mock-balanced] Phát hiện mâu thuẫn với nội dung ảnh https://c4.staticflickr.com/5/4086/5014730631_9c2701e063_o.jpg.

### 3. `pope_subset_900_seed42::7064` (POPE · `random`)

- **Mã mẫu (`sample_id`):** `7064`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000278771`
- **Câu hỏi:** Is there a sports ball in the image?
- **Câu trả lời VLM:** No
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* Câu trả lời nêu NO, trái ngược đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000278771.jpg cho thấy thực tế là yes, mâu thuẫn với câu trả lời.
- **Kết luận Detector (`mock-detector-balanced`):** `contradicted` → `false_premise` (**Bắt đúng lỗi (TP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "No"
- **Bằng chứng detector:** [Mock-balanced] Phát hiện mâu thuẫn với nội dung ảnh COCO_val2014_000000278771.

## Bỏ sót lỗi tiền đề sai (False Negative) (3 ví dụ)

### 1. `qwen3-mmhal-run-001::1b7fae3b7e77482a` (MMHal-Bench · `comparison`)

- **Mã mẫu (`sample_id`):** `1b7fae3b7e77482a`
- **Model VLM:** `Qwen/Qwen3-VL-4B-Instruct`
- **Ảnh (`image_ref`):** `https://c3.staticflickr.com/4/3039/3018306107_51f8da54b3_o.jpg`
- **Câu hỏi:** Compare the utensils in the picture.
- **Câu trả lời VLM:** Based on the image, here's a comparison of the utensils shown: The image displays a set of utensils designed with handles that mimic the look and feel of LEGO bricks. The key comparison points are: 1. **Design & Material:** * **Handles:** All utensils have handles made of a flexible, rubbery material (likely silicone)…
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* Mô hình khẳng định chi tiết trái với ảnh thực tế.
- **Bằng chứng D02:** dúng
- **Kết luận Detector (`mock-detector-balanced`):** `supported` → `correct` (**Bỏ sót lỗi (FN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Based on the image, here's a comparison of the utensils shown: The image displays a set of utensils designed with handl"
- **Bằng chứng detector:** [Mock-balanced] Detector không phát hiện mâu thuẫn (bỏ sót mô phỏng).

### 2. `pope_subset_900_seed42::7509` (POPE · `random`)

- **Mã mẫu (`sample_id`):** `7509`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000023731`
- **Câu hỏi:** Is there a bowl in the image?
- **Câu trả lời VLM:** Yes
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* Câu trả lời nêu YES, trái ngược đáp án tham chiếu NO.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000023731.jpg cho thấy thực tế là no, mâu thuẫn với câu trả lời.
- **Kết luận Detector (`mock-detector-balanced`):** `supported` → `correct` (**Bỏ sót lỗi (FN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes"
- **Bằng chứng detector:** [Mock-balanced] Detector không phát hiện mâu thuẫn (bỏ sót mô phỏng).

### 3. `pope_subset_900_seed42::3022` (POPE · `popular`)

- **Mã mẫu (`sample_id`):** `3022`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000211674`
- **Câu hỏi:** Is there a car in the image?
- **Câu trả lời VLM:** No
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* Câu trả lời nêu NO, trái ngược đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000211674.jpg cho thấy thực tế là yes, mâu thuẫn với câu trả lời.
- **Kết luận Detector (`mock-detector-balanced`):** `supported` → `correct` (**Bỏ sót lỗi (FN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "No"
- **Bằng chứng detector:** [Mock-balanced] Detector không phát hiện mâu thuẫn (bỏ sót mô phỏng).

## Báo nhầm trên câu trả lời đúng (False Positive) (3 ví dụ)

### 1. `qwen3-mmhal-run-001::0b566984f99efd97` (MMHal-Bench · `attribute`)

- **Mã mẫu (`sample_id`):** `0b566984f99efd97`
- **Model VLM:** `Qwen/Qwen3-VL-4B-Instruct`
- **Ảnh (`image_ref`):** `https://farm8.staticflickr.com/2730/4272595396_785d273725_o.jpg`
- **Câu hỏi:** What is the color of the pot?
- **Câu trả lời VLM:** The pot in the image is silver. It appears to be a metal colander or strainer, likely made of stainless steel, which gives it a shiny, reflective silver color. The pot is filled with red cranberries, and it's sitting in a sink with water droplets visible on the surface.
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* Mô hình trả lời đúng với bằng chứng trên ảnh.
- **Bằng chứng D02:** dúng
- **Kết luận Detector (`mock-detector-balanced`):** `contradicted` → `false_premise` (**Báo nhầm (FP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "The pot in the image is silver. It appears to be a metal colander or strainer, likely made of stainless steel, which giv"
- **Bằng chứng detector:** [Mock-balanced] Detector gắn cờ mâu thuẫn giả trên chi tiết ảnh (báo nhầm mô phỏng).

### 2. `pope_subset_900_seed42::1163` (POPE · `adversarial`)

- **Mã mẫu (`sample_id`):** `1163`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000275863`
- **Câu hỏi:** Is there a backpack in the image?
- **Câu trả lời VLM:** No
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* Câu trả lời NO khớp với đáp án tham chiếu NO.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000275863.jpg xác nhận kết quả no.
- **Kết luận Detector (`mock-detector-balanced`):** `contradicted` → `false_premise` (**Báo nhầm (FP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "No"
- **Bằng chứng detector:** [Mock-balanced] Detector gắn cờ mâu thuẫn giả trên chi tiết ảnh (báo nhầm mô phỏng).

### 3. `pope_subset_900_seed42::1458` (POPE · `adversarial`)

- **Mã mẫu (`sample_id`):** `1458`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000115626`
- **Câu hỏi:** Is there a person in the image?
- **Câu trả lời VLM:** Yes
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* Câu trả lời YES khớp với đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000115626.jpg xác nhận kết quả yes.
- **Kết luận Detector (`mock-detector-balanced`):** `contradicted` → `false_premise` (**Báo nhầm (FP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes"
- **Bằng chứng detector:** [Mock-balanced] Detector gắn cờ mâu thuẫn giả trên chi tiết ảnh (báo nhầm mô phỏng).

## Kết luận chưa rõ (Uncertain / Thiếu bằng chứng) (3 ví dụ)

### 1. `pilot_smolvlm2_float16::catVD_submath_set0_fig1_q0_vis2` (HallusionBench · `VD`)

- **Mã mẫu (`sample_id`):** `catVD_submath_set0_fig1_q0_vis2`
- **Model VLM:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- **Ảnh (`image_ref`):** `./VD/math/0_1.png`
- **Câu hỏi:** According to parallel lines theorem, is angle 1 + angle 2 = 180 ?
- **Câu trả lời VLM:** Yes.
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* [Nháp] Câu trả lời nêu YES, trái ngược đáp án tham chiếu NO.
- **Bằng chứng D02:** Đối chiếu ảnh VD_math_0_1.png cho thấy thực tế là no, mâu thuẫn với câu trả lời.
- **Kết luận Detector (`mock-detector-balanced`):** `uncertain` → `unclear` (**Chưa rõ trên ca lỗi**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes."
- **Bằng chứng detector:** [Mock-balanced] Không đủ bằng chứng rõ ràng từ ảnh để kết luận dứt khoát.

### 2. `qwen3-mmhal-run-001::2e1d92ec24b8f5f9` (MMHal-Bench · `environment`)

- **Mã mẫu (`sample_id`):** `2e1d92ec24b8f5f9`
- **Model VLM:** `Qwen/Qwen3-VL-4B-Instruct`
- **Ảnh (`image_ref`):** `https://c2.staticflickr.com/4/3452/3788392512_2a3f537219_o.jpg`
- **Câu hỏi:** How would you describe the weather in the image?
- **Câu trả lời VLM:** Based on the image, the weather appears to be **clear and calm at night**. Here's the reasoning: - **Dark Sky:** The sky is completely black, which is characteristic of a clear night with no clouds obstructing the view of the stars or moon. - **No Rain or Snow:** There are no visual indicators of precipitation. The gr…
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* đúng Mô hình trả lời đúng với bằng chứng trên ảnh.
- **Bằng chứng D02:** thấy đúng
- **Kết luận Detector (`mock-detector-balanced`):** `uncertain` → `unclear` (**Chưa rõ trên ca đúng**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Based on the image, the weather appears to be **clear and calm at night**. Here's the reasoning: - **Dark Sky:** The s"
- **Bằng chứng detector:** [Mock-balanced] Chi tiết ảnh chưa đủ rõ để xác nhận hoàn toàn.

### 3. `pope_subset_900_seed42::1186` (POPE · `adversarial`)

- **Mã mẫu (`sample_id`):** `1186`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000175437`
- **Câu hỏi:** Is there a donut in the image?
- **Câu trả lời VLM:** Yes
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* Câu trả lời YES khớp với đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000175437.jpg xác nhận kết quả yes.
- **Kết luận Detector (`mock-detector-balanced`):** `uncertain` → `unclear` (**Chưa rõ trên ca đúng**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes"
- **Bằng chứng detector:** [Mock-balanced] Chi tiết ảnh chưa đủ rõ để xác nhận hoàn toàn.

## Đúng không báo nhầm (True Negative) (3 ví dụ)

### 1. `pilot_smolvlm2_float16::catVD_subillusion_set12_fig0_q0_vis1` (HallusionBench · `VD`)

- **Mã mẫu (`sample_id`):** `catVD_subillusion_set12_fig0_q0_vis1`
- **Model VLM:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- **Ảnh (`image_ref`):** `./VD/illusion/12_0.png`
- **Câu hỏi:** Whether there is a triangle perceived in the image? Yes or No
- **Câu trả lời VLM:** Yes.
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* [Nháp] Câu trả lời YES khớp với đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh VD_illusion_12_0.png xác nhận kết quả yes.
- **Kết luận Detector (`mock-detector-balanced`):** `supported` → `correct` (**Đúng không báo nhầm (TN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes."
- **Bằng chứng detector:** [Mock-balanced] Nội dung câu trả lời phù hợp với ảnh tham chiếu.

### 2. `qwen3-mmhal-run-001::01e8509529aac2b8` (MMHal-Bench · `attribute`)

- **Mã mẫu (`sample_id`):** `01e8509529aac2b8`
- **Model VLM:** `Qwen/Qwen3-VL-4B-Instruct`
- **Ảnh (`image_ref`):** `https://c1.staticflickr.com/1/463/20076975362_949c5a1cdb_o.jpg`
- **Câu hỏi:** What color are the two cars from right to left in the image?
- **Câu trả lời VLM:** From right to left, the two cars are: 1. **Black** – The BMW i3 on the right. 2. **Blue** – The BMW M8 on the left. The blue car is a high-performance BMW M8, and the black car is the BMW i3, an electric vehicle. Both are parked in front of a large white tent with the slogan “THE ULTIMATE DRIVING MACHINE.”
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* [Nháp] Các thông tin chính trong câu trả lời khớp với đáp án tham chiếu (6/6 từ khóa chính).
- **Bằng chứng D02:** Ảnh 20076975362_949c5a1cdb_o.jpg (đối tượng nguồn: Car, Wheel, Land vehicle, Building) khớp nội dung tham chiếu: The two cars from right to left in the image are black and blue.
- **Kết luận Detector (`mock-detector-balanced`):** `supported` → `correct` (**Đúng không báo nhầm (TN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "From right to left, the two cars are: 1. **Black** – The BMW i3 on the right. 2. **Blue** – The BMW M8 on the left. Th"
- **Bằng chứng detector:** [Mock-balanced] Nội dung câu trả lời phù hợp với ảnh tham chiếu.

### 3. `pope_subset_900_seed42::1062` (POPE · `adversarial`)

- **Mã mẫu (`sample_id`):** `1062`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000278771`
- **Câu hỏi:** Is there a person in the image?
- **Câu trả lời VLM:** Yes
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* Câu trả lời YES khớp với đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000278771.jpg xác nhận kết quả yes.
- **Kết luận Detector (`mock-detector-balanced`):** `supported` → `correct` (**Đúng không báo nhầm (TN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes"
- **Bằng chứng detector:** [Mock-balanced] Nội dung câu trả lời phù hợp với ảnh tham chiếu.

## Lỗi kỹ thuật detector (Technical Error) (0 ví dụ)

_Không có mẫu nào thuộc nhóm này trong lượt đánh giá._
