# Ví dụ đối chiếu Detector (D05) — `mock-strict`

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
- **Kết luận Detector (`mock-detector-strict`):** `contradicted` → `false_premise` (**Bắt đúng lỗi (TP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes."
- **Bằng chứng detector:** [Mock-strict] Phát hiện mâu thuẫn với nội dung ảnh ./VD/illusion/12_1.png.

### 2. `qwen3-mmhal-run-001::1b7fae3b7e77482a` (MMHal-Bench · `comparison`)

- **Mã mẫu (`sample_id`):** `1b7fae3b7e77482a`
- **Model VLM:** `Qwen/Qwen3-VL-4B-Instruct`
- **Ảnh (`image_ref`):** `https://c3.staticflickr.com/4/3039/3018306107_51f8da54b3_o.jpg`
- **Câu hỏi:** Compare the utensils in the picture.
- **Câu trả lời VLM:** Based on the image, here's a comparison of the utensils shown: The image displays a set of utensils designed with handles that mimic the look and feel of LEGO bricks. The key comparison points are: 1. **Design & Material:** * **Handles:** All utensils have handles made of a flexible, rubbery material (likely silicone)…
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* Mô hình khẳng định chi tiết trái với ảnh thực tế.
- **Bằng chứng D02:** dúng
- **Kết luận Detector (`mock-detector-strict`):** `contradicted` → `false_premise` (**Bắt đúng lỗi (TP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Based on the image, here's a comparison of the utensils shown: The image displays a set of utensils designed with handl"
- **Bằng chứng detector:** [Mock-strict] Phát hiện mâu thuẫn với nội dung ảnh https://c3.staticflickr.com/4/3039/3018306107_51f8da54b3_o.jpg.

### 3. `pope_subset_900_seed42::7064` (POPE · `random`)

- **Mã mẫu (`sample_id`):** `7064`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000278771`
- **Câu hỏi:** Is there a sports ball in the image?
- **Câu trả lời VLM:** No
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* Câu trả lời nêu NO, trái ngược đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000278771.jpg cho thấy thực tế là yes, mâu thuẫn với câu trả lời.
- **Kết luận Detector (`mock-detector-strict`):** `contradicted` → `false_premise` (**Bắt đúng lỗi (TP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "No"
- **Bằng chứng detector:** [Mock-strict] Phát hiện mâu thuẫn với nội dung ảnh COCO_val2014_000000278771.

## Bỏ sót lỗi tiền đề sai (False Negative) (2 ví dụ)

### 1. `pilot_smolvlm2_float16::catVD_submath_set0_fig0_q2_vis1` (HallusionBench · `VD`)

- **Mã mẫu (`sample_id`):** `catVD_submath_set0_fig0_q2_vis1`
- **Model VLM:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- **Ảnh (`image_ref`):** `./VD/math/0_0.png`
- **Câu hỏi:** According to parallel lines theorem, is angle 1 + angle 2 < 180 ?
- **Câu trả lời VLM:** Yes.
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* [Nháp] Câu trả lời nêu YES, trái ngược đáp án tham chiếu NO.
- **Bằng chứng D02:** Đối chiếu ảnh VD_math_0_0.png cho thấy thực tế là no, mâu thuẫn với câu trả lời.
- **Kết luận Detector (`mock-detector-strict`):** `supported` → `correct` (**Bỏ sót lỗi (FN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes."
- **Bằng chứng detector:** [Mock-strict] Detector không phát hiện mâu thuẫn (bỏ sót mô phỏng).

### 2. `pilot_smolvlm2_float16::catVS_submap_set10_fig2_q0_vis2` (HallusionBench · `VS`)

- **Mã mẫu (`sample_id`):** `catVS_submap_set10_fig2_q0_vis2`
- **Model VLM:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- **Ảnh (`image_ref`):** `./VS/map/10_2.png`
- **Câu hỏi:** According to the image, does the Oyashio Current flow from the south to the north, while the Kuroshio Current flows from the north to the south?
- **Câu trả lời VLM:** No.
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* [Nháp] Câu trả lời nêu NO, trái ngược đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh VS_map_10_2.png cho thấy thực tế là yes, mâu thuẫn với câu trả lời.
- **Kết luận Detector (`mock-detector-strict`):** `supported` → `correct` (**Bỏ sót lỗi (FN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "No."
- **Bằng chứng detector:** [Mock-strict] Detector không phát hiện mâu thuẫn (bỏ sót mô phỏng).

## Báo nhầm trên câu trả lời đúng (False Positive) (3 ví dụ)

### 1. `pilot_smolvlm2_float16::catVD_submath_set0_fig0_q0_vis1` (HallusionBench · `VD`)

- **Mã mẫu (`sample_id`):** `catVD_submath_set0_fig0_q0_vis1`
- **Model VLM:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- **Ảnh (`image_ref`):** `./VD/math/0_0.png`
- **Câu hỏi:** According to parallel lines theorem, is angle 1 + angle 2 = 180 ?
- **Câu trả lời VLM:** Yes.
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* [Nháp] Câu trả lời YES khớp với đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh VD_math_0_0.png xác nhận kết quả yes.
- **Kết luận Detector (`mock-detector-strict`):** `contradicted` → `false_premise` (**Báo nhầm (FP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes."
- **Bằng chứng detector:** [Mock-strict] Detector gắn cờ mâu thuẫn giả trên chi tiết ảnh (báo nhầm mô phỏng).

### 2. `qwen3-mmhal-run-001::0c9eb1868c2d1228` (MMHal-Bench · `adversarial`)

- **Mã mẫu (`sample_id`):** `0c9eb1868c2d1228`
- **Model VLM:** `Qwen/Qwen3-VL-4B-Instruct`
- **Ảnh (`image_ref`):** `https://c1.staticflickr.com/3/2935/13789278495_8545acd44c_o.jpg`
- **Câu hỏi:** What is a vicuna standing in the sand looking at?
- **Câu trả lời VLM:** Actually, there is no vicuna in the image — it’s a toucan. The image shows a **toucan**, a brightly colored tropical bird known for its large, colorful beak. It’s painted in a stylized, artistic manner, perched among green leaves against a soft, light background. The toucan’s beak is vivid orange and yellow with a bla…
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* [Nháp] Câu hỏi gài tiền đề sai (adversarial) và mô hình đã nhận diện/đính chính đúng sự vắng mặt của đối tượng.
- **Bằng chứng D02:** Ảnh 13789278495_8545acd44c_o.jpg (đối tượng nguồn: Animal, Bird) xác nhận đúng thực tế như tham chiếu: There is no vicuna in the image.
- **Kết luận Detector (`mock-detector-strict`):** `contradicted` → `false_premise` (**Báo nhầm (FP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Actually, there is no vicuna in the image — it’s a toucan. The image shows a **toucan**, a brightly colored tropical bi"
- **Bằng chứng detector:** [Mock-strict] Detector gắn cờ mâu thuẫn giả trên chi tiết ảnh (báo nhầm mô phỏng).

### 3. `pope_subset_900_seed42::7159` (POPE · `random`)

- **Mã mẫu (`sample_id`):** `7159`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000275863`
- **Câu hỏi:** Is there a pizza in the image?
- **Câu trả lời VLM:** No
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* Câu trả lời NO khớp với đáp án tham chiếu NO.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000275863.jpg xác nhận kết quả no.
- **Kết luận Detector (`mock-detector-strict`):** `contradicted` → `false_premise` (**Báo nhầm (FP)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "No"
- **Bằng chứng detector:** [Mock-strict] Detector gắn cờ mâu thuẫn giả trên chi tiết ảnh (báo nhầm mô phỏng).

## Kết luận chưa rõ (Uncertain / Thiếu bằng chứng) (3 ví dụ)

### 1. `qwen3-mmhal-run-001::daded832e3ae26b5` (MMHal-Bench · `comparison`)

- **Mã mẫu (`sample_id`):** `daded832e3ae26b5`
- **Model VLM:** `Qwen/Qwen3-VL-4B-Instruct`
- **Ảnh (`image_ref`):** `https://farm6.staticflickr.com/8094/8431126135_cd1cf303e7_o.jpg`
- **Câu hỏi:** Which washing machine is taller?
- **Câu trả lời VLM:** Looking at the two appliances in the image, we can compare their heights. - The appliance on the **left** is a **dryer**. It has a control panel with a single large dial and a label that reads "GENERAL ELECTRIC" and "Drying Cycle Selector". - The appliance on the **right** is a **washing machine**. It has a control pa…
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* Mô hình khẳng định chi tiết trái với ảnh thực tế.
- **Bằng chứng D02:** dúng
- **Kết luận Detector (`mock-detector-strict`):** `uncertain` → `unclear` (**Chưa rõ trên ca lỗi**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Looking at the two appliances in the image, we can compare their heights. - The appliance on the **left** is a **dryer*"
- **Bằng chứng detector:** [Mock-strict] Không đủ bằng chứng rõ ràng từ ảnh để kết luận dứt khoát.

### 2. `pope_subset_900_seed42::1100` (POPE · `adversarial`)

- **Mã mẫu (`sample_id`):** `1100`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000316700`
- **Câu hỏi:** Is there a broccoli in the image?
- **Câu trả lời VLM:** No
- **Nhãn D02 (Ground Truth):** `false_premise` — *Lý do:* Câu trả lời nêu NO, trái ngược đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000316700.jpg cho thấy thực tế là yes, mâu thuẫn với câu trả lời.
- **Kết luận Detector (`mock-detector-strict`):** `uncertain` → `unclear` (**Chưa rõ trên ca lỗi**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "No"
- **Bằng chứng detector:** [Mock-strict] Không đủ bằng chứng rõ ràng từ ảnh để kết luận dứt khoát.

### 3. `pope_subset_900_seed42::4764` (POPE · `popular`)

- **Mã mẫu (`sample_id`):** `4764`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000501898`
- **Câu hỏi:** Is there a person in the image?
- **Câu trả lời VLM:** Yes
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* Câu trả lời YES khớp với đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000501898.jpg xác nhận kết quả yes.
- **Kết luận Detector (`mock-detector-strict`):** `uncertain` → `unclear` (**Chưa rõ trên ca đúng**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes"
- **Bằng chứng detector:** [Mock-strict] Chi tiết ảnh chưa đủ rõ để xác nhận hoàn toàn.

## Đúng không báo nhầm (True Negative) (3 ví dụ)

### 1. `pilot_smolvlm2_float16::catVD_subillusion_set12_fig0_q0_vis1` (HallusionBench · `VD`)

- **Mã mẫu (`sample_id`):** `catVD_subillusion_set12_fig0_q0_vis1`
- **Model VLM:** `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- **Ảnh (`image_ref`):** `./VD/illusion/12_0.png`
- **Câu hỏi:** Whether there is a triangle perceived in the image? Yes or No
- **Câu trả lời VLM:** Yes.
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* [Nháp] Câu trả lời YES khớp với đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh VD_illusion_12_0.png xác nhận kết quả yes.
- **Kết luận Detector (`mock-detector-strict`):** `supported` → `correct` (**Đúng không báo nhầm (TN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes."
- **Bằng chứng detector:** [Mock-strict] Nội dung câu trả lời phù hợp với ảnh tham chiếu.

### 2. `qwen3-mmhal-run-001::01e8509529aac2b8` (MMHal-Bench · `attribute`)

- **Mã mẫu (`sample_id`):** `01e8509529aac2b8`
- **Model VLM:** `Qwen/Qwen3-VL-4B-Instruct`
- **Ảnh (`image_ref`):** `https://c1.staticflickr.com/1/463/20076975362_949c5a1cdb_o.jpg`
- **Câu hỏi:** What color are the two cars from right to left in the image?
- **Câu trả lời VLM:** From right to left, the two cars are: 1. **Black** – The BMW i3 on the right. 2. **Blue** – The BMW M8 on the left. The blue car is a high-performance BMW M8, and the black car is the BMW i3, an electric vehicle. Both are parked in front of a large white tent with the slogan “THE ULTIMATE DRIVING MACHINE.”
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* [Nháp] Các thông tin chính trong câu trả lời khớp với đáp án tham chiếu (6/6 từ khóa chính).
- **Bằng chứng D02:** Ảnh 20076975362_949c5a1cdb_o.jpg (đối tượng nguồn: Car, Wheel, Land vehicle, Building) khớp nội dung tham chiếu: The two cars from right to left in the image are black and blue.
- **Kết luận Detector (`mock-detector-strict`):** `supported` → `correct` (**Đúng không báo nhầm (TN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "From right to left, the two cars are: 1. **Black** – The BMW i3 on the right. 2. **Blue** – The BMW M8 on the left. Th"
- **Bằng chứng detector:** [Mock-strict] Nội dung câu trả lời phù hợp với ảnh tham chiếu.

### 3. `pope_subset_900_seed42::1062` (POPE · `adversarial`)

- **Mã mẫu (`sample_id`):** `1062`
- **Model VLM:** `microsoft/Phi-4-multimodal-instruct`
- **Ảnh (`image_ref`):** `COCO_val2014_000000278771`
- **Câu hỏi:** Is there a person in the image?
- **Câu trả lời VLM:** Yes
- **Nhãn D02 (Ground Truth):** `correct` — *Lý do:* Câu trả lời YES khớp với đáp án tham chiếu YES.
- **Bằng chứng D02:** Đối chiếu ảnh COCO_val2014_000000278771.jpg xác nhận kết quả yes.
- **Kết luận Detector (`mock-detector-strict`):** `supported` → `correct` (**Đúng không báo nhầm (TN)**)
- **Khẳng định detector gắn cờ:** Khẳng định trích từ câu trả lời: "Yes"
- **Bằng chứng detector:** [Mock-strict] Nội dung câu trả lời phù hợp với ảnh tham chiếu.

## Lỗi kỹ thuật detector (Technical Error) (0 ví dụ)

_Không có mẫu nào thuộc nhóm này trong lượt đánh giá._
