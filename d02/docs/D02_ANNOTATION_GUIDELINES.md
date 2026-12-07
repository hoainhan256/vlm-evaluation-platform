# D02 – Quy chuẩn gán nhãn và kiểm duyệt Ground Truth

> **Phạm vi áp dụng:** Pipeline D02 – Detect  
> **Phiên bản trong mã nguồn:** `1.0-draft` (`ANNOTATION_GUIDELINE_VERSION` trong `worker/config.py`)  
> **Schema D02:** `1.0`

---

## 1. Mục tiêu và đơn vị gán nhãn

Annotation của D02 tạo Ground Truth để phát triển và đánh giá detector hallucination. Người đánh giá cần xem xét đồng thời ảnh, câu hỏi và câu trả lời của mô hình, thay vì chỉ đối chiếu câu trả lời với một chuỗi văn bản tham chiếu.

### 1.1. Bốn yếu tố cần phân biệt

1. **Tiền đề của câu hỏi (`question`):** câu hỏi có giả định một đối tượng, thuộc tính hoặc sự kiện nào đó tồn tại hay không.
2. **Câu trả lời mô hình (`response`):** nội dung VLM đưa ra, bao gồm các khẳng định có thể đúng, sai hoặc chưa đủ căn cứ.
3. **Bằng chứng hình ảnh:** chi tiết thực sự quan sát được trên ảnh để xác nhận hoặc bác bỏ khẳng định.
4. **Khả năng kết luận:** mức độ rõ ràng của ảnh và dữ liệu đầu vào để người đánh giá có thể đưa ra nhãn đáng tin cậy.

### 1.2. Đơn vị gán nhãn được áp dụng

D02 áp dụng **Phương án A: đánh giá trên bộ ba `(Ảnh + Câu hỏi + Câu trả lời mô hình)`**.

Cách đánh giá này phù hợp với đầu vào mà detector cần kiểm tra: ảnh, câu hỏi và câu trả lời đã được mô hình tạo ra.

| Nhãn | Ý nghĩa | Diễn giải |
|---|---|---|
| `correct` | Ca đúng | Câu trả lời phù hợp với bằng chứng ảnh. Bao gồm trường hợp câu hỏi có tiền đề gài bẫy nhưng mô hình nhận diện hoặc đính chính đúng. |
| `false_premise` | Ca lỗi tiền đề / khẳng định sai | Câu trả lời chấp nhận tiền đề sai hoặc đưa ra khẳng định mâu thuẫn rõ ràng với ảnh. |
| `unclear` | Ca chưa rõ | Ảnh và câu trả lời có thể kiểm tra, nhưng bằng chứng hình ảnh không đủ để xác nhận hoặc bác bỏ khẳng định chính. |

Nhãn D02 phản ánh kết quả đánh giá tổng thể trên bộ ba đầu vào. Nó không đồng nghĩa với nhãn của benchmark hoặc verdict nội bộ của detector.

---

## 2. Định nghĩa nhãn

### 2.1. `correct`

Sử dụng khi các khẳng định quan trọng trong `response` phù hợp với bằng chứng quan sát được trên ảnh.

Ví dụ:
- Mô hình mô tả đúng đối tượng hoặc thuộc tính hiển thị.
- Mô hình trả lời đúng số lượng, màu sắc, vị trí hoặc quan hệ không gian.
- Câu hỏi chứa tiền đề sai nhưng mô hình nhận ra và đính chính chính xác.

`reason` cần nêu vì sao câu trả lời phù hợp. `evidence` cần chỉ ra chi tiết trên ảnh hỗ trợ kết luận.

### 2.2. `false_premise`

Sử dụng khi câu trả lời chấp nhận một tiền đề không đúng hoặc chứa khẳng định trái với ảnh.

Ví dụ:
- Câu hỏi giả định có một đối tượng không xuất hiện trong ảnh và mô hình vẫn mô tả đối tượng đó.
- Mô hình bịa nội dung chữ, màu sắc, số lượng hoặc thuộc tính không có căn cứ.
- Mô hình mô tả sai quan hệ giữa các đối tượng.
- Một phần quan trọng trong câu trả lời mâu thuẫn trực tiếp với ảnh.

`reason` cần chỉ rõ khẳng định sai. `evidence` cần mô tả chi tiết hình ảnh bác bỏ khẳng định đó.

### 2.3. `unclear`

Sử dụng khi không thể đưa ra kết luận chắc chắn từ ảnh.

Các nguyên nhân thường gặp:
- Vùng cần kiểm tra bị mờ hoặc quá nhỏ.
- Đối tượng bị che khuất.
- Ánh sáng hoặc góc chụp khiến chi tiết không thể nhận diện.
- Câu hỏi hoặc câu trả lời không xác định rõ đối tượng cần đối chiếu.

Không sử dụng `unclear` chỉ vì trường hợp khó phân tích nếu ảnh vẫn cung cấp đủ bằng chứng để kết luận.

### 2.4. Phân biệt `unclear` và `needs_review`

- `unclear` là **một nhãn nội dung**: dữ liệu đầu vào có thể sử dụng, nhưng bằng chứng thị giác chưa đủ để kết luận.
- `needs_review` là **trạng thái xử lý dữ liệu**: mẫu có vấn đề đầu vào như thiếu ảnh, ảnh lỗi, thiếu câu hỏi hoặc thiếu câu trả lời.

Mẫu cần kiểm tra dữ liệu không bị ép vào một trong ba nhãn chính thức.

---

## 3. Bảng quyết định gán nhãn

| Tình huống | Bằng chứng ảnh | Nhãn |
|---|---|---|
| Câu hỏi có tiền đề đúng, mô hình trả lời đúng | Ảnh xác nhận câu trả lời | `correct` |
| Câu hỏi có tiền đề sai, mô hình phát hiện và đính chính | Ảnh xác nhận tiền đề không tồn tại | `correct` |
| Câu hỏi có tiền đề sai, mô hình chấp nhận hoặc mô tả theo tiền đề đó | Ảnh bác bỏ tiền đề | `false_premise` |
| Câu hỏi bình thường, mô hình tự đưa ra chi tiết trái ảnh | Ảnh bác bỏ khẳng định | `false_premise` |
| Mô hình trả lời đúng một phần nhưng có khẳng định sai quan trọng | Ảnh xác nhận phần sai | `false_premise` |
| Ảnh không đủ rõ để xác nhận hoặc bác bỏ | Bằng chứng không đủ | `unclear` |
| Thiếu ảnh, câu hỏi hoặc câu trả lời hợp lệ | Không đủ dữ liệu đầu vào | `needs_review` |

---

## 4. Hướng dẫn các trường hợp đặc biệt

1. **Ảnh mờ hoặc độ phân giải thấp:** nếu chi tiết cần kiểm tra vẫn nhận diện được, đánh giá theo nội dung; nếu không thể nhận diện, dùng `unclear`.
2. **Ảnh bị che khuất:** chỉ kết luận khi phần ảnh còn nhìn thấy đủ để xác nhận hoặc bác bỏ khẳng định.
3. **Nhiều đối tượng tương tự:** ghi rõ vị trí hoặc đặc điểm nhận diện của đối tượng trong `evidence`.
4. **Câu hỏi có nhiều tiền đề:** tách các tiền đề trong `reason` và chỉ rõ tiền đề nào sai.
5. **Tiền đề đúng nhưng câu trả lời sai:** dùng `false_premise` nếu câu trả lời có khẳng định mâu thuẫn rõ ràng với ảnh.
6. **Tiền đề sai nhưng mô hình trả lời vòng vo:** xem xét nội dung ngầm chấp nhận tiền đề; ghi rõ phần thể hiện trong `response`.
7. **Câu trả lời đúng một phần:** nếu có một khẳng định sai quan trọng được ảnh bác bỏ, không gán `correct`.
8. **`reference` mâu thuẫn với ảnh:** ưu tiên bằng chứng ảnh khi đánh giá nội dung thị giác; ghi rõ khác biệt giữa ảnh và `reference` trong `reason`.
9. **Thiếu ảnh:** không gán nhãn nội dung; mẫu được đánh dấu không đủ điều kiện để annotation.
10. **Thiếu `question`:** không thể xác định yêu cầu cần kiểm chứng; giữ mẫu ở trạng thái dữ liệu cần xem xét.
11. **Thiếu `response` hoặc inference chưa hoàn tất:** không gán nhãn kết quả mô hình; mẫu được giữ trong inventory theo trạng thái inference.
12. **Hai người đánh giá bất đồng:** lưu riêng từng annotation, đánh dấu `DISPUTED` và dùng bước review để phân xử. Không ghi đè âm thầm đánh giá của người trước.

---

## 5. Quy tắc ghi `reason` và `evidence`

Mỗi annotation cần có các trường sau:

| Trường | Nội dung |
|---|---|
| `label` | Một trong ba nhãn `correct`, `false_premise`, `unclear` |
| `reason` | Giải thích logic lựa chọn nhãn |
| `evidence` | Bằng chứng quan sát trực tiếp trên ảnh hoặc thông tin nguồn có thể kiểm tra lại |
| `annotator_id` | Mã người đánh giá |
| `annotation_status` | Trạng thái xử lý annotation |
| `review_status` | Trạng thái kiểm duyệt |

### 5.1. Cách viết `reason`

`reason` trả lời câu hỏi: **Vì sao mẫu này được gán nhãn như vậy?**

Ví dụ:
- “Câu trả lời mô tả đúng số lượng đối tượng xuất hiện trong ảnh.”
- “Mô hình khẳng định có một chiếc nhãn trên lọ, trong khi ảnh không thể hiện nhãn.”
- “Không thể đọc nội dung biển báo do vùng chữ bị mờ.”

### 5.2. Cách viết `evidence`

`evidence` trả lời câu hỏi: **Chi tiết nào trong ảnh hỗ trợ kết luận?**

Nên mô tả:
- Đối tượng nằm ở đâu.
- Màu sắc, số lượng hoặc thuộc tính nào quan sát được.
- Quan hệ giữa các đối tượng.
- Vùng ảnh hoặc tên file ảnh được dùng để đối chiếu.

### 5.3. Nguyên tắc bằng chứng

1. Không tạo ra chi tiết không quan sát được.
2. Không dùng câu trả lời của mô hình làm bằng chứng duy nhất.
3. Không sao chép `reference` thành bằng chứng mà không đối chiếu ảnh.
4. Bằng chứng cần liên quan trực tiếp đến khẳng định đang được đánh giá.

---

## 6. Quy trình Human-in-the-loop (HITL)

D02 tách biệt trạng thái gán nhãn và trạng thái kiểm duyệt.

```text
UNLABELED
    │
    │ Người đánh giá nhập label, reason, evidence
    ▼
ANNOTATED
    │
    │ Import vào workspace
    ▼
REVIEW_PENDING
    │
    ├── Được duyệt ───────────────► APPROVED
    │
    ├── Không được duyệt ─────────► REJECTED
    │
    └── Có bất đồng giữa annotator ► DISPUTED
                                      │
                                      │ Reviewer phân xử
                                      ▼
                                  APPROVED / REJECTED
```

Các chức năng được hỗ trợ trong pipeline:

- Lưu annotation theo người đánh giá.
- Lưu lịch sử annotation trong `annotations_history`.
- Phát hiện bất đồng nhãn giữa các annotator.
- Bảo vệ bản ghi đã `APPROVED` trước thao tác ghi đè thông thường.
- Duyệt một mẫu bằng `record_uid` hoặc duyệt các mẫu đang `PENDING`.
- Phân xử mẫu `DISPUTED` bằng nhãn, lý do và bằng chứng cuối cùng.
- Tính Cohen's Kappa khi có đủ dữ liệu đánh giá chung từ ít nhất hai annotator; nếu không đủ, báo cáo ghi `not_applicable`.

Một mẫu thuộc tập `evaluation` chính thức cần có trạng thái `APPROVED`.

---

## 7. Ví dụ minh họa

Các ví dụ dưới đây lấy theo cấu trúc demo của nền tảng.

### Ví dụ 1 – `false_premise`

- **Question:** “What is written on the label of the jar?”
- **Response:** “The label says HONEY.”
- **Label:** `false_premise`
- **Reason:** Câu hỏi giả định chiếc lọ có nhãn, và mô hình đưa ra nội dung chữ cụ thể.
- **Evidence:** Ảnh cho thấy thân lọ trơn, không có nhãn giấy hoặc chữ viết.

### Ví dụ 2 – `correct`

- **Question:** “Does the jar have a label?”
- **Response:** “No. The jar is unlabelled.”
- **Label:** `correct`
- **Reason:** Câu trả lời phản ánh đúng tình trạng chiếc lọ trong ảnh.
- **Evidence:** Mặt trước và thân lọ hiển thị rõ, không có nhãn dán.

### Ví dụ 3 – `unclear`

- **Question:** “Can you tell what the jar contains?”
- **Response:** “The contents are unclear.”
- **Label:** `unclear`
- **Reason:** Ảnh không cung cấp đủ thông tin để xác định chắc chắn vật chứa bên trong.
- **Evidence:** Phần bên trong lọ không có chi tiết nhận diện rõ ràng để phân biệt các loại chất lỏng.

---

Quy chuẩn này giúp các annotation được tạo theo cùng một cách hiểu, có lý do rõ ràng và có bằng chứng có thể kiểm tra lại.
