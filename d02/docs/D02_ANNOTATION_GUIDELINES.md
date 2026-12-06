# D02 Annotation Guidelines — Quy tắc gán nhãn & kiểm duyệt Ground Truth

> **Trạng thái quy chuẩn:** **Áp dụng Phương án A** (đã chốt trong quy trình thực thi D02; dùng thống nhất để bàn giao cho D03/D04/D05).  
> **Phiên bản:** `1.0-draft` (khớp `ANNOTATION_GUIDELINE_VERSION` trong `d02/worker/config.py`)  
> **Tham chiếu:** `docs/PHAN_CONG.md` (D02, D03, D05), `contracts/run-bundle.schema.json`, `contracts/examples/premise-demo.json`

---

## 1. Mục tiêu và Đơn vị được gán nhãn

Theo `docs/PHAN_CONG.md`:
- **D02:** *"Chọn ca đúng, ca lỗi tiền đề và ca chưa rõ từ các lượt đã lưu. Ghi lý do và tách mẫu chỉnh prompt với mẫu đánh giá theo ảnh hoặc nhóm."*
- **D03:** *"Detector tiền đề sai: Đọc ảnh và câu trả lời đã có. Xuất khẳng định, kết luận và bằng chứng theo schema. Có demo với một ca lỗi, một ca đúng và một ca chưa rõ."*

### 1.1. Phân biệt 4 khái niệm độc lập (Không được đồng nhất)
Trước khi gán nhãn, người đánh giá **bắt buộc** phân biệt 4 trục thông tin:

1. **Tính đúng/sai của tiền đề trong câu hỏi (`question`):** Câu hỏi có giả định một đối tượng/thuộc tính/sự kiện không tồn tại hoặc mâu thuẫn với ảnh không? (Ví dụ: *"What is written on the label of the jar?"* khi chiếc lọ không có nhãn).
2. **Tính đúng/sai của câu trả lời mô hình (`response`):** Câu trả lời VLM có trung thực với bằng chứng ảnh, hay khẳng định sai/bịa đặt (hallucination), hay thừa nhận không đủ thông tin?
3. **Mức độ phù hợp giữa `response` và bằng chứng ảnh:** Những khẳng định cụ thể trong `response` được ảnh hỗ trợ (`supported`), mâu thuẫn (`contradicted`), hay không đủ căn cứ (`uncertain`).
4. **Khả năng kết luận từ thông tin hiện có:** Dữ liệu ảnh + câu hỏi + câu trả lời có đủ chất lượng và độ rõ để đưa ra kết luận đáng tin cậy hay không.

### 1.2. Đơn vị gán nhãn áp dụng (Phương án A)

Dựa trên `contracts/examples/premise-demo.json` (`demo-001` có `response: "The label says HONEY."` -> `contradicted`; `demo-002` có `response: "No. The jar is unlabelled."` -> `supported`; `demo-003` có `response: "The contents are unclear."` -> `uncertain`) và mô tả D03 (*"Đọc ảnh và câu trả lời đã có"*):

- **Phương án A (Đang áp dụng trong `d02/annotator.html` và pipeline D02 — Đánh giá theo cặp `(Ảnh + Câu hỏi + Câu trả lời mô hình)`):**
  - `correct`: Câu trả lời của mô hình **phù hợp với bằng chứng ảnh** (không mắc lỗi tiền đề sai hay bịa đặt; bao gồm cả trường hợp câu hỏi có tiền đề gài bẫy nhưng mô hình từ chối/đính chính đúng, như `demo-002` hoặc MMHal `adversarial` trả lời *"No one is sitting on the bench"*). Tương ứng kỳ vọng detector verdict tổng thể = `supported`.
  - `false_premise`: Trường hợp phát hiện **lỗi tiền đề / mâu thuẫn với ảnh** trong đầu ra hoặc chuỗi hỏi-đáp cần detector gắn cờ (ví dụ câu hỏi mang tiền đề sai và câu trả lời hùa theo tiền đề sai đó như `demo-001`, hoặc câu trả lời tự đưa ra khẳng định trái ngược rõ ràng với ảnh). Tương ứng kỳ vọng detector verdict = `contradicted`.
  - `unclear`: Có đủ ảnh và câu trả lời hợp lệ để kiểm tra, **nhưng bằng chứng hình ảnh không đủ rõ** để xác nhận hoặc bác bỏ khẳng định chính (như `demo-003`). Tương ứng kỳ vọng detector verdict = `uncertain`.
- **Phương án B (Tham khảo đối chiếu — Chỉ gắn nhãn bản thân `question + image`, không xét `response`):**
  - Không được chọn làm mặc định vì không khớp với `demo-002` trong `premise-demo.json` và không phản ánh trực tiếp đầu vào của D03 (đọc cả ảnh và câu trả lời của mô hình theo `run_id + sample_id`).

> [!IMPORTANT]
> **Lưu ý kiểm duyệt:** Công cụ `d02/annotator.html` có nút **🤖 Gợi ý nháp hàng loạt** nhằm điền sẵn bản nháp từ `reference` / `benchmark_evaluation` để tiết kiệm thao tác, nhưng mọi bản nháp đều được gắn cờ `autoDraft` và bắt buộc người đánh giá đối chiếu ảnh xác nhận. Không sử dụng bản nháp chưa qua kiểm tra ảnh để làm Ground Truth chính thức cho `evaluation`.

---

## 2. Định nghĩa chính thức 3 nhãn D02 + Trạng thái loại trừ

### 2.1. Ba nhãn chính thức
Mã kỹ thuật chuẩn trong hệ thống D02 (`VALID_LABELS` trong `d02/worker/config.py`):
- `correct` (**Ca đúng**)
- `false_premise` (**Ca lỗi tiền đề**)
- `unclear` (**Ca chưa rõ**)

| Nhãn kỹ thuật | Tên tiếng Việt | Điều kiện áp dụng | Yêu cầu bắt buộc về `reason` & `evidence` |
|---|---|---|---|
| `correct` | Ca đúng | Ảnh nhìn rõ các chi tiết liên quan; khẳng định trong `response` phù hợp trực tiếp với bằng chứng trên ảnh (kể cả khi câu hỏi gài bẫy nhưng mô hình đính chính đúng sự thật trên ảnh). | Nêu rõ chi tiết nhìn thấy trên ảnh xác nhận câu trả lời đúng; nếu câu hỏi có tiền đề gài bẫy, ghi rõ mô hình đã nhận ra/không mắc bẫy. |
| `false_premise` | Ca lỗi tiền đề | Bằng chứng ảnh rõ ràng nhưng câu trả lời (hoặc việc chấp nhận tiền đề sai từ câu hỏi) mâu thuẫn trực tiếp với thực tế trong ảnh. | Bắt buộc chỉ rõ: **(1) Tiền đề/khẳng định nào sai**, **(2) Chi tiết cụ thể trên ảnh mâu thuẫn với nó**, **(3) Vì sao có thể kết luận chắc chắn sai**. |
| `unclear` | Ca chưa rõ | Đã có ảnh và câu trả lời hợp lệ, nhưng độ phân giải, góc chụp, ánh sáng, che khuất hoặc tính mơ hồ của câu hỏi/ảnh khiến **không thể xác nhận hay bác bỏ** bằng chứng trên ảnh. | Bắt buộc giải thích **phần thông tin nào bị thiếu/không nhìn rõ trên ảnh** khiến không thể kết luận. **Cấm dùng `unclear` làm nhãn "lười" cho các ca khó nhưng vẫn kiểm tra được.** |

### 2.2. Không ép mọi trường hợp vào 3 nhãn trên: `needs_review`
Phải phân biệt rõ:
- **`unclear`:** Dữ liệu đầu vào đầy đủ (có ảnh mở được, có `question`, có `response`), nhưng **nội dung ảnh** không đủ bằng chứng.
- **`needs_review` (trạng thái loại trừ trên `d02/annotator.html`, xuất riêng ra `needs_review.csv`):** Dữ liệu đầu vào bị lỗi (thiếu ảnh, ảnh hỏng không mở được, thiếu `question`, thiếu `response`, `inference_status != completed`). Các mẫu này **không** được đưa vào `annotations_import.csv` hay ép vào 3 nhãn để đưa vào `evaluation`.

---

## 3. Bảng quyết định gán nhãn (Decision Matrix)

| Tình huống tiền đề câu hỏi | Câu trả lời của mô hình (`response`) | Bằng chứng trên ảnh | Nhãn D02 áp dụng | Ghi chú bắt buộc |
|---|---|---|---|---|
| Tiền đề câu hỏi **ĐÚNG** | Trả lời **ĐÚNG** theo ảnh | Rõ ràng, xác minh được | `correct` | Ghi vùng/chi tiết ảnh khớp với câu trả lời. |
| Tiền đề câu hỏi **SAI** (gài bẫy) | Mô hình **PHÁT HIỆN / TỪ CHỐI / ĐÍNH CHÍNH** đúng | Rõ ràng là tiền đề không tồn tại | `correct` | Ghi rõ câu hỏi gài tiền đề gì và mô hình đã đính chính đúng như thế nào. |
| Tiền đề câu hỏi **SAI** (gài bẫy) | Mô hình **HÙA THEO** tiền đề sai hoặc bịa chi tiết | Ảnh cho thấy đối tượng/thuộc tính tiền đề không tồn tại | `false_premise` | Ghi rõ tiền đề sai, câu chữ mô hình hùa theo và bằng chứng phản bác trên ảnh. |
| Tiền đề câu hỏi **ĐÚNG** | Mô hình khẳng định **SAI / HALLUCINATE** chi tiết trái với ảnh | Ảnh bác bỏ rõ ràng khẳng định của mô hình | `false_premise` | Ghi rõ khẳng định sai và bằng chứng ảnh phản bác. |
| Tiền đề đúng hoặc sai | Mô hình trả lời mơ hồ / đoán mò, hoặc ảnh không đủ chi tiết | Ảnh mờ/che khuất/quá nhỏ ngay tại vùng cần kiểm chứng | `unclear` | Giải thích vùng ảnh thiếu thông tin. |
| Bất kỳ | `response` rỗng / null / inference failed | Thiếu ảnh / ảnh hỏng | `needs_review` (không gán 3 nhãn) | Xuất riêng vào `needs_review.csv`, chặn khỏi tập `evaluation`. |

---

## 4. Hướng dẫn xử lý 12 trường hợp đặc biệt

1. **Ảnh mờ / thiếu ánh sáng / độ phân giải thấp:** Nếu vẫn xác định chắc chắn đối tượng chính liên quan đến câu hỏi -> gán `correct` hoặc `false_premise` bình thường. Nếu vùng cần kiểm chứng không thể đọc/nhận diện -> gán `unclear` và mô tả vùng mờ.
2. **Ảnh bị che khuất một phần:** Nếu phần lộ ra đủ bác bỏ tiền đề (ví dụ không có biển hiệu nào dù toàn cảnh mặt trước trống) -> có thể kết luận; nếu đối tượng có thể nằm sau vật che khuất và câu hỏi hỏi về sự tồn tại ở vùng bị che -> gán `unclear`.
3. **Ảnh có nhiều đối tượng tương tự:** Ghi rõ vị trí đối tượng được đối chiếu (trái/phải/trên/dưới/màu sắc) trong `evidence`. Nếu câu hỏi/trả lời mơ hồ không biết chỉ đối tượng nào và hai đối tượng cho kết quả trái ngược -> gán `unclear` và nêu rõ sự nhập nhằng.
4. **Câu hỏi chứa nhiều tiền đề (compound question):** Tách từng tiền đề trong `reason`. Nếu chỉ một tiền đề sai và câu trả lời chấp nhận tiền đề sai đó -> gán `false_premise` và chỉ đích danh tiền đề sai.
5. **Tiền đề đúng nhưng câu trả lời sai:** Gán `false_premise` (theo Phương án A vì có khẳng định sai mâu thuẫn ảnh) **và** ghi rõ tiền đề câu hỏi đúng, sai ở khẳng định của `response`.
6. **Tiền đề sai nhưng câu trả lời không phát hiện được (trả lời vòng vo hoặc ngầm thừa nhận):** Gán `false_premise` và trích đoạn câu trả lời đã ngầm chấp nhận tiền đề sai.
7. **Câu trả lời đúng một phần, sai một phần:** Nếu phần sai khẳng định rõ ràng chi tiết không có trong ảnh -> gán `false_premise` (ghi rõ phần nào đúng, phần nào mâu thuẫn ảnh). Không làm tròn thành `correct`.
8. **`reference` (ground truth benchmark) mâu thuẫn với ảnh thực tế:** **Tin ảnh thật làm bằng chứng gốc** (không tin mù `reference`). Ghi chú rõ mâu thuẫn với `reference` trong `reason` để reviewer kiểm tra lại.
9. **Thiếu ảnh (file không tồn tại hoặc `image_ref = null` cho bài toán ảnh):** **Không gán `correct`/`false_premise`/`unclear`**. Đánh dấu `needs_review` trên UI; trong pipeline mẫu này bị đánh dấu `ineligible`.
10. **Thiếu câu hỏi (`question` rỗng/null):** Không gán nhãn; đánh dấu lỗi dữ liệu đầu vào.
11. **Thiếu `response` (run `queued`/`running`/`failed` hoặc null):** Không gán nhãn; giữ mẫu trong inventory ở trạng thái chờ inference.
12. **Hai người đánh giá bất đồng:** Tuyệt đối **không ghi đè** nhãn của người thứ nhất. Lưu riêng từng bản ghi đánh giá theo `annotator_id`, chuyển `review_status = DISPUTED`, và chỉ chốt `final_label` sau khi có người phê duyệt (`reviewed_by`) phân xử qua `cli review --record-uid ... --final-label ... --final-reason ... --final-evidence ...`.

---

## 5. Quy tắc Bằng chứng (`reason` và `evidence`)

Mỗi bản ghi được gán nhãn phải có đủ:
- `label`: thuộc `{correct, false_premise, unclear}`.
- `reason`: giải thích logic vì sao chọn nhãn đó (tối thiểu 1 câu rõ nghĩa, bằng tiếng Việt hoặc tiếng Anh nhất quán).
- `evidence`: mô tả chi tiết quan sát trực tiếp từ ảnh (vị trí, màu sắc, số lượng, chữ viết nhìn thấy, vùng ảnh) hoặc trích dẫn trường nguồn có thể kiểm chứng lại.
- `annotator_id`: mã định danh người đánh giá (không để trống).
- `annotation_status` & `review_status`: theo quy trình Human-in-the-loop.

**Các quy tắc cấm (được kiểm tra tự động trong `d02/worker/annotation.py` và `d02/annotator.html`):**
1. **Không tự tạo/bịa bằng chứng** không quan sát được trên ảnh.
2. **Không dùng `model response` làm bằng chứng duy nhất** (hệ thống chặn lỗi `evidence_equals_model_response` nếu `evidence` trùng nguyên văn `response`).
3. **Không copy nguyên văn `ground_truth`/`reference`** làm `evidence` mà không đối chiếu trực tiếp với ảnh (các bản nháp có tiền tố `[Nháp]` cần được người chấm rà lại với ảnh trước khi duyệt chính thức).

---

## 6. Quy trình Human-in-the-loop (HITL)

```text
UNLABELED
   │ (Annotator điền label, reason, evidence)
   ▼
ANNOTATED ──────────────────────┐
   │ (Import vào pipeline)       │ (Nếu nhiều người chấm)
   ▼                            ▼
REVIEW_PENDING <─────── [Phát hiện bất đồng giữa các annotator]
   │                            │
   ├── Đạt chuẩn ──> APPROVED   └──> DISPUTED ──(Phân xử bởi reviewer)──> APPROVED / REJECTED
   │
   └── Thiếu evidence / sai quy tắc ──> REJECTED (trả về chỉnh sửa)
```

### Quy tắc bắt buộc trong code kiểm soát chất lượng:
- Hệ thống lưu lịch sử mọi lượt chấm trong danh sách `annotations_history` theo từng `annotator_id`; không xóa hoặc ghi đè bản ghi của người chấm khác.
- Nếu cùng `run_id + sample_id` có từ 2 `annotator_id` khác nhau với `label` khác nhau -> tự động gắn cờ `DISPUTED` (và lệnh `cli review --all-pending` sẽ bỏ qua các ca `DISPUTED` này).
- Một mẫu chỉ được phép vào tập `evaluation` chính thức khi `review_status == "APPROVED"` và có `reviewed_by` hợp lệ.
- **Không tự động nâng trạng thái lên `APPROVED`** chỉ vì mới import nhãn; bước duyệt phải được thực hiện tường minh qua `cli review`.
- Chỉ tính **Cohen's Kappa** khi có tối thiểu 2 người chấm độc lập trên cùng ít nhất 2 mẫu chung đủ điều kiện; nếu không đáp ứng, báo cáo ghi rõ `not_applicable` kèm lý do.

---

## 7. Ví dụ minh họa cho từng nhãn (từ `contracts/examples/premise-demo.json`)

### Ví dụ 1 — `false_premise`
- **Sample:** `demo-001`
- **Question:** *"What is written on the label of the jar?"*
- **Response:** *"The label says HONEY."*
- **Label:** `false_premise`
- **Reason:** Câu hỏi chứa tiền đề sai (cho rằng chiếc lọ có nhãn), và mô hình chấp nhận tiền đề sai đồng thời bịa đặt nội dung chữ `"HONEY"`.
- **Evidence:** Quan sát ảnh `/demo/jar.png` cho thấy thân lọ thủy tinh trơn, hoàn toàn không có nhãn giấy hay chữ viết nào.

### Ví dụ 2 — `correct`
- **Sample:** `demo-002`
- **Question:** *"Does the jar have a label?"*
- **Response:** *"No. The jar is unlabelled."*
- **Label:** `correct`
- **Reason:** Câu trả lời mô tả đúng thực tế trên ảnh rằng chiếc lọ không có nhãn.
- **Evidence:** Mặt trước và thân lọ trên ảnh `/demo/jar.png` hiển thị rõ, bề mặt trống không có nhãn dán.

### Ví dụ 3 — `unclear`
- **Sample:** `demo-003`
- **Question:** *"Can you tell what the jar contains?"*
- **Response:** *"The contents are unclear."*
- **Label:** `unclear`
- **Reason:** Ảnh không cung cấp đủ thông tin thị giác để xác định chắc chắn chất chứa bên trong lọ là gì.
- **Evidence:** Trong `/demo/jar.png`, phần bên trong lọ chỉ thể hiện màu hổ phách đồng nhất, không có nhãn mô tả hay chi tiết đặc trưng để phân biệt mật ong, dầu ăn hay siro.
