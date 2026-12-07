# Báo cáo đánh giá Detector (D05) — `mock-strict`

- **Thời điểm tạo:** `2026-12-07T13:48:15.583351+00:00`
- **Schema D05:** `1.0`
- **Bộ lọc `detector_id`:** `Tất cả`
- **Quy ước `findings` rỗng:** `uncertain`
- **Ghi chú thí nghiệm:** Thí nghiệm giả lập với profile 'strict' (dùng để kiểm thử pipeline D05 trước khi nhận đầu ra thật từ D03/D04).

## 1. Tổng hợp kết quả chính (Bắt đúng / Bỏ sót / Báo nhầm / Chưa rõ)

| Hạng mục | Số ca | Ghi chú |
|---|---:|---|
| Tổng mẫu Ground Truth (đã duyệt) | 330 | Từ tập D02 |
| Số mẫu đánh giá hợp lệ | 330 | Đã trừ lỗi kỹ thuật và mẫu thiếu dự đoán |
| **Bắt đúng lỗi (True Positive)** | **46** | GT=`false_premise`, Detector=`contradicted` |
| **Bỏ sót lỗi (False Negative)** | **2** | GT=`false_premise`, Detector=`supported` |
| **Báo nhầm (False Positive)** | **60** | GT=`correct`, Detector=`contradicted` |
| Đúng không báo nhầm (True Negative) | 204 | GT=`correct`, Detector=`supported` |
| **Chưa rõ (Uncertain — tổng)** | **16** | Trong đó: 4 trên ca lỗi, 12 trên ca đúng, 0 khớp GT chưa rõ |
| Báo lỗi / Kết luận đúng trên GT chưa rõ | 1 / 1 | GT=`unclear` nhưng detector kết luận dứt khoát |
| Lỗi kỹ thuật (Technical Error) | 0 | Tách riêng khỏi `uncertain` |
| Thiếu dự đoán (Missing Prediction) | 0 | Mẫu có trong D02 nhưng chưa có trong đầu ra detector |

## 2. Chỉ số định lượng

| Chỉ số | Giá trị | Ý nghĩa |
|---|---:|---|
| Precision (độ chính xác khi báo lỗi) | 43.40% | `TP / (TP + FP)` |
| Recall (trên các ca quyết định dứt khoát) | 95.83% | `TP / (TP + FN)` |
| Recall nghiêm ngặt (tính cả ca chưa rõ) | 88.46% | `TP / Tổng GT false_premise` |
| F1-score (quyết định dứt khoát) | 0.5974 | Trung bình điều hòa Precision & Recall (decided) |
| F1-score (nghiêm ngặt) | 0.5823 | Trung bình điều hòa Precision & Recall (strict) |
| Tỷ lệ báo nhầm (False Alarm Rate) | 21.74% | `FP / Tổng GT correct` |
| Tỷ lệ chưa rõ (Uncertain Rate) | 4.85% | `Uncertain / Tổng mẫu đánh giá hợp lệ` |
| Độ phủ quyết định (Coverage) | 95.15% | Tỷ lệ mẫu detector đưa ra kết luận dứt khoát |
| Độ chính xác 3 lớp (3-class Accuracy) | 75.76% | `(TP + TN + Unclear_matched) / Evaluated` |

## 3. Ma trận nhầm lẫn (Ground Truth × Detector)

| Ground Truth \ Detector | `correct` (`supported`) | `false_premise` (`contradicted`) | `unclear` (`uncertain`) |
|---|---:|---:|---:|
| `correct` | 204 | 60 | 12 |
| `false_premise` | 2 | 46 | 4 |
| `unclear` | 1 | 1 | 0 |

## 4. Kết quả theo từng Benchmark

| Benchmark | Tổng GT | Bắt đúng (TP) | Bỏ sót (FN) | Báo nhầm (FP) | Đúng (TN) | Chưa rõ | Precision | Recall (strict) | F1 (strict) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `HallusionBench` | 14 | 6 | 2 | 2 | 4 | 0 | 75.00% | 75.00% | 0.7500 |
| `MMHal-Bench` | 48 | 7 | 0 | 9 | 29 | 1 | 43.75% | 87.50% | 0.5833 |
| `POPE` | 268 | 33 | 0 | 49 | 171 | 15 | 40.24% | 91.67% | 0.5593 |

## 5. Chẩn đoán ghép dữ liệu (Join Diagnostics)

- Tổng số dự đoán đã đọc: **330**
- Số dự đoán khớp Ground Truth: **330**
- Số dự đoán dư (không có trong tập GT): **0**
- Số mẫu ghép qua fallback `sample_id`: **0**

Xem bảng chi tiết từng mẫu tại `per_sample_results.csv` và bộ ví dụ đối chiếu nhóm tại `review_examples.md`.
