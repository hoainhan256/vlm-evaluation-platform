# Báo cáo đánh giá Detector (D05) — `mock-balanced`

- **Thời điểm tạo:** `2026-12-07T13:48:14.931572+00:00`
- **Schema D05:** `1.0`
- **Bộ lọc `detector_id`:** `Tất cả`
- **Quy ước `findings` rỗng:** `uncertain`
- **Ghi chú thí nghiệm:** Thí nghiệm giả lập với profile 'balanced' (dùng để kiểm thử pipeline D05 trước khi nhận đầu ra thật từ D03/D04).

## 1. Tổng hợp kết quả chính (Bắt đúng / Bỏ sót / Báo nhầm / Chưa rõ)

| Hạng mục | Số ca | Ghi chú |
|---|---:|---|
| Tổng mẫu Ground Truth (đã duyệt) | 330 | Từ tập D02 |
| Số mẫu đánh giá hợp lệ | 330 | Đã trừ lỗi kỹ thuật và mẫu thiếu dự đoán |
| **Bắt đúng lỗi (True Positive)** | **43** | GT=`false_premise`, Detector=`contradicted` |
| **Bỏ sót lỗi (False Negative)** | **5** | GT=`false_premise`, Detector=`supported` |
| **Báo nhầm (False Positive)** | **21** | GT=`correct`, Detector=`contradicted` |
| Đúng không báo nhầm (True Negative) | 232 | GT=`correct`, Detector=`supported` |
| **Chưa rõ (Uncertain — tổng)** | **28** | Trong đó: 4 trên ca lỗi, 23 trên ca đúng, 1 khớp GT chưa rõ |
| Báo lỗi / Kết luận đúng trên GT chưa rõ | 1 / 0 | GT=`unclear` nhưng detector kết luận dứt khoát |
| Lỗi kỹ thuật (Technical Error) | 0 | Tách riêng khỏi `uncertain` |
| Thiếu dự đoán (Missing Prediction) | 0 | Mẫu có trong D02 nhưng chưa có trong đầu ra detector |

## 2. Chỉ số định lượng

| Chỉ số | Giá trị | Ý nghĩa |
|---|---:|---|
| Precision (độ chính xác khi báo lỗi) | 67.19% | `TP / (TP + FP)` |
| Recall (trên các ca quyết định dứt khoát) | 89.58% | `TP / (TP + FN)` |
| Recall nghiêm ngặt (tính cả ca chưa rõ) | 82.69% | `TP / Tổng GT false_premise` |
| F1-score (quyết định dứt khoát) | 0.7679 | Trung bình điều hòa Precision & Recall (decided) |
| F1-score (nghiêm ngặt) | 0.7414 | Trung bình điều hòa Precision & Recall (strict) |
| Tỷ lệ báo nhầm (False Alarm Rate) | 7.61% | `FP / Tổng GT correct` |
| Tỷ lệ chưa rõ (Uncertain Rate) | 8.48% | `Uncertain / Tổng mẫu đánh giá hợp lệ` |
| Độ phủ quyết định (Coverage) | 91.52% | Tỷ lệ mẫu detector đưa ra kết luận dứt khoát |
| Độ chính xác 3 lớp (3-class Accuracy) | 83.64% | `(TP + TN + Unclear_matched) / Evaluated` |

## 3. Ma trận nhầm lẫn (Ground Truth × Detector)

| Ground Truth \ Detector | `correct` (`supported`) | `false_premise` (`contradicted`) | `unclear` (`uncertain`) |
|---|---:|---:|---:|
| `correct` | 232 | 21 | 23 |
| `false_premise` | 5 | 43 | 4 |
| `unclear` | 0 | 1 | 1 |

## 4. Kết quả theo từng Benchmark

| Benchmark | Tổng GT | Bắt đúng (TP) | Bỏ sót (FN) | Báo nhầm (FP) | Đúng (TN) | Chưa rõ | Precision | Recall (strict) | F1 (strict) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `HallusionBench` | 14 | 7 | 0 | 0 | 5 | 2 | 100.00% | 87.50% | 0.9333 |
| `MMHal-Bench` | 48 | 6 | 1 | 1 | 32 | 7 | 85.71% | 75.00% | 0.8000 |
| `POPE` | 268 | 30 | 4 | 20 | 195 | 19 | 60.00% | 83.33% | 0.6977 |

## 5. Chẩn đoán ghép dữ liệu (Join Diagnostics)

- Tổng số dự đoán đã đọc: **330**
- Số dự đoán khớp Ground Truth: **330**
- Số dự đoán dư (không có trong tập GT): **0**
- Số mẫu ghép qua fallback `sample_id`: **0**

Xem bảng chi tiết từng mẫu tại `per_sample_results.csv` và bộ ví dụ đối chiếu nhóm tại `review_examples.md`.
