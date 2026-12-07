# Báo cáo đánh giá Detector (D05) — `mock-conservative`

- **Thời điểm tạo:** `2026-12-07T13:48:15.785607+00:00`
- **Schema D05:** `1.0`
- **Bộ lọc `detector_id`:** `Tất cả`
- **Quy ước `findings` rỗng:** `uncertain`
- **Ghi chú thí nghiệm:** Thí nghiệm giả lập với profile 'conservative' (dùng để kiểm thử pipeline D05 trước khi nhận đầu ra thật từ D03/D04).

## 1. Tổng hợp kết quả chính (Bắt đúng / Bỏ sót / Báo nhầm / Chưa rõ)

| Hạng mục | Số ca | Ghi chú |
|---|---:|---|
| Tổng mẫu Ground Truth (đã duyệt) | 330 | Từ tập D02 |
| Số mẫu đánh giá hợp lệ | 330 | Đã trừ lỗi kỹ thuật và mẫu thiếu dự đoán |
| **Bắt đúng lỗi (True Positive)** | **25** | GT=`false_premise`, Detector=`contradicted` |
| **Bỏ sót lỗi (False Negative)** | **8** | GT=`false_premise`, Detector=`supported` |
| **Báo nhầm (False Positive)** | **14** | GT=`correct`, Detector=`contradicted` |
| Đúng không báo nhầm (True Negative) | 215 | GT=`correct`, Detector=`supported` |
| **Chưa rõ (Uncertain — tổng)** | **68** | Trong đó: 19 trên ca lỗi, 47 trên ca đúng, 2 khớp GT chưa rõ |
| Báo lỗi / Kết luận đúng trên GT chưa rõ | 0 / 0 | GT=`unclear` nhưng detector kết luận dứt khoát |
| Lỗi kỹ thuật (Technical Error) | 0 | Tách riêng khỏi `uncertain` |
| Thiếu dự đoán (Missing Prediction) | 0 | Mẫu có trong D02 nhưng chưa có trong đầu ra detector |

## 2. Chỉ số định lượng

| Chỉ số | Giá trị | Ý nghĩa |
|---|---:|---|
| Precision (độ chính xác khi báo lỗi) | 64.10% | `TP / (TP + FP)` |
| Recall (trên các ca quyết định dứt khoát) | 75.76% | `TP / (TP + FN)` |
| Recall nghiêm ngặt (tính cả ca chưa rõ) | 48.08% | `TP / Tổng GT false_premise` |
| F1-score (quyết định dứt khoát) | 0.6944 | Trung bình điều hòa Precision & Recall (decided) |
| F1-score (nghiêm ngặt) | 0.5495 | Trung bình điều hòa Precision & Recall (strict) |
| Tỷ lệ báo nhầm (False Alarm Rate) | 5.07% | `FP / Tổng GT correct` |
| Tỷ lệ chưa rõ (Uncertain Rate) | 20.61% | `Uncertain / Tổng mẫu đánh giá hợp lệ` |
| Độ phủ quyết định (Coverage) | 79.39% | Tỷ lệ mẫu detector đưa ra kết luận dứt khoát |
| Độ chính xác 3 lớp (3-class Accuracy) | 73.33% | `(TP + TN + Unclear_matched) / Evaluated` |

## 3. Ma trận nhầm lẫn (Ground Truth × Detector)

| Ground Truth \ Detector | `correct` (`supported`) | `false_premise` (`contradicted`) | `unclear` (`uncertain`) |
|---|---:|---:|---:|
| `correct` | 215 | 14 | 47 |
| `false_premise` | 8 | 25 | 19 |
| `unclear` | 0 | 0 | 2 |

## 4. Kết quả theo từng Benchmark

| Benchmark | Tổng GT | Bắt đúng (TP) | Bỏ sót (FN) | Báo nhầm (FP) | Đúng (TN) | Chưa rõ | Precision | Recall (strict) | F1 (strict) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `HallusionBench` | 14 | 3 | 3 | 0 | 5 | 3 | 100.00% | 37.50% | 0.5455 |
| `MMHal-Bench` | 48 | 5 | 0 | 4 | 28 | 11 | 55.56% | 62.50% | 0.5883 |
| `POPE` | 268 | 17 | 5 | 10 | 182 | 54 | 62.96% | 47.22% | 0.5397 |

## 5. Chẩn đoán ghép dữ liệu (Join Diagnostics)

- Tổng số dự đoán đã đọc: **330**
- Số dự đoán khớp Ground Truth: **330**
- Số dự đoán dư (không có trong tập GT): **0**
- Số mẫu ghép qua fallback `sample_id`: **0**

Xem bảng chi tiết từng mẫu tại `per_sample_results.csv` và bộ ví dụ đối chiếu nhóm tại `review_examples.md`.
