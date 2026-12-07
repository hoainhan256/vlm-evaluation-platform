# Bảng so sánh thí nghiệm Detector (D05)

- **Thời điểm tạo:** `2026-12-07T13:48:15.878998+00:00`
- **Số thí nghiệm:** 3

| Thí nghiệm | Mẫu đánh giá | Bắt đúng (TP) | Bỏ sót (FN) | Báo nhầm (FP) | Chưa rõ | Precision | Recall (strict) | F1 (strict) | Tỷ lệ báo nhầm | Tỷ lệ chưa rõ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mock-balanced` | 330 | 43 | 5 | 21 | 28 | 67.19% | 82.69% | 0.7414 | 7.61% | 8.48% |
| `mock-strict` | 330 | 46 | 2 | 60 | 16 | 43.40% | 88.46% | 0.5823 | 21.74% | 4.85% |
| `mock-conservative` | 330 | 25 | 8 | 14 | 68 | 64.10% | 48.08% | 0.5495 | 5.07% | 20.61% |
