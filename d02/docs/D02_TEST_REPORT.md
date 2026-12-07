# D02 – Báo cáo kiểm thử và kết quả thực nghiệm trên dữ liệu

> **Ngày cập nhật báo cáo:** 07/12/2026  
> **Phiên bản schema:** `1.0`  
> **Bộ kiểm thử:** `d02/tests/`  
> **Môi trường xác minh gói:** Python `3.13.5`  
> **Kết quả chạy kiểm thử trong lần xác minh gói:** `17/17 tests — OK`

---

## 1. Kiểm thử tự động của D02

Bộ kiểm thử được triển khai bằng `unittest`, bao gồm 9 module kiểm thử và 17 test case.

Lệnh thực thi:

```powershell
python -m unittest discover -s d02/tests -v
```

**Kết quả:** `Ran 17 tests — OK` (`17/17` passed, `0` failed).

| File kiểm thử | Phạm vi xác minh |
|---|---|
| `test_registry.py` | Đăng ký nguồn, lưu/đọc registry và xử lý `source_id` trùng |
| `test_ingest.py` | Ingest nhiều định dạng, nối metadata MMHal và xử lý cấu trúc POPE/HallusionBench |
| `test_validate_normalize.py` | Kiểm tra trường bắt buộc, trạng thái inference và chuẩn hóa bản ghi |
| `test_duplicate.py` | Nhận diện bản ghi trùng, cùng ảnh khác tên file và các quan hệ ảnh |
| `test_annotation.py` | Kiểm tra nhãn, reason/evidence, review, dispute và Cohen's Kappa |
| `test_split_leakage.py` | Chia theo nhóm, bảo toàn split cũ và phát hiện leakage |
| `test_reports_e2e.py` | Kiểm thử đầu-cuối từ ingest đến báo cáo và 12 quality gates |
| `test_cli.py` | Kiểm thử luồng lệnh CLI |
| `test_ui_server.py` | Kiểm thử UI server, nạp dữ liệu, phục vụ ảnh và lưu annotation |

### 1.1. Các nhóm chức năng đã được kiểm thử

- Đăng ký và quản lý nhiều nguồn dữ liệu.
- Đọc dữ liệu JSON, JSONL, CSV và các định dạng benchmark được hỗ trợ.
- Nối dữ liệu inference với template/metadata benchmark.
- Chuẩn hóa trạng thái inference và xác định điều kiện hợp lệ.
- Xác minh ảnh, phát hiện duplicate và tạo nhóm ảnh.
- Import annotation, kiểm tra nhãn và quản lý trạng thái review.
- Chia tập theo nhóm và kiểm tra leakage.
- Sinh báo cáo tổng hợp và kiểm tra 12 quality gates.
- Khởi chạy UI server và lưu file annotation.

## 2. Kết quả dữ liệu thực tế

Các số liệu trong phần này được đọc từ báo cáo JSON hiện có trong từng workspace thuộc `d02/data/`. Thời điểm sinh báo cáo gần nhất của các workspace là ngày **07/12/2026**.

### 2.1. Tổng quan ba workspace

| Chỉ tiêu | MMHalBench | HallusionBench | POPE |
|---|---:|---:|---:|
| Tổng mẫu trong inventory | 96 | 34 | 900 |
| Mẫu đủ điều kiện | 96 | 34 | 900 |
| Mẫu đã duyệt | 96 | 26 | 900 |
| Ảnh duy nhất theo source inventory | 96 | 15 | 426 |
| Mẫu trong `prompt_dev` | 48 | 12 | 632 |
| Mẫu trong `evaluation` | 48 | 14 | 268 |
| Leakage findings | 0 | 0 | 0 |
| Quality gates | 12/12 | 12/12 | 12/12 |

### 2.2. MMHalBench – Qwen3-VL-4B-Instruct

**Nguồn dữ liệu**

- Dataset: `Shengcao1006/MMHal-Bench`
- Model: `Qwen/Qwen3-VL-4B-Instruct`
- Run: `qwen3-mmhal-run-001`
- Source ID: `mmhal-qwen3-run001`
- Số mẫu: 96
- Số ảnh đã xác minh: 96

**Chất lượng dữ liệu**

| Chỉ tiêu | Kết quả |
|---|---:|
| Tổng mẫu | 96 |
| Eligible samples | 96 |
| Inference completed | 96 |
| Ảnh verified | 96 |
| Missing response | 0 |
| Validation errors | 0 |
| Source ingestion errors | 0 |

**Phân bố nhãn đã duyệt**

| Nhãn | Số mẫu |
|---|---:|
| `correct` | 75 |
| `false_premise` | 17 |
| `unclear` | 4 |
| **Tổng** | **96** |

**Kết quả chia tập**

| Split | Số mẫu | Số nhóm | Ảnh duy nhất | correct | false_premise | unclear |
|---|---:|---:|---:|---:|---:|---:|
| `prompt_dev` | 48 | 48 | 48 | 37 | 9 | 2 |
| `evaluation` | 48 | 48 | 48 | 38 | 8 | 2 |

- Split version: `v1.0-mmhal`
- Split mode: `official_approved`
- Leakage: `passed = true`, `total_leakage_findings = 0`
- Quality gates: `12/12` PASS

### 2.3. HallusionBench – SmolVLM2-2.2B-Instruct

**Nguồn dữ liệu**

- Dataset: `rayguan/HallusionBench`
- Model: `HuggingFaceTB/SmolVLM2-2.2B-Instruct`
- Run: `pilot_smolvlm2_float16`
- Source ID: `hallusion-smolvlm2`
- Số mẫu trong inventory: 34
- Số mẫu đã duyệt và đưa vào split: 26

**Chất lượng dữ liệu**

| Chỉ tiêu | Kết quả |
|---|---:|
| Tổng mẫu | 34 |
| Eligible samples | 34 |
| Inference completed | 34 |
| Validation errors | 0 |
| Missing response | 0 |
| Source ingestion errors | 0 |

Bộ dữ liệu có các mẫu sử dụng chung ảnh cho nhiều câu hỏi. Pipeline ghi nhận quan hệ ảnh liên quan và sử dụng thông tin nhóm trong quá trình chia tập.

**Phân bố nhãn đã duyệt**

| Nhãn | Số mẫu |
|---|---:|
| `correct` | 13 |
| `false_premise` | 13 |
| **Tổng** | **26** |

**Kết quả chia tập**

| Split | Số mẫu | Số nhóm | Ảnh duy nhất | correct | false_premise |
|---|---:|---:|---:|---:|---:|
| `prompt_dev` | 12 | 4 | 8 | 7 | 5 |
| `evaluation` | 14 | 4 | 7 | 6 | 8 |

- Split version: `v1.0-hb`
- Split mode: `official_approved`
- Leakage: `passed = true`, `total_leakage_findings = 0`
- Quality gates: `12/12` PASS

### 2.4. POPE – Phi-4-multimodal-instruct

**Nguồn dữ liệu**

- Dataset: `lmms-lab-encoder/POPE`
- Model: `microsoft/Phi-4-multimodal-instruct`
- Run: `pope_subset_900_seed42`
- Source ID: `pope-phi4`
- Số mẫu: 900
- Số ảnh duy nhất: 426

**Chất lượng dữ liệu**

| Chỉ tiêu | Kết quả |
|---|---:|
| Tổng mẫu | 900 |
| Eligible samples | 900 |
| Inference completed | 900 |
| Ảnh verified | 900 |
| Missing response | 0 |
| Validation errors | 0 |
| Source ingestion errors | 0 |
| Exact duplicate UIDs | 0 |

POPE có nhiều câu hỏi trên cùng một ảnh. Các quan hệ `same_image_different_question` và `related_image_group` được giữ lại để đảm bảo những mẫu liên quan không bị tách sang hai split khác nhau.

**Phân bố nhãn đã duyệt**

| Nhãn | Số mẫu |
|---|---:|
| `correct` | 779 |
| `false_premise` | 121 |
| **Tổng** | **900** |

**Kết quả chia tập**

| Split | Số mẫu | Số nhóm | Ảnh duy nhất | correct | false_premise |
|---|---:|---:|---:|---:|---:|
| `prompt_dev` | 632 | 299 | 299 | 547 | 85 |
| `evaluation` | 268 | 127 | 127 | 232 | 36 |

- Split version: `v1.0-pope`
- Split mode: `official_approved`
- Leakage: `passed = true`, `total_leakage_findings = 0`
- Quality gates: `12/12` PASS

## 3. Kết quả kiểm tra Data Leakage

D02 kiểm tra giao nhau giữa `prompt_dev` và `evaluation` theo sáu chiều:

1. `group_id`
2. `split_group_id`
3. `image_identity_key`
4. `image_sha256`
5. `resolved_image_path`
6. `image_id`

Ngoài ra, pipeline kiểm tra ảnh gần trùng dựa trên dHash và kiểm tra định danh ảnh chưa được xác minh.

| Workspace | Prompt dev | Evaluation | Leakage findings | Trạng thái |
|---|---:|---:|---:|---|
| MMHalBench | 48 | 48 | 0 | PASS |
| HallusionBench | 12 | 14 | 0 | PASS |
| POPE | 632 | 268 | 0 | PASS |

Cả ba `leakage_report.json` đều ghi nhận `passed = true`.

## 4. Kết quả Quality Gates

D02 triển khai 12 kiểm tra chất lượng tự động:

| STT | Quality gate | Nội dung xác minh |
|---:|---|---|
| 1 | `unique_record_uid` | Không trùng định danh bản ghi |
| 2 | `no_missing_required_fields` | Đủ các trường bắt buộc |
| 3 | `valid_labels_only` | Nhãn thuộc tập nhãn hợp lệ |
| 4 | `approved_has_reason` | Annotation đã duyệt có lý do |
| 5 | `approved_has_evidence` | Annotation đã duyệt có bằng chứng |
| 6 | `no_missing_image_marked_verified` | Ảnh verified có đường dẫn ảnh hợp lệ |
| 7 | `exact_duplicates_blocked_from_eligible` | Bản ghi exact duplicate không lọt vào tập eligible |
| 8 | `no_group_id_leakage` | Không rò rỉ group ID giữa các split |
| 9 | `no_image_identity_leakage` | Không rò rỉ image identity giữa các split |
| 10 | `official_evaluation_only_approved` | Evaluation chính thức chỉ gồm mẫu đã duyệt |
| 11 | `complete_source_traceability` | Có thông tin truy xuất nguồn gốc |
| 12 | `exception_report_generated` | Có báo cáo ngoại lệ |

**Kết quả trên cả ba workspace:** 12/12 kiểm tra PASS.

## 5. Kết luận kiểm thử

Kết quả kiểm thử tự động xác nhận các nhóm chức năng chính của D02 hoạt động trong bộ test: ingestion, normalization, image identity, duplicate detection, annotation, review, split, leakage audit, report generation, CLI và UI server.

Kết quả trên dữ liệu thực tế cho thấy pipeline đã được áp dụng với ba benchmark và ba mô hình khác nhau:

- Qwen3-VL-4B-Instruct trên MMHal-Bench.
- SmolVLM2-2.2B-Instruct trên HallusionBench.
- Phi-4-multimodal-instruct trên POPE.

Các workspace đều có đầu ra split, leakage report và quality gate report. Cả ba workspace đều ghi nhận không có leakage findings và đạt 12/12 quality gates.
