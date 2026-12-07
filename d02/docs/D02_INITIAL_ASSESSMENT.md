# D02 Initial Assessment — Kiểm tra hiện trạng Repository & Kiến trúc đề xuất

> **Task:** D02 – Detect – Chuẩn bị tập đối chiếu ảnh  
> **Ngày đánh giá ban đầu:** 2026-12-03 (cập nhật đối chiếu cấu trúc gói `d02/` ngày 2026-12-06)  
> **Môi trường kiểm tra:** Windows, Node.js `v24.14.0`, npm `11.9.0`, Python `3.14.3`

---

## 1. Trạng thái Git & Cấu trúc Repository

### 1.1. Trạng thái Git

- Lệnh `git status`, `git branch -a`, `git log -n 5 --oneline` tại thư mục làm việc trả về `fatal: not a git repository (or any of the parent directories): .git`.
- Thư mục làm việc `vlm-evaluation-platform-work-detect` là bản sao mã nguồn chưa khởi tạo `.git` cục bộ (tên thư mục tương ứng nhánh tích hợp `work/detect`). Khi đưa gói `d02/` vào repo Git của nhóm, cần tuân thủ cả `.gitignore` gốc (`/data/`, `/artifacts/`) lẫn `d02/.gitignore` (`data/`, `artifacts/`, `__pycache__/`, `*.py[cod]`, `.venv/`) để không đưa ảnh thật hoặc kết quả inference nội bộ lên Git.

### 1.2. Cấu trúc thư mục hiện tại của nền tảng

- `apps/api/`: Express 5 REST API (`src/app.js`, `src/contracts.js`, `src/store.js`, `src/seed.js`, `src/server.js`) và unit test (`test/app.test.js`).
- `apps/web/`: Giao diện React 19 + Vite 7 (`src/main.jsx`, `src/styles.css`, `index.html`, `vite.config.js`, `public/demo/jar.png`).
- `contracts/`: Hợp đồng dữ liệu dùng chung (`README.md`, `run-bundle.schema.json`, `examples/premise-demo.json`).
- `docs/`: Tài liệu chung của dự án (`ARCHITECTURE.md`, `PHAN_CONG.md`).
- `worker/`: Gói Python gốc chứa `__init__.py` và `__main__.py` (CLI kiểm tra run-bundle).
- `d02/`: Thư mục độc lập đóng gói toàn bộ thành phần của Task D02 (`worker/`, `annotator.html`, `tests/`, `docs/`, `README.md`, `.gitignore`, cùng `data/` nằm ngoài Git).
- `.github/`: `workflows/ci.yml`, `ISSUE_TEMPLATE/task.yml`, `pull_request_template.md`.
- Gốc repo: `package.json`, `package-lock.json`, `compose.yaml`, `.env.example`, `.gitignore`, `.gitattributes`, `README.md`, `CONTRIBUTING.md`.

### 1.3. Ngôn ngữ, Framework và Phiên bản thực tế

- **Node.js / npm:** Yêu cầu trong `README.md` / `package.json` là Node `>=22.12.0`. Máy hiện có Node `v24.14.0`, npm `11.9.0`.
  - Dependencies API (`apps/api/package.json`): `express ^5.1.0`, `ajv ^8.17.1`, `mongodb ^6.17.0`.
  - Dependencies Web (`apps/web/package.json`): `react ^19.2.0`, `react-dom ^19.2.0`, `vite ^7.2.0`, `@vitejs/plugin-react ^5.1.0`.
  - Sau khi chạy `npm ci` (`171 packages`), `npm test` và `npm run build` đều chạy thành công.
- **Python:** Yêu cầu trong `README.md` / CI là Python `>=3.11`. Máy hiện có Python `3.14.3` (`C:\Python314\python.exe`).
  - Thư viện đã kiểm tra có sẵn trong Python hiện tại: `unittest` (stdlib), `PIL` (Pillow), `numpy`.
  - Thư viện **chưa** cài sẵn: `pytest`, `jsonschema`, `pandas`.
  - Do đó, pipeline D02 được thiết kế dựa trên **Python 3.11+ standard library** làm lõi (không phụ thuộc cứng vào `pandas` hay `jsonschema`), dùng `PIL` theo cơ chế optional (fallback sang kiểm tra header ảnh bằng pure Python khi không có `PIL`), dùng `http.server` của stdlib cho UI cục bộ, và dùng `unittest` để mọi thành viên chạy được ngay.

---

## 2. Phân tích các thành phần và Luồng dữ liệu hiện tại

### 2.1. Luồng dữ liệu hiện hành của nền tảng

1. **Storage / API (`apps/api/src/store.js`, `app.js`):**
   - Hỗ trợ 2 chế độ: `fixture` (đọc `contracts/examples/premise-demo.json`) và `mongo` (collection `run_bundles` trong database `vlm_evaluation`, document `_id = run_id`).
   - API chỉ đọc gồm 4 endpoint:
     - `GET /api/health`
     - `GET /api/runs` (trả summary bỏ mảng `samples`)
     - `GET /api/runs/:runId`
     - `GET /api/runs/:runId/samples/:sampleId`
2. **UI (`apps/web/src/main.jsx`):**
   - Hiển thị danh sách lượt chạy, metrics tổng quan, từng mẫu (`question`, `response`, `reference`, `evaluation`, `findings`).
   - Ảnh chỉ render trực tiếp khi `image_ref` bắt đầu bằng `/demo/`; các giá trị khác hiện placeholder `"Ảnh chưa có bản xem trước"`.
3. **Python Worker (`worker/__main__.py`):**
   - Chạy `python -m worker <bundle.json>`.
   - Đọc một file JSON run-bundle, kiểm tra `schema_version == "1.0"`, phát hiện trùng `sample_id` trong cùng bundle, đối chiếu `progress.outputs` với số mẫu có `status == "completed"`, và in JSON tóm tắt (`run_id`, `source`, `samples`, `outputs`, `findings`).

### 2.2. Hợp đồng dữ liệu `contracts/run-bundle.schema.json`

Schema `1.0` (`additionalProperties: false` ở mọi object cấp cấu trúc trừ `metadata` và `evaluation.result`) quy định:

- Cấp run: `schema_version` (`"1.0"`), `run_id`, `source` (`synthetic_demo | imported | worker`), `model` (`{id, label, revision?}`), `dataset` (`{id, label, revision?}`), `status` (`queued | running | completed | failed`), `progress` (`{requested, outputs}`), `benchmark` (object hoặc `null`), `samples` (mảng).
- Cấp sample:
  - Khóa nhận diện mẫu trong một run: **`run_id + sample_id`**.
  - Bắt buộc có trong mỗi phần tử `samples[]`: `sample_id`, `question`, `image_ref` (`string | null`), `reference` (`string | null`), `metadata` (`object`), `status` (`queued | running | completed | failed`), `response` (`string | null`), `evaluation` (`{protocol, result} | null`), `findings` (mảng). Trường tùy chọn: `error` (`string`).
  - Trong `apps/api/src/contracts.js`, `validateBundle()` còn kiểm tra:
    - Không trùng `sample_id` trong cùng bundle.
    - `(sample.status === 'completed') === (sample.response !== null)`.
  - Trong `findings[]`: `detector_id`, `claim`, `verdict` (`supported | contradicted | uncertain`), `evidence`.

### 2.3. Phân biệt 3 loại thông tin không được nhầm lẫn

1. **D02 Annotation Label (`correct`, `false_premise`, `unclear` + trạng thái kỹ thuật `needs_review` ở công cụ gán nhãn trước duyệt):** Nhãn Ground Truth phục vụ phát triển/đánh giá detector.
2. **Detector Verdict (`supported`, `contradicted`, `uncertain`):** Kết quả dự đoán của module detector (D03/D04) trong `samples[].findings[].verdict`.
3. **Benchmark Evaluation Result (`samples[].evaluation`):** Điểm benchmark theo giao thức của bộ dữ liệu (ví dụ điểm 0–6 của MMHal-Bench, accuracy của POPE/HallusionBench) do B06/nhóm đánh giá tạo ra.

Pipeline D02 giữ schema độc lập cho dữ liệu annotation, inventory, split và báo cáo, **không sửa `contracts/run-bundle.schema.json`**.

---

## 3. Thành phần tái sử dụng được & Khoảng trống ban đầu đối với D02

### 3.1. Thành phần tái sử dụng từ repo gốc

- `contracts/run-bundle.schema.json` và `contracts/examples/premise-demo.json`: dùng làm định dạng đầu vào chuẩn của nền tảng (`run_bundle` adapter) và làm fixture kiểm tra tích hợp.
- `worker/__main__.py`: giữ nguyên để lệnh kiểm tra CI `python -m worker contracts/examples/premise-demo.json` hoạt động không thay đổi.
- `.gitignore`: đã chặn `/data/` và `/artifacts/`, được bổ sung thêm `d02/.gitignore` để bảo vệ riêng `d02/data/`.

### 3.2. Các khoảng trống của nền tảng đã được `d02/` bổ sung

1. **Source Registry & Multi-source Ingestion (`d02/worker/registry.py`, `ingest.py`, `adapters/`):** Hỗ trợ nhiều dataset (`run_bundle`, `mmhal_inference`, `mmhal_eval`, `pope`, `hallusion_bench`, `tabular` CSV/JSON/JSONL) và nhiều model/run độc lập, cô lập lỗi theo từng nguồn.
2. **Normalization & Traceability Schema (`d02/worker/normalize.py`):** Chuẩn hóa bản ghi D02 liên kết 4 nhóm thông tin (`Source`, `Sample`, `Annotation`, `Split`) cùng `source_id`, `original_source_path`.
3. **Image Identity & Duplicate Detection (`d02/worker/image_identity.py`, `deduplicate.py`):** Định vị ảnh cục bộ, kiểm chứng ảnh hợp lệ, tính SHA-256 / dHash và phát hiện trùng lặp xuyên run/dataset/model mà không xóa nhầm mẫu dùng chung ảnh.
4. **Annotation Guidelines, UI & Review Workflow (`d02/annotator.html`, `ui_server.py`, `annotation.py`, `annotation_review.py`):** Hỗ trợ gán nhãn trực quan (Auto Server / offline), quy trình `UNLABELED -> ANNOTATED -> REVIEW_PENDING -> APPROVED / REJECTED / DISPUTED`, đa người chấm và Cohen's Kappa.
5. **Group-aware Splitting & Leakage Detection (`d02/worker/split.py`, `leakage.py`):** Chia `prompt_dev` / `evaluation` theo thành phần liên thông ảnh/nhóm (`group_id` + `image_identity_key` + `image_sha256` + `duplicate_cluster_id`), khóa tập `evaluation` cũ khi thêm nguồn mới và kiểm tra rò rỉ 6 chiều.
6. **Quality Gates, Báo cáo & Kiểm thử (`d02/worker/report.py`, `d02/tests/`):** Sinh 6 báo cáo JSON (gồm 12 quality gates) và bộ 15 unit/CLI/UI test.

---

## 4. Khảo sát dữ liệu thực tế hiện có từ người dùng

Nguồn dữ liệu thực tế đầu tiên đã được đưa vào workspace `d02/data/MMHalBench/` (ngoài Git):

1. **Tệp dữ liệu trong `d02/data/MMHalBench/`:**
   - `qwen3_mmhal_responses.json`: 96 mẫu MMHal-Bench, model `Qwen/Qwen3-VL-4B-Instruct`, trường `id`, `image` (`sample_<id>`), `question`, `ground_truth`, `model_answer`, `question_type`, `inference_status` (`SUCCESS`).
   - `response_template.json`: 96 mẫu gốc MMHal-Bench (`image_id`, `image_src`, `image_content`, `question_type`, `question_topic`, `question`, `gt_answer`) dùng để ánh xạ URL/tên file ảnh Flickr và metadata.
   - `inference_config.json`: model `Qwen/Qwen3-VL-4B-Instruct`, dataset `Shengcao1006/MMHal-Bench`, `total_samples: 96`, `bfloat16`, `max_new_tokens: 512`, `do_sample: false`, timestamp `2026-11-21T05:03:33.082753+00:00`.
   - `images/`: **96 file `.jpg`** (96/96 file tồn tại, 96/96 `image_id` duy nhất, 96/96 SHA-256 duy nhất).
2. **Gói đánh giá tham chiếu tại nguồn gốc (`C:\HKDN\week 2\Qwen3\Qwen3_MMHalBench_Evaluation\`):**
   - `qwen3_mmhal_evaluation.json` & `qwen3_mmhal_summary.json`: đánh giá thủ công theo rubric 0–6 (điểm trung bình `4.2708`, 21/96 ca score 0–2).

### Danh sách dữ liệu nhóm cần bổ sung về sau (ngoài Qwen3 MMHal-Bench)

- Các inference run của **SmolVLM2** (theo `docs/PHAN_CONG.md` mục B04/B06) trên MMHal-Bench.
- Dữ liệu dataset + inference run cho **POPE** và **HallusionBench** (đặc biệt `group_id` / `set_id` của HallusionBench để phục vụ chia tập theo nhóm).
- Các file `run_bundle` JSON do B03/B04 xuất theo `contracts/run-bundle.schema.json` khi sẵn sàng.

---

## 5. Kiến trúc hiện hành của Pipeline D02 (`d02/`)

Toàn bộ mã nguồn D02 đặt trong `d02/worker/` (tách biệt hoàn toàn với `apps/`, `contracts/` và `worker/__main__.py`), giao diện gán nhãn đặt tại `d02/annotator.html`, và bộ kiểm thử tại `d02/tests/`:

```text
INPUT DATA (run_bundle JSON | MMHal JSON | POPE | HallusionBench | CSV/JSONL + images/)
  └─> Source Registry (d02/worker/registry.py)           [source_id, dataset/model/run metadata, status]
        └─> Data Ingestion & Adapters (ingest.py, adapters/) [cô lập lỗi theo nguồn, bảo toàn file gốc]
              └─> Data Validation (validate.py)          [kiểm tra schema, thiếu trường, inference status]
                    └─> Data Normalization (normalize.py) [chuẩn hóa 4 lớp: Source, Sample, Annotation, Split]
                          └─> Image Identity (image_identity.py) [resolve path, xác minh ảnh, SHA-256, dHash]
                                └─> Duplicate Detection (deduplicate.py) [exact, same-image cross-model/dataset, near-dup]
                                      └─> Sample Inventory (inventory.py) [lưu đủ mọi mẫu + cờ điều kiện]
                                            └─> Annotation UI & Import (annotator.html, ui_server.py, annotation.py)
                                                  └─> Annotation Review (annotation_review.py) [HITL, đa người chấm, Kappa]
                                                        └─> Dataset Splitting (split.py) [connected components theo ảnh/nhóm]
                                                              └─> Leakage Detection (leakage.py) [kiểm tra 0 rò rỉ giữa 2 tập]
                                                                    └─> Quality Gates & Reports (report.py)
```

---

## 6. Rủi ro kỹ thuật & Các quyết định cần quản trị

### Rủi ro kỹ thuật đã nhận diện và xử lý

1. **Ánh xạ tên file ảnh giữa các nguồn:** Trong `qwen3_mmhal_responses.json`, trường `image` là `"sample_<id>"`, còn file trên đĩa đặt theo tên Flickr (`7206072054_c53d53b97d_o.jpg`). Adapter `mmhal_inference` join qua `response_template.json` (`image_src` → basename) để định vị chính xác ảnh cục bộ mà không suy đoán mù.
2. **Dữ liệu thiếu hoặc run chưa xong:** Run `queued`/`running`/`failed` vẫn được giữ trong `sample_inventory.jsonl` nhưng bị chặn bởi cờ `eligible_for_annotation = false` và không thể lọt vào tập `evaluation`.
3. **Trùng ảnh giữa các benchmark/model:** Cùng một ảnh có thể xuất hiện ở Qwen3 run và SmolVLM2 run, hoặc tái sử dụng giữa các dataset. Bộ chia dùng Union-Find theo `group_id` + `image_identity_key` + `image_sha256` + `duplicate_cluster_id` để không tách cùng ảnh sang hai tập.
4. **Tính bảo mật dữ liệu:** Ảnh thật và kết quả trong `d02/data/` được bảo vệ bởi `d02/.gitignore`, tuyệt đối không commit lên Git.

### Các điểm cần Nhóm trưởng / D03 xác nhận khi chốt Ground Truth chính thức

1. **Thống nhất chính thức Phương án A (`d02/docs/D02_ANNOTATION_GUIDELINES.md`):** Xác nhận giữa Nhóm trưởng và phụ trách D03 rằng nhãn được gắn cho cặp `(Ảnh + Câu hỏi + Câu trả lời mô hình)`.
2. **Kiểm duyệt độc lập & mở rộng đa nguồn:** Trước khi công bố `evaluation.jsonl` làm mốc đánh giá chính thức cho D05, cần rà soát thay thế các lý do còn tiền tố `[Nháp]` trong `annotations_import.csv`, dùng mã người duyệt thật (thay cho `ten_nguoi_duyet`), bổ sung người chấm độc lập thứ 2 (nếu cần đo Cohen's Kappa) và nhập thêm run mới (`SmolVLM2`, `POPE`, `HallusionBench`) khi có.
