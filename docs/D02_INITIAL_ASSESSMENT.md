# D02 Initial Assessment — Kiểm tra hiện trạng Repository & Kiến trúc đề xuất

> **Task:** D02 – Detect – Chuẩn bị tập đối chiếu ảnh
> **Ngày đánh giá:** 2026-12-03
> **Môi trường kiểm tra:** Windows, Node.js `v24.14.0`, npm `11.9.0`, Python `3.14.3`

---

## 1. Trạng thái Git & Cấu trúc Repository

### 1.1. Trạng thái Git

- Lệnh `git status`, `git branch -a`, `git log -n 5 --oneline` trả về `fatal: not a git repository (or any of the parent directories): .git`.
- Thư mục làm việc `vlm-evaluation-platform-work-detect` hiện là bản sao mã nguồn chưa khởi tạo `.git` cục bộ (tên thư mục tương ứng nhánh tích hợp `work/detect`). Khi đưa vào repo Git của nhóm, cần tuân thủ `.gitignore` (đặc biệt quy tắc loại trừ `/data/` và `/artifacts/`) và không đưa ảnh thật hoặc kết quả inference nội bộ lên Git.

### 1.2. Cấu trúc thư mục hiện tại

- `apps/api/`: Express 5 REST API (`src/app.js`, `src/contracts.js`, `src/store.js`, `src/seed.js`, `src/server.js`) và unit test (`test/app.test.js`).
- `apps/web/`: Giao diện React 19 + Vite 7 (`src/main.jsx`, `src/styles.css`, `index.html`, `vite.config.js`, `public/demo/jar.png`).
- `contracts/`: Hợp đồng dữ liệu dùng chung (`README.md`, `run-bundle.schema.json`, `examples/premise-demo.json`).
- `docs/`: Tài liệu dự án (`ARCHITECTURE.md`, `PHAN_CONG.md`).
- `worker/`: Gói Python hiện chỉ có `__init__.py` và `__main__.py` (CLI kiểm tra run-bundle).
- `.github/`: `workflows/ci.yml`, `ISSUE_TEMPLATE/task.yml`, `pull_request_template.md`.
- Gốc repo: `package.json`, `package-lock.json`, `compose.yaml`, `.env.example`, `.gitignore`, `.gitattributes`, `README.md`, `CONTRIBUTING.md`.

### 1.3. Ngôn ngữ, Framework và Phiên bản thực tế

- **Node.js / npm:** Yêu cầu trong `README.md` / `package.json` là Node `>=22.12.0`. Máy hiện có Node `v24.14.0`, npm `11.9.0`.
  - Dependencies API (`apps/api/package.json`): `express ^5.1.0`, `ajv ^8.17.1`, `mongodb ^6.17.0`.
  - Dependencies Web (`apps/web/package.json`): `react ^19.2.0`, `react-dom ^19.2.0`, `vite ^7.2.0`, `@vitejs/plugin-react ^5.1.0`.
  - Lưu ý hiện trạng: thư mục `node_modules/` chưa được cài đặt tại workspace này (`npm test` và `npm run build` báo thiếu `express` / `vite` cho đến khi chạy `npm ci`).
- **Python:** Yêu cầu trong `README.md` / CI là Python `>=3.11`. Máy hiện có Python `3.14.3` (`C:\Python314\python.exe`).
  - Thư viện đã kiểm tra có sẵn trong Python hiện tại: `unittest` (stdlib), `PIL` (Pillow), `numpy`.
  - Thư viện **chưa** cài sẵn: `pytest`, `jsonschema`, `pandas`.
  - Do đó, pipeline D02 nên thiết kế dựa trên **Python 3.11+ standard library** làm lõi (không phụ thuộc cứng vào `pandas` hay `jsonschema`), dùng `PIL` theo cơ chế optional (fallback sang kiểm tra header ảnh bằng pure Python khi không có `PIL`), và dùng `unittest` để mọi thành viên chạy được ngay không cần cài gói nặng.

---

## 2. Phân tích các thành phần và Luồng dữ liệu hiện tại

### 2.1. Luồng dữ liệu hiện hành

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
   - Chỉ đọc một file JSON run-bundle, kiểm tra `schema_version == "1.0"`, phát hiện trùng `sample_id` trong cùng bundle, đối chiếu `progress.outputs` với số mẫu có `status == "completed"`, và in JSON tóm tắt (`run_id`, `source`, `samples`, `outputs`, `findings`).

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

1. **D02 Annotation Label (`correct`, `false_premise`, `unclear` + trạng thái kỹ thuật `invalid`/`needs_review` ở workflow trước duyệt):** Nhãn Ground Truth do con người gán và kiểm duyệt để phục vụ phát triển/đánh giá detector.
2. **Detector Verdict (`supported`, `contradicted`, `uncertain`):** Kết quả dự đoán của module detector (D03/D04) trong `samples[].findings[].verdict`.
3. **Benchmark Evaluation Result (`samples[].evaluation`):** Điểm benchmark theo giao thức của bộ dữ liệu (ví dụ điểm 0–6 của MMHal-Bench, accuracy của POPE/HallusionBench) do B06/nhóm đánh giá tạo ra.

Pipeline D02 giữ schema độc lập cho dữ liệu annotation, inventory, split và báo cáo, **không sửa `contracts/run-bundle.schema.json`**.

---

## 3. Thành phần tái sử dụng được & Khoảng trống đối với D02

### 3.1. Thành phần có thể tái sử dụng

- `contracts/run-bundle.schema.json` và `contracts/examples/premise-demo.json`: dùng làm định dạng đầu vào chuẩn của nền tảng (`run_bundle` adapter) và làm fixture kiểm tra tích hợp.
- `worker/__main__.py`: giữ nguyên để lệnh kiểm tra CI `python -m worker contracts/examples/premise-demo.json` hoạt động không thay đổi.
- `.gitignore`: đã chặn `/data/` và `/artifacts/`, giúp D02 lưu dữ liệu thực tế và ảnh cục bộ an toàn ngoài Git.

### 3.2. Các phần còn thiếu cần xây dựng cho D02

1. **Chưa có Source Registry & Multi-source Ingestion:** `worker` hiện chỉ đọc 1 file `run-bundle.json`, chưa hỗ trợ nhiều dataset (MMHal-Bench, POPE, HallusionBench, CSV/JSON/JSONL tùy biến), chưa hỗ trợ nhiều model/run hoặc kết hợp file inference với file dataset gốc/thư mục ảnh ngoài Git.
2. **Chưa có Normalization & Traceability Schema:** Chưa có chuẩn bản ghi D02 liên kết 3 lớp (Original Dataset, Inference Results, D02 Annotation & Split) và lưu `source_id`, `original_source_path`, `import_timestamp`.
3. **Chưa có Image Identity & Duplicate Detection liên-run / liên-dataset:** Hiện chỉ kiểm tra trùng `sample_id` trong 1 bundle; chưa giải quyết đường dẫn ảnh cục bộ, chưa tính SHA-256 / perceptual hash, chưa phát hiện trùng ảnh giữa các model/dataset/run khác nhau.
4. **Chưa có Annotation Guidelines, Template & Review Workflow:** Chưa có quy chuẩn 3 nhãn, quy trình `UNLABELED -> ANNOTATED -> REVIEW_PENDING -> APPROVED / REJECTED / DISPUTED`, cơ chế lưu đa người đánh giá, kiểm tra bằng chứng và xuất/nhập CSV UTF-8 / JSONL.
5. **Chưa có Group-aware Splitting & Leakage Detection:** Chưa có bộ chia `prompt_dev` / `evaluation` theo nhóm ảnh/`group_id`/`image_sha256` và kiểm tra rò rỉ dữ liệu.
6. **Chưa có Bộ báo cáo chất lượng & kiểm thử D02:** Chưa có các báo cáo thực tế (`source_inventory`, `data_quality`, `annotation`, `split`, `leakage`, `quality_gate`) và bộ test trong `tests/d02/`.

---

## 4. Khảo sát dữ liệu thực tế hiện có từ người dùng

Trong quá trình kiểm tra, đã xác định được nguồn dữ liệu thực tế đầu tiên nằm ngoài repo (chỉ đọc, không đưa vào Git):

1. **Gói kết quả inference `qwen3_mmhal_results1024.zip`:**
   - `qwen3_mmhal_responses.json`: 96 mẫu MMHal-Bench, model `Qwen/Qwen3-VL-4B-Instruct`, trường `id`, `image` (`sample_<id>`), `question`, `ground_truth`, `model_answer`, `question_type`, `inference_status` (`SUCCESS`).
   - `inference_config.json`: model `Qwen/Qwen3-VL-4B-Instruct`, dataset `Shengcao1006/MMHal-Bench`, `total_samples: 96`, `bfloat16`, `max_new_tokens: 512`, `do_sample: false`, timestamp `2026-11-21T05:03:33.082753+00:00`.
   - `inference_summary.json`: `total_samples: 96`, `success_count: 96`, `failed_count: 0`, `device: Tesla T4`.
2. **Thư mục dữ liệu `<thư-mục-dữ-liệu>`:**
   - `images/`: **96 file `.jpg`** (tất cả đều tồn tại, 96/96 `image_id` duy nhất, 96/96 file SHA-256 duy nhất).
   - `response_template.json`: 96 mẫu gốc MMHal-Bench (`image_id`, `image_src`, `image_content`, `question_type`, `question_topic`, `question`, `gt_answer`).
   - `Qwen3_MMHalBench_Evaluation/qwen3_mmhal_evaluation.json`: 96 bản ghi đã chấm thủ công theo rubric 0–6 (`image_filename` ánh xạ trực tiếp tới `images/<filename>.jpg`, `score`, `hallucination_detected`, `accuracy_comment`, `visual_grounding_comment`).
   - `Qwen3_MMHalBench_Evaluation/qwen3_mmhal_summary.json`: điểm trung bình `4.2708`, 21/96 ca score 0–2 (`21.88%`).

### Danh sách dữ liệu nhóm cần bổ sung về sau (ngoài Qwen3 MMHal-Bench)

- Các inference run của **SmolVLM2** (được nhắc trong `docs/PHAN_CONG.md` mục B04/B06) trên MMHal-Bench.
- Dữ liệu dataset + inference run cho **POPE** và **HallusionBench** (đặc biệt `group_id` / cặp ảnh đối xứng của HallusionBench để phục vụ chia tập theo nhóm).
- Các file `run_bundle` JSON do B03/B04 xuất theo `contracts/run-bundle.schema.json` khi sẵn sàng.

---

## 5. Kiến trúc đề xuất cho Pipeline D02

Đặt mã nguồn Python của D02 thành gói con độc lập `worker/d02/` (tách biệt hoàn toàn với runner/evaluator/detector của B03, B05, B06, D03, D04) và test tại `tests/d02/`:

```text
INPUT DATA (run_bundle JSON | MMHal JSON | POPE | HallusionBench | CSV/JSONL + images/)
  └─> Source Registry (worker/d02/registry.py)        [source_id, dataset/model/run metadata, status]
        └─> Data Ingestion & Adapters (ingest.py, adapters/)  [tách lỗi theo nguồn, bảo toàn file gốc]
              └─> Data Validation (validate.py)        [kiểm tra schema, thiếu trường, inference status]
                    └─> Data Normalization (normalize.py)     [chuẩn hóa 4 lớp: Source, Sample, Annotation, Split]
                          └─> Image Identity (image_identity.py) [resolve path, đọc kiểm chứng ảnh, SHA-256, dHash]
                                └─> Duplicate Detection (deduplicate.py) [exact, same-image cross-model/dataset, near-dup]
                                      └─> Sample Inventory (inventory.py) [lưu đủ mọi mẫu + cờ điều kiện]
                                            └─> Annotation Template & Import (annotation.py) [CSV UTF-8-BOM / JSONL]
                                                  └─> Annotation Review (annotation_review.py) [HITL, đa người chấm, Kappa]
                                                        └─> Dataset Splitting (split.py) [connected components theo ảnh/nhóm]
                                                              └─> Leakage Detection (leakage.py) [kiểm tra 0 rò rỉ giữa 2 tập]
                                                                    └─> Quality Gates & Reports (report.py)
```

---

## 6. Rủi ro kỹ thuật & Các quyết định cần xác nhận

### Rủi ro kỹ thuật đã nhận diện

1. **Ánh xạ tên file ảnh giữa các nguồn:** Trong `qwen3_mmhal_responses.json`, trường `image` là `"sample_<id>"`, còn file trên đĩa trong `<thư-mục-dữ-liệu>\images\` đặt theo tên Flickr (`7206072054_c53d53b97d_o.jpg`). Cần cơ chế join/resolve qua `response_template.json` (`image_src` -> basename) hoặc `qwen3_mmhal_evaluation.json` (`image_filename`), không suy đoán mù.
2. **Dữ liệu thiếu hoặc run chưa xong:** Run `queued`/`running`/`failed` không được xóa khỏi inventory nhưng phải bị chặn trước khi đưa vào tập `evaluation` chính thức.
3. **Trùng ảnh giữa các benchmark/model:** Cùng một ảnh có thể xuất hiện ở Qwen3 run và SmolVLM2 run, hoặc tái sử dụng giữa các dataset. Nếu chia ngẫu nhiên theo dòng sẽ gây data leakage nghiêm trọng.
4. **Tính bảo mật dữ liệu:** Ảnh thật và kết quả nội bộ chỉ được lưu trong `data/d02/` (đã nằm trong `.gitignore`), tuyệt đối không commit lên Git.

### Các quyết định khoa học cần Nhóm trưởng / D03 xác nhận trước khi chốt Ground Truth chính thức

1. **Định nghĩa chính xác đơn vị gán nhãn của 3 nhãn (`correct`, `false_premise`, `unclear`):** Cần thống nhất ranh giới giữa "câu hỏi có tiền đề sai" và "câu trả lời model sai/hallucinate trên câu hỏi đúng" (xem chi tiết các phương án trong `docs/D02_ANNOTATION_GUIDELINES.md`).
2. **Tỷ lệ chia `prompt_dev` / `evaluation` và ngưỡng tối thiểu mẫu được duyệt:** Đề xuất phương án dựa trên phân bố thực tế 96 ảnh MMHal-Bench + các nguồn bổ sung, không áp cứng 80/20 trước khi thống nhất.

---

## 7. Kế hoạch triển khai

1. **Bước 1 (Hoàn tất):** Kiểm tra repository, hiện trạng dữ liệu, tạo `docs/D02_INITIAL_ASSESSMENT.md`.
2. **Bước 2:** Xây dựng bộ tài liệu chuẩn hóa (`docs/D02_ANNOTATION_GUIDELINES.md`, `docs/D02_DATA_DICTIONARY.md`).
3. **Bước 3:** Triển khai các module Python trong `worker/d02/` (Registry, Adapters, Ingestion, Validation, Normalization, Image Identity, Deduplication, Inventory, Annotation, Review, Split, Leakage, Reports, CLI).
4. **Bước 4:** Xây dựng bộ kiểm thử `tests/d02/` (unit + integration) và chạy bằng fixture giả lập.
5. **Bước 5:** Chạy thử pipeline trên dữ liệu thực tế `<thư-mục-dữ-liệu>` (lưu vào `data/d02/` ngoài Git) để kiểm chứng ingestion, image resolution, duplicate detection và báo cáo thực tế.
6. **Bước 6:** Hoàn thiện `docs/D02_PIPELINE_GUIDE.md`, `docs/D02_TEST_REPORT.md`, `docs/D02_HANDOVER.md`, kiểm tra tương thích toàn dự án và lập bảng nghiệm th

# D02 Initial Assessment — Kiểm tra hiện trạng Repository & Kiến trúc đề xuất

> **Task:** D02 – Detect – Chuẩn bị tập đối chiếu ảnh
> **Ngày đánh giá:** 2026-12-03
> **Môi trường kiểm tra:** Windows, Node.js `v24.14.0`, npm `11.9.0`, Python `3.14.3`

---

## 1. Trạng thái Git & Cấu trúc Repository

### 1.1. Trạng thái Git

- Lệnh `git status`, `git branch -a`, `git log -n 5 --oneline` trả về `fatal: not a git repository (or any of the parent directories): .git`.
- Thư mục làm việc `vlm-evaluation-platform-work-detect` hiện là bản sao mã nguồn chưa khởi tạo `.git` cục bộ (tên thư mục tương ứng nhánh tích hợp `work/detect`). Khi đưa vào repo Git của nhóm, cần tuân thủ `.gitignore` (đặc biệt quy tắc loại trừ `/data/` và `/artifacts/`) và không đưa ảnh thật hoặc kết quả inference nội bộ lên Git.

### 1.2. Cấu trúc thư mục hiện tại

- `apps/api/`: Express 5 REST API (`src/app.js`, `src/contracts.js`, `src/store.js`, `src/seed.js`, `src/server.js`) và unit test (`test/app.test.js`).
- `apps/web/`: Giao diện React 19 + Vite 7 (`src/main.jsx`, `src/styles.css`, `index.html`, `vite.config.js`, `public/demo/jar.png`).
- `contracts/`: Hợp đồng dữ liệu dùng chung (`README.md`, `run-bundle.schema.json`, `examples/premise-demo.json`).
- `docs/`: Tài liệu dự án (`ARCHITECTURE.md`, `PHAN_CONG.md`).
- `worker/`: Gói Python hiện chỉ có `__init__.py` và `__main__.py` (CLI kiểm tra run-bundle).
- `.github/`: `workflows/ci.yml`, `ISSUE_TEMPLATE/task.yml`, `pull_request_template.md`.
- Gốc repo: `package.json`, `package-lock.json`, `compose.yaml`, `.env.example`, `.gitignore`, `.gitattributes`, `README.md`, `CONTRIBUTING.md`.

### 1.3. Ngôn ngữ, Framework và Phiên bản thực tế

- **Node.js / npm:** Yêu cầu trong `README.md` / `package.json` là Node `>=22.12.0`. Máy hiện có Node `v24.14.0`, npm `11.9.0`.
  - Dependencies API (`apps/api/package.json`): `express ^5.1.0`, `ajv ^8.17.1`, `mongodb ^6.17.0`.
  - Dependencies Web (`apps/web/package.json`): `react ^19.2.0`, `react-dom ^19.2.0`, `vite ^7.2.0`, `@vitejs/plugin-react ^5.1.0`.
  - Lưu ý hiện trạng: thư mục `node_modules/` chưa được cài đặt tại workspace này (`npm test` và `npm run build` báo thiếu `express` / `vite` cho đến khi chạy `npm ci`).
- **Python:** Yêu cầu trong `README.md` / CI là Python `>=3.11`. Máy hiện có Python `3.14.3` (`C:\Python314\python.exe`).
  - Thư viện đã kiểm tra có sẵn trong Python hiện tại: `unittest` (stdlib), `PIL` (Pillow), `numpy`.
  - Thư viện **chưa** cài sẵn: `pytest`, `jsonschema`, `pandas`.
  - Do đó, pipeline D02 nên thiết kế dựa trên **Python 3.11+ standard library** làm lõi (không phụ thuộc cứng vào `pandas` hay `jsonschema`), dùng `PIL` theo cơ chế optional (fallback sang kiểm tra header ảnh bằng pure Python khi không có `PIL`), và dùng `unittest` để mọi thành viên chạy được ngay không cần cài gói nặng.

---

## 2. Phân tích các thành phần và Luồng dữ liệu hiện tại

### 2.1. Luồng dữ liệu hiện hành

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
   - Chỉ đọc một file JSON run-bundle, kiểm tra `schema_version == "1.0"`, phát hiện trùng `sample_id` trong cùng bundle, đối chiếu `progress.outputs` với số mẫu có `status == "completed"`, và in JSON tóm tắt (`run_id`, `source`, `samples`, `outputs`, `findings`).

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

1. **D02 Annotation Label (`correct`, `false_premise`, `unclear` + trạng thái kỹ thuật `invalid`/`needs_review` ở workflow trước duyệt):** Nhãn Ground Truth do con người gán và kiểm duyệt để phục vụ phát triển/đánh giá detector.
2. **Detector Verdict (`supported`, `contradicted`, `uncertain`):** Kết quả dự đoán của module detector (D03/D04) trong `samples[].findings[].verdict`.
3. **Benchmark Evaluation Result (`samples[].evaluation`):** Điểm benchmark theo giao thức của bộ dữ liệu (ví dụ điểm 0–6 của MMHal-Bench, accuracy của POPE/HallusionBench) do B06/nhóm đánh giá tạo ra.

Pipeline D02 giữ schema độc lập cho dữ liệu annotation, inventory, split và báo cáo, **không sửa `contracts/run-bundle.schema.json`**.

---

## 3. Thành phần tái sử dụng được & Khoảng trống đối với D02

### 3.1. Thành phần có thể tái sử dụng

- `contracts/run-bundle.schema.json` và `contracts/examples/premise-demo.json`: dùng làm định dạng đầu vào chuẩn của nền tảng (`run_bundle` adapter) và làm fixture kiểm tra tích hợp.
- `worker/__main__.py`: giữ nguyên để lệnh kiểm tra CI `python -m worker contracts/examples/premise-demo.json` hoạt động không thay đổi.
- `.gitignore`: đã chặn `/data/` và `/artifacts/`, giúp D02 lưu dữ liệu thực tế và ảnh cục bộ an toàn ngoài Git.

### 3.2. Các phần còn thiếu cần xây dựng cho D02

1. **Chưa có Source Registry & Multi-source Ingestion:** `worker` hiện chỉ đọc 1 file `run-bundle.json`, chưa hỗ trợ nhiều dataset (MMHal-Bench, POPE, HallusionBench, CSV/JSON/JSONL tùy biến), chưa hỗ trợ nhiều model/run hoặc kết hợp file inference với file dataset gốc/thư mục ảnh ngoài Git.
2. **Chưa có Normalization & Traceability Schema:** Chưa có chuẩn bản ghi D02 liên kết 3 lớp (Original Dataset, Inference Results, D02 Annotation & Split) và lưu `source_id`, `original_source_path`, `import_timestamp`.
3. **Chưa có Image Identity & Duplicate Detection liên-run / liên-dataset:** Hiện chỉ kiểm tra trùng `sample_id` trong 1 bundle; chưa giải quyết đường dẫn ảnh cục bộ, chưa tính SHA-256 / perceptual hash, chưa phát hiện trùng ảnh giữa các model/dataset/run khác nhau.
4. **Chưa có Annotation Guidelines, Template & Review Workflow:** Chưa có quy chuẩn 3 nhãn, quy trình `UNLABELED -> ANNOTATED -> REVIEW_PENDING -> APPROVED / REJECTED / DISPUTED`, cơ chế lưu đa người đánh giá, kiểm tra bằng chứng và xuất/nhập CSV UTF-8 / JSONL.
5. **Chưa có Group-aware Splitting & Leakage Detection:** Chưa có bộ chia `prompt_dev` / `evaluation` theo nhóm ảnh/`group_id`/`image_sha256` và kiểm tra rò rỉ dữ liệu.
6. **Chưa có Bộ báo cáo chất lượng & kiểm thử D02:** Chưa có các báo cáo thực tế (`source_inventory`, `data_quality`, `annotation`, `split`, `leakage`, `quality_gate`) và bộ test trong `tests/d02/`.

---

## 4. Khảo sát dữ liệu thực tế hiện có từ người dùng

Trong quá trình kiểm tra, đã xác định được nguồn dữ liệu thực tế đầu tiên nằm ngoài repo (chỉ đọc, không đưa vào Git):

1. **Gói kết quả inference `qwen3_mmhal_results1024.zip`:**
   - `qwen3_mmhal_responses.json`: 96 mẫu MMHal-Bench, model `Qwen/Qwen3-VL-4B-Instruct`, trường `id`, `image` (`sample_<id>`), `question`, `ground_truth`, `model_answer`, `question_type`, `inference_status` (`SUCCESS`).
   - `inference_config.json`: model `Qwen/Qwen3-VL-4B-Instruct`, dataset `Shengcao1006/MMHal-Bench`, `total_samples: 96`, `bfloat16`, `max_new_tokens: 512`, `do_sample: false`, timestamp `2026-11-21T05:03:33.082753+00:00`.
   - `inference_summary.json`: `total_samples: 96`, `success_count: 96`, `failed_count: 0`, `device: Tesla T4`.
2. **Thư mục dữ liệu `C:\HKDN\week 2\Qwen3\`:**
   - `images/`: **96 file `.jpg`** (tất cả đều tồn tại, 96/96 `image_id` duy nhất, 96/96 file SHA-256 duy nhất).
   - `response_template.json`: 96 mẫu gốc MMHal-Bench (`image_id`, `image_src`, `image_content`, `question_type`, `question_topic`, `question`, `gt_answer`).
   - `Qwen3_MMHalBench_Evaluation/qwen3_mmhal_evaluation.json`: 96 bản ghi đã chấm thủ công theo rubric 0–6 (`image_filename` ánh xạ trực tiếp tới `images/<filename>.jpg`, `score`, `hallucination_detected`, `accuracy_comment`, `visual_grounding_comment`).
   - `Qwen3_MMHalBench_Evaluation/qwen3_mmhal_summary.json`: điểm trung bình `4.2708`, 21/96 ca score 0–2 (`21.88%`).

### Danh sách dữ liệu nhóm cần bổ sung về sau (ngoài Qwen3 MMHal-Bench)

- Các inference run của **SmolVLM2** (được nhắc trong `docs/PHAN_CONG.md` mục B04/B06) trên MMHal-Bench.
- Dữ liệu dataset + inference run cho **POPE** và **HallusionBench** (đặc biệt `group_id` / cặp ảnh đối xứng của HallusionBench để phục vụ chia tập theo nhóm).
- Các file `run_bundle` JSON do B03/B04 xuất theo `contracts/run-bundle.schema.json` khi sẵn sàng.

---

## 5. Kiến trúc đề xuất cho Pipeline D02

Đặt mã nguồn Python của D02 thành gói con độc lập `worker/d02/` (tách biệt hoàn toàn với runner/evaluator/detector của B03, B05, B06, D03, D04) và test tại `tests/d02/`:

```text
INPUT DATA (run_bundle JSON | MMHal JSON | POPE | HallusionBench | CSV/JSONL + images/)
  └─> Source Registry (worker/d02/registry.py)        [source_id, dataset/model/run metadata, status]
        └─> Data Ingestion & Adapters (ingest.py, adapters/)  [tách lỗi theo nguồn, bảo toàn file gốc]
              └─> Data Validation (validate.py)        [kiểm tra schema, thiếu trường, inference status]
                    └─> Data Normalization (normalize.py)     [chuẩn hóa 4 lớp: Source, Sample, Annotation, Split]
                          └─> Image Identity (image_identity.py) [resolve path, đọc kiểm chứng ảnh, SHA-256, dHash]
                                └─> Duplicate Detection (deduplicate.py) [exact, same-image cross-model/dataset, near-dup]
                                      └─> Sample Inventory (inventory.py) [lưu đủ mọi mẫu + cờ điều kiện]
                                            └─> Annotation Template & Import (annotation.py) [CSV UTF-8-BOM / JSONL]
                                                  └─> Annotation Review (annotation_review.py) [HITL, đa người chấm, Kappa]
                                                        └─> Dataset Splitting (split.py) [connected components theo ảnh/nhóm]
                                                              └─> Leakage Detection (leakage.py) [kiểm tra 0 rò rỉ giữa 2 tập]
                                                                    └─> Quality Gates & Reports (report.py)
```

---

## 6. Rủi ro kỹ thuật & Các quyết định cần xác nhận

### Rủi ro kỹ thuật đã nhận diện

1. **Ánh xạ tên file ảnh giữa các nguồn:** Trong `qwen3_mmhal_responses.json`, trường `image` là `"sample_<id>"`, còn file trên đĩa trong `C:\HKDN\week 2\Qwen3\images\` đặt theo tên Flickr (`7206072054_c53d53b97d_o.jpg`). Cần cơ chế join/resolve qua `response_template.json` (`image_src` -> basename) hoặc `qwen3_mmhal_evaluation.json` (`image_filename`), không suy đoán mù.
2. **Dữ liệu thiếu hoặc run chưa xong:** Run `queued`/`running`/`failed` không được xóa khỏi inventory nhưng phải bị chặn trước khi đưa vào tập `evaluation` chính thức.
3. **Trùng ảnh giữa các benchmark/model:** Cùng một ảnh có thể xuất hiện ở Qwen3 run và SmolVLM2 run, hoặc tái sử dụng giữa các dataset. Nếu chia ngẫu nhiên theo dòng sẽ gây data leakage nghiêm trọng.
4. **Tính bảo mật dữ liệu:** Ảnh thật và kết quả nội bộ chỉ được lưu trong `data/d02/` (đã nằm trong `.gitignore`), tuyệt đối không commit lên Git.

### Các quyết định khoa học cần Nhóm trưởng / D03 xác nhận trước khi chốt Ground Truth chính thức

1. **Định nghĩa chính xác đơn vị gán nhãn của 3 nhãn (`correct`, `false_premise`, `unclear`):** Cần thống nhất ranh giới giữa "câu hỏi có tiền đề sai" và "câu trả lời model sai/hallucinate trên câu hỏi đúng" (xem chi tiết các phương án trong `docs/D02_ANNOTATION_GUIDELINES.md`).
2. **Tỷ lệ chia `prompt_dev` / `evaluation` và ngưỡng tối thiểu mẫu được duyệt:** Đề xuất phương án dựa trên phân bố thực tế 96 ảnh MMHal-Bench + các nguồn bổ sung, không áp cứng 80/20 trước khi thống nhất.

---

## 7. Kế hoạch triển khai

1. **Bước 1 (Hoàn tất):** Kiểm tra repository, hiện trạng dữ liệu, tạo `docs/D02_INITIAL_ASSESSMENT.md`.
2. **Bước 2:** Xây dựng bộ tài liệu chuẩn hóa (`docs/D02_ANNOTATION_GUIDELINES.md`, `docs/D02_DATA_DICTIONARY.md`).
3. **Bước 3:** Triển khai các module Python trong `worker/d02/` (Registry, Adapters, Ingestion, Validation, Normalization, Image Identity, Deduplication, Inventory, Annotation, Review, Split, Leakage, Reports, CLI).
4. **Bước 4:** Xây dựng bộ kiểm thử `tests/d02/` (unit + integration) và chạy bằng fixture giả lập.
5. **Bước 5:** Chạy thử pipeline trên dữ liệu thực tế `C:\HKDN\week 2\Qwen3\` (lưu vào `data/d02/` ngoài Git) để kiểm chứng ingestion, image resolution, duplicate detection và báo cáo thực tế.
6. **Bước 6:** Hoàn thiện `docs/D02_PIPELINE_GUIDE.md`, `docs/D02_TEST_REPORT.md`, `docs/D02_HANDOVER.md`, kiểm tra tương thích toàn dự án và lập bảng nghiệm thu.
