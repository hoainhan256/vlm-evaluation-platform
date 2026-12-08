// Danh mục model và dataset dạng FIXTURE.
// Đây là dữ liệu tạm cho giao diện B01 cho tới khi B04 (registry model) và
// B05 (adapter dataset) cung cấp danh mục thật qua API. Không chứa ảnh hay
// trọng số; chỉ có định danh và nhãn hiển thị.

export const CATALOG_SOURCE = 'fixture';

/**
 * availability: 'ready' | 'not_installed'
 * kind: 'local' (chạy trên máy nhóm) | 'fake' (adapter giả để thử luồng)
 * revision: null nghĩa là chưa ghim. B04 sẽ ghi revision thật khi chạy.
 */
export const MODELS = [
  {
    id: 'smolvlm2-2.2b-instruct',
    label: 'SmolVLM2 2.2B Instruct',
    family: 'SmolVLM2',
    kind: 'local',
    params: '2,2 tỷ tham số',
    repo: 'HuggingFaceTB/SmolVLM2-2.2B-Instruct',
    revision: null,
    requires_gpu: true,
    availability: 'ready',
  },
  {
    id: 'smolvlm2-500m-video-instruct',
    label: 'SmolVLM2 500M Video Instruct',
    family: 'SmolVLM2',
    kind: 'local',
    params: '500 triệu tham số',
    repo: 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct',
    revision: null,
    requires_gpu: true,
    availability: 'ready',
  },
  {
    id: 'smolvlm2-256m-video-instruct',
    label: 'SmolVLM2 256M Video Instruct',
    family: 'SmolVLM2',
    kind: 'local',
    params: '256 triệu tham số',
    repo: 'HuggingFaceTB/SmolVLM2-256M-Video-Instruct',
    revision: null,
    requires_gpu: true,
    availability: 'not_installed',
  },
  {
    id: 'fake-ok',
    label: 'Model giả (luôn thành công)',
    family: 'Adapter giả',
    kind: 'fake',
    params: 'Không có trọng số',
    repo: null,
    revision: null,
    requires_gpu: false,
    availability: 'ready',
  },
  {
    id: 'fake-flaky',
    label: 'Model giả (lỗi một số mẫu)',
    family: 'Adapter giả',
    kind: 'fake',
    params: 'Không có trọng số',
    repo: null,
    revision: null,
    requires_gpu: false,
    availability: 'ready',
  },
  {
    id: 'fake-load-error',
    label: 'Model giả (lỗi khi nạp model)',
    family: 'Adapter giả',
    kind: 'fake',
    params: 'Không có trọng số',
    repo: null,
    revision: null,
    requires_gpu: false,
    availability: 'ready',
  },
];

/**
 * total_confirmed: false nghĩa là số mẫu chỉ là ước lượng từ mô tả công khai
 * của bộ dữ liệu. B05 cần xác nhận theo bản nhóm thực sự dùng.
 * id_prefix: tiền tố mã mẫu trong fixture. Mã thật do dataset adapter giữ.
 */
export const DATASETS = [
  {
    id: 'mmhal',
    label: 'MMHal-Bench',
    description: 'Câu hỏi mở về ảnh, chấm theo thang điểm. Bộ đầu tiên B05 chuẩn hóa.',
    total: 96,
    total_confirmed: true,
    id_prefix: 'mmhal',
  },
  {
    id: 'pope',
    label: 'POPE',
    description: 'Hỏi có/không xem một đối tượng có xuất hiện trong ảnh hay không.',
    total: 9000,
    total_confirmed: false,
    id_prefix: 'pope',
  },
  {
    id: 'hallusionbench',
    label: 'HallusionBench',
    description: 'Câu hỏi có/không theo nhóm ảnh, kiểm tra ảo giác thị giác và ngôn ngữ.',
    total: 1129,
    total_confirmed: false,
    id_prefix: 'hallusion',
  },
];

export function findModel(id, models = MODELS) {
  return models.find((model) => model.id === id) ?? null;
}

export function findDataset(id, datasets = DATASETS) {
  return datasets.find((dataset) => dataset.id === id) ?? null;
}

/** Mã mẫu trong fixture: tiền tố + vị trí (bắt đầu từ 1), đệm số 0. */
export function sampleIdFor(dataset, position) {
  if (dataset.sample_ids) return dataset.sample_ids[position - 1];
  const width = Math.max(3, String(dataset.total).length);
  const offset = dataset.id === 'mmhal' ? 1 : 0;
  return `${dataset.id_prefix}-${String(position - offset).padStart(width, '0')}`;
}

/** Ngược của sampleIdFor: trả về vị trí (từ 1) hoặc null nếu mã không thuộc dataset. */
export function positionOfSampleId(dataset, sampleId) {
  if (dataset.sample_ids) {
    const index = dataset.sample_ids.indexOf(sampleId);
    return index === -1 ? null : index + 1;
  }
  const match = new RegExp(`^${dataset.id_prefix}-(\\d+)$`).exec(String(sampleId));
  if (!match) return null;
  const position = Number(match[1]) + (dataset.id === 'mmhal' ? 1 : 0);
  if (position < 1 || position > dataset.total) return null;
  return sampleIdFor(dataset, position) === sampleId ? position : null;
}
