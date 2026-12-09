// Từ vựng và hàm trợ giúp cho job suy luận. Trạng thái dùng đúng bốn giá trị
// của hợp đồng run-bundle v1: queued, running, completed, failed.

import { sampleIdFor } from './catalog.js';

export const STATUS_LABELS = {
  queued: 'Đang chờ',
  running: 'Đang chạy',
  completed: 'Hoàn tất',
  failed: 'Thất bại',
};

export const PHASE_LABELS = {
  queued: 'Đang chờ worker nhận lượt chạy',
  loading_model: 'Đang nạp model',
  inference: 'Đang suy luận',
  kaggle_submitting: 'Đang gửi notebook riêng tư lên Kaggle',
  kaggle_waiting_status: 'Đang kiểm tra trạng thái notebook Kaggle',
  kaggle_queued: 'Kaggle đang xếp hàng chờ tài nguyên',
  kaggle_running: 'Kaggle đang chạy notebook',
  kaggle_downloading: 'Đang tải và xác minh kết quả Kaggle',
  done: 'Đã kết thúc',
};

export function isActive(status) {
  return status === 'queued' || status === 'running';
}

/**
 * Payload tạo job suy luận, theo đề xuất trong contracts/README.md:
 * kind, cấu hình tạo lượt chạy (hoặc run_id) và danh sách sample_ids.
 * `selection` là phần bổ sung để truy vết cách chọn mẫu; B02 có thể bỏ qua.
 */
export function buildJobPayload({ model, dataset, selection, positions }) {
  return {
    kind: 'infer',
    config: { model_id: model.id, dataset_id: dataset.id },
    selection,
    sample_ids: positions.map((position) => sampleIdFor(dataset, position)),
  };
}

/** Payload chạy lại các mẫu chưa có đầu ra trong một lượt chạy có sẵn. */
export function buildRetryPayload({ runId, sampleIds }) {
  return { kind: 'infer', run_id: runId, sample_ids: sampleIds };
}

/** Tính các con số hiển thị từ progress của job. */
export function summarizeProgress(progress) {
  const requested = progress?.requested ?? 0;
  const outputs = progress?.outputs ?? 0;
  const failed = progress?.failed ?? 0;
  const running = progress?.running ?? 0;
  const queued = Math.max(0, requested - outputs - failed - running);
  const finished = outputs + failed;
  const percent = requested > 0 ? Math.round((finished / requested) * 100) : 0;
  return { requested, outputs, failed, running, queued, finished, percent };
}

const BUCKET_STATUS = (statuses) => {
  if (statuses.includes('failed')) return 'failed';
  if (statuses.every((status) => status === 'completed')) return 'completed';
  if (statuses.every((status) => status === 'queued')) return 'queued';
  return 'running';
};

/**
 * Gom trạng thái từng mẫu thành tối đa `maxCells` ô để vẽ dải tiến độ.
 * Mỗi ô lấy trạng thái "xấu nhất": có lỗi thì lỗi, tất cả xong thì hoàn tất,
 * tất cả chờ thì chờ, còn lại là đang chạy. Với ít mẫu, mỗi mẫu một ô.
 */
export function bucketStatuses(statuses, maxCells = 120) {
  const total = statuses.length;
  if (total === 0) return [];
  const size = Math.max(1, Math.ceil(total / maxCells));
  const cells = [];
  for (let from = 0; from < total; from += size) {
    const slice = statuses.slice(from, from + size);
    cells.push({ status: BUCKET_STATUS(slice), from: from + 1, to: from + slice.length, count: slice.length });
  }
  return cells;
}
