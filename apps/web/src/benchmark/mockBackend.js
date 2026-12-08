// Backend GIẢ LẬP chạy hoàn toàn trong trình duyệt, dùng khi API ghi (B02) và
// worker thật (B03/B04) chưa sẵn sàng. Giao diện của đối tượng này trùng với
// httpBackend.js, nên đổi sang API thật không cần sửa màn hình.
//
// Cách mô phỏng: khi tạo job, lịch chạy và kết quả từng mẫu được tính một lần
// (xác định, không dùng ngẫu nhiên). Trạng thái tại thời điểm `now()` được suy
// ra từ lịch đó, nên kiểm thử bằng đồng hồ giả và tải lại trang không mất tiến độ.
//
// Quy tắc mô phỏng:
// - Pilot chạy một job tại một thời điểm: job sau chờ job trước xong.
// - 'fake-load-error': job thất bại ngay khi nạp model, không mẫu nào có đầu ra.
// - 'fake-flaky': lần chạy đầu, các mẫu ở vị trí thứ 2, 5, 8... trong job bị lỗi.
//   Chạy lại (cùng run_id) thì các mẫu đó thành công.
// - Model còn lại luôn thành công. Mọi đầu ra đều ghi rõ là giả lập.

import { CATALOG_SOURCE, DATASETS, MODELS, findDataset, findModel, positionOfSampleId } from './catalog.js';
import { ApiError } from './errors.js';

const STORAGE_KEY = 'vlm.benchmark.mock.v2';
const LOAD_ERROR = 'Lỗi giả lập: không nạp được trọng số model (thiếu tệp checkpoint).';
const SAMPLE_ERROR = 'Lỗi giả lập: hết bộ nhớ GPU khi xử lý mẫu này.';

const DEFAULTS = { queueMs: 1200, loadMs: 2500, perSampleMs: 700 };

function emptyState() {
  return { jobSeq: 0, runSeq: 0, lastEndAt: 0, jobs: [] };
}

function pad(number, width = 4) {
  return String(number).padStart(width, '0');
}

export function createMockBackend({
  now = () => Date.now(),
  storage = null,
  timing = {},
  models = MODELS,
  datasets = DATASETS,
} = {}) {
  const { queueMs, loadMs, perSampleMs } = { ...DEFAULTS, ...timing };
  let state = load();

  function load() {
    if (!storage) return emptyState();
    try {
      const parsed = JSON.parse(storage.getItem(STORAGE_KEY) ?? 'null');
      if (parsed && Array.isArray(parsed.jobs) && Number.isFinite(parsed.jobSeq) && Number.isFinite(parsed.runSeq)) return { ...emptyState(), ...parsed };
    } catch {
      // Dữ liệu cũ hỏng: bỏ qua và bắt đầu lại.
    }
    return emptyState();
  }

  function save() {
    if (!storage) return;
    try {
      storage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch {
      // Hết dung lượng hoặc bị chặn: bản giả lập vẫn chạy trong bộ nhớ.
    }
  }

  // ---- Suy trạng thái từ lịch -------------------------------------------------

  function evaluate(job, at) {
    const { start_at: startAt, load_ms: load, per_sample_ms: per, outcomes, load_error: loadError } = job.schedule;
    const total = outcomes.length;
    const loadEnd = startAt + load;
    if (at < startAt) return { status: 'queued', phase: 'queued', done: 0, startedAt: null, finishedAt: null };
    if (at < loadEnd) return { status: 'running', phase: 'loading_model', done: 0, startedAt: startAt, finishedAt: null };
    if (loadError) return { status: 'failed', phase: 'done', done: 0, startedAt: startAt, finishedAt: loadEnd, loadFailed: true };
    const done = Math.min(total, Math.floor((at - loadEnd) / per));
    if (done < total) return { status: 'running', phase: 'inference', done, startedAt: startAt, finishedAt: null };
    const failed = outcomes.filter((outcome) => !outcome.ok).length;
    return {
      status: failed > 0 ? 'failed' : 'completed',
      phase: 'done',
      done,
      startedAt: startAt,
      finishedAt: loadEnd + total * per,
    };
  }

  function sampleStates(job, ev) {
    const { outcomes } = job.schedule;
    return outcomes.map((outcome, index) => {
      if (ev.loadFailed) return { sample_id: outcome.sample_id, status: 'failed', response: null, error: job.schedule.load_error };
      if (index < ev.done) {
        return outcome.ok
          ? { sample_id: outcome.sample_id, status: 'completed', response: outcome.response, error: null }
          : { sample_id: outcome.sample_id, status: 'failed', response: null, error: outcome.error };
      }
      if (index === ev.done && ev.phase === 'inference') {
        return { sample_id: outcome.sample_id, status: 'running', response: null, error: null };
      }
      return { sample_id: outcome.sample_id, status: 'queued', response: null, error: null };
    });
  }

  function viewJob(job, at = now()) {
    const ev = evaluate(job, at);
    const states = sampleStates(job, ev);
    const count = (status) => states.filter((sample) => sample.status === status).length;
    const failed = count('failed');
    let error = null;
    if (ev.loadFailed) error = job.schedule.load_error;
    else if (ev.status === 'failed') error = `${failed}/${states.length} mẫu bị lỗi. Có thể chạy lại riêng các mẫu này.`;
    return {
      job_id: job.job_id,
      kind: job.kind,
      run_id: job.run_id,
      retry_of: job.retry_of,
      status: ev.status,
      phase: ev.phase,
      created_at: job.created_at,
      started_at: ev.startedAt,
      finished_at: ev.finishedAt,
      model: job.model,
      dataset: job.dataset,
      selection: job.selection,
      progress: { requested: states.length, outputs: count('completed'), failed, running: count('running') },
      error,
    };
  }

  function jobsOfRun(runId) {
    return state.jobs.filter((job) => job.run_id === runId);
  }

  function runSamples(runId, at) {
    const merged = new Map();
    for (const job of jobsOfRun(runId)) {
      const ev = evaluate(job, at);
      for (const sample of sampleStates(job, ev)) {
        const previous = merged.get(sample.sample_id);
        // Mẫu đang chờ trong job sau không xóa kết quả của job trước.
        if (sample.status === 'queued' && previous) continue;
        merged.set(sample.sample_id, sample);
      }
    }
    return [...merged.values()];
  }

  function buildRun(runId, at = now()) {
    const jobs = jobsOfRun(runId);
    if (jobs.length === 0) throw new ApiError('Lượt chạy không tồn tại.', { status: 404 });
    const first = jobs[0];
    const dataset = findDataset(first.dataset.id, datasets);
    const samples = runSamples(runId, at).map((sample) => {
      const position = positionOfSampleId(dataset, sample.sample_id);
      const base = {
        sample_id: sample.sample_id,
        question: `Câu hỏi giả lập số ${position} của ${dataset.label}`,
        image_ref: null,
        reference: null,
        metadata: { position },
        status: sample.status,
        response: sample.response,
        evaluation: null,
        findings: [],
      };
      return sample.error ? { ...base, error: sample.error } : base;
    });
    const latest = viewJob(jobs[jobs.length - 1], at);
    let status = latest.status;
    if (status === 'completed' || status === 'failed') {
      status = samples.some((sample) => sample.status === 'failed') ? 'failed' : 'completed';
    }
    return {
      schema_version: '1.0',
      run_id: runId,
      source: 'synthetic_demo',
      model: first.model,
      dataset: first.dataset,
      status,
      progress: { requested: samples.length, outputs: samples.filter((sample) => sample.status === 'completed').length },
      benchmark: null,
      samples,
    };
  }

  // ---- Kiểm tra payload (mô phỏng việc kiểm tra phía máy chủ) ------------------

  function requireSampleIds(payload) {
    const ids = payload.sample_ids;
    if (!Array.isArray(ids) || ids.length === 0 || ids.some((id) => typeof id !== 'string' || !id)) {
      throw new ApiError('sample_ids phải là danh sách mã mẫu không rỗng.', { status: 400 });
    }
    if (new Set(ids).size !== ids.length) throw new ApiError('sample_ids có mã mẫu bị trùng.', { status: 400 });
    return ids;
  }

  function planNewRun(payload, ids) {
    const model = findModel(payload.config?.model_id, models);
    const dataset = findDataset(payload.config?.dataset_id, datasets);
    if (!model) throw new ApiError('Model không có trong danh mục.', { status: 400 });
    if (!dataset) throw new ApiError('Dataset không có trong danh mục.', { status: 400 });
    if (model.availability !== 'ready') {
      throw new ApiError(`Model "${model.label}" chưa được tải về máy nên chưa thể chạy.`, { status: 409 });
    }
    const invalid = ids.find((id) => positionOfSampleId(dataset, id) === null);
    if (invalid) throw new ApiError(`Mã mẫu "${invalid}" không thuộc dataset ${dataset.label}.`, { status: 400 });
    return {
      model: { id: model.id, label: model.label, revision: model.revision },
      dataset: { id: dataset.id, label: dataset.label, revision: null },
      runId: null,
      retryOf: null,
    };
  }

  function planRetry(payload, ids, at) {
    const runId = payload.run_id;
    const jobs = jobsOfRun(runId);
    if (jobs.length === 0) throw new ApiError('Lượt chạy không tồn tại.', { status: 404 });
    if (jobs.some((job) => ['queued', 'running'].includes(evaluate(job, at).status))) {
      throw new ApiError('Lượt chạy này vẫn còn job đang hoạt động. Hãy đợi job kết thúc.', { status: 409 });
    }
    const current = new Map(runSamples(runId, at).map((sample) => [sample.sample_id, sample]));
    for (const id of ids) {
      const sample = current.get(id);
      if (!sample) throw new ApiError(`Mẫu "${id}" không thuộc lượt chạy ${runId}.`, { status: 400 });
      if (sample.status === 'completed') throw new ApiError(`Mẫu "${id}" đã có đầu ra, không cần chạy lại.`, { status: 409 });
    }
    const first = jobs[0];
    return { model: first.model, dataset: first.dataset, runId, retryOf: jobs[jobs.length - 1].job_id };
  }

  function planOutcomes({ model, runId, ids }) {
    const previousAttempts = (sampleId) => jobsOfRun(runId).filter((job) => job.schedule.outcomes.some((o) => o.sample_id === sampleId)).length;
    return ids.map((sampleId, index) => {
      const attempt = previousAttempts(sampleId) + 1;
      const fails = model.id === 'fake-flaky' && attempt === 1 && index % 3 === 1;
      return fails
        ? { sample_id: sampleId, ok: false, error: SAMPLE_ERROR }
        : { sample_id: sampleId, ok: true, response: `[giả lập] Đầu ra mẫu của ${model.label} cho ${sampleId}.` };
    });
  }

  // ---- Giao diện công khai (cùng hình dạng với httpBackend) --------------------

  return {
    mode: 'mock',
    describe: 'Backend giả lập chạy trong trình duyệt. Không gọi GPU hay API thật.',

    async getCatalog() {
      return { models, datasets, source: CATALOG_SOURCE };
    },

    async createJob(payload) {
      if (!payload || typeof payload !== 'object') throw new ApiError('Payload không hợp lệ.', { status: 400 });
      if (payload.kind !== 'infer') {
        throw new ApiError('Bản giả lập chỉ hỗ trợ kind "infer". Chấm điểm và detect do nhóm khác bổ sung.', { status: 400 });
      }
      const at = now();
      const ids = requireSampleIds(payload);
      const plan = payload.run_id ? planRetry(payload, ids, at) : planNewRun(payload, ids);
      state.jobSeq += 1;
      if (!plan.runId) {
        state.runSeq += 1;
        plan.runId = `run-${pad(state.runSeq)}`;
      }
      const loadError = plan.model.id === 'fake-load-error' ? LOAD_ERROR : null;
      const startAt = Math.max(at + queueMs, state.lastEndAt);
      const endAt = startAt + loadMs + (loadError ? 0 : ids.length * perSampleMs);
      state.lastEndAt = endAt;
      const job = {
        job_id: `job-${pad(state.jobSeq)}`,
        kind: 'infer',
        run_id: plan.runId,
        retry_of: plan.retryOf,
        created_at: at,
        model: plan.model,
        dataset: plan.dataset,
        selection: payload.selection ?? null,
        schedule: {
          start_at: startAt,
          load_ms: loadMs,
          per_sample_ms: perSampleMs,
          load_error: loadError,
          outcomes: planOutcomes({ model: plan.model, runId: plan.runId, ids }),
        },
      };
      state.jobs.push(job);
      save();
      return viewJob(job, at);
    },

    async listJobs() {
      const at = now();
      return { jobs: state.jobs.map((job) => viewJob(job, at)).reverse() };
    },

    async getJob(jobId) {
      const job = state.jobs.find((item) => item.job_id === jobId);
      if (!job) throw new ApiError('Job không tồn tại.', { status: 404 });
      return viewJob(job);
    },

    async getRun(runId) {
      return buildRun(runId);
    },

    /** Chỉ có ở bản giả lập: xóa mọi job và lượt chạy giả lập. */
    async reset() {
      state = emptyState();
      save();
    },
  };
}
