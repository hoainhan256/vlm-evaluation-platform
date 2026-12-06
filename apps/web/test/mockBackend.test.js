import assert from 'node:assert/strict';
import { test } from 'node:test';
import { validateBundle } from '../../api/src/contracts.js';
import { findDataset } from '../src/benchmark/catalog.js';
import { ApiError } from '../src/benchmark/errors.js';
import { buildJobPayload, buildRetryPayload } from '../src/benchmark/jobs.js';
import { createMockBackend } from '../src/benchmark/mockBackend.js';
import { validateScope } from '../src/benchmark/selection.js';

const timing = { queueMs: 1000, loadMs: 2000, perSampleMs: 500 };

function setup(options = {}) {
  const clock = { t: 0 };
  const backend = createMockBackend({ now: () => clock.t, timing, ...options });
  return { clock, backend };
}

function payload(modelId, count, datasetId = 'mmhal') {
  const dataset = findDataset(datasetId);
  const check = validateScope({ mode: 'first', count: String(count) }, dataset.total);
  const model = { id: modelId };
  return buildJobPayload({ model, dataset, selection: check.selection, positions: check.positions });
}

async function rejects(promise, status, pattern) {
  await assert.rejects(promise, (error) => {
    assert.ok(error instanceof ApiError);
    assert.equal(error.status, status);
    if (pattern) assert.match(error.message, pattern);
    return true;
  });
}

test('job thành công đi qua queued, nạp model, running rồi completed', async () => {
  const { clock, backend } = setup();
  const created = await backend.createJob(payload('fake-ok', 3));
  assert.equal(created.job_id, 'job-0001');
  assert.equal(created.run_id, 'run-0001');
  assert.equal(created.status, 'queued');
  assert.deepEqual(created.progress, { requested: 3, outputs: 0, failed: 0, running: 0 });

  clock.t = 999;
  assert.equal((await backend.getJob('job-0001')).status, 'queued');
  clock.t = 1000;
  let job = await backend.getJob('job-0001');
  assert.equal(job.status, 'running');
  assert.equal(job.phase, 'loading_model');
  clock.t = 3000;
  job = await backend.getJob('job-0001');
  assert.equal(job.phase, 'inference');
  assert.deepEqual(job.progress, { requested: 3, outputs: 0, failed: 0, running: 1 });
  clock.t = 4000;
  job = await backend.getJob('job-0001');
  assert.deepEqual(job.progress, { requested: 3, outputs: 2, failed: 0, running: 1 });
  clock.t = 4500;
  job = await backend.getJob('job-0001');
  assert.equal(job.status, 'completed');
  assert.equal(job.error, null);
  assert.equal(job.started_at, 1000);
  assert.equal(job.finished_at, 4500);
  assert.deepEqual(job.progress, { requested: 3, outputs: 3, failed: 0, running: 0 });
});

test('bundle của lượt chạy luôn hợp lệ theo hợp đồng v1 ở mọi thời điểm', async () => {
  const { clock, backend } = setup();
  await backend.createJob(payload('fake-flaky', 6));
  for (const t of [0, 1000, 2999, 3000, 3499, 3500, 4200, 5000, 6000, 8000]) {
    clock.t = t;
    const run = await backend.getRun('run-0001');
    assert.doesNotThrow(() => validateBundle(structuredClone(run)), `t=${t}`);
    assert.equal(run.samples.length, 6);
  }
});

test('model lỗi một số mẫu: job thất bại, chỉ chạy lại mẫu lỗi, không tính lặp', async () => {
  const { clock, backend } = setup();
  await backend.createJob(payload('fake-flaky', 6));
  clock.t = 10_000;
  const job = await backend.getJob('job-0001');
  assert.equal(job.status, 'failed');
  assert.deepEqual(job.progress, { requested: 6, outputs: 4, failed: 2, running: 0 });
  assert.match(job.error, /2\/6 mẫu bị lỗi/);

  let run = await backend.getRun('run-0001');
  assert.equal(run.status, 'failed');
  assert.deepEqual(run.samples.filter((s) => s.status === 'failed').map((s) => s.sample_id), ['mmhal-002', 'mmhal-005']);
  assert.ok(run.samples.filter((s) => s.status === 'failed').every((s) => s.response === null && s.error.includes('giả lập')));
  assert.ok(run.samples.filter((s) => s.status === 'completed').every((s) => s.response.startsWith('[giả lập]')));
  assert.equal(run.progress.outputs, 4);

  // Chạy lại đúng các mẫu lỗi.
  const retry = await backend.createJob(buildRetryPayload({ runId: 'run-0001', sampleIds: ['mmhal-002', 'mmhal-005'] }));
  assert.equal(retry.run_id, 'run-0001');
  assert.equal(retry.retry_of, 'job-0001');
  assert.equal(retry.progress.requested, 2);

  // Khi job chạy lại còn đang chờ, mẫu lỗi cũ vẫn hiển thị là lỗi, mẫu đã xong giữ nguyên.
  run = await backend.getRun('run-0001');
  assert.equal(run.samples.filter((s) => s.status === 'failed').length, 2);
  assert.equal(run.progress.outputs, 4);

  clock.t = 30_000;
  run = await backend.getRun('run-0001');
  assert.equal(run.status, 'completed');
  assert.equal(run.progress.outputs, 6);
  assert.equal(run.samples.length, 6);
  assert.doesNotThrow(() => validateBundle(structuredClone(run)));
  assert.equal((await backend.getJob(retry.job_id)).status, 'completed');
});

test('model lỗi khi nạp: job thất bại, mọi mẫu lỗi, có thể thử lại', async () => {
  const { clock, backend } = setup();
  await backend.createJob(payload('fake-load-error', 3));
  clock.t = 2999;
  assert.equal((await backend.getJob('job-0001')).phase, 'loading_model');
  clock.t = 3000;
  const job = await backend.getJob('job-0001');
  assert.equal(job.status, 'failed');
  assert.equal(job.finished_at, 3000);
  assert.match(job.error, /không nạp được trọng số/);
  assert.deepEqual(job.progress, { requested: 3, outputs: 0, failed: 3, running: 0 });
  const run = await backend.getRun('run-0001');
  assert.equal(run.status, 'failed');
  assert.ok(run.samples.every((s) => s.status === 'failed'));
  assert.doesNotThrow(() => validateBundle(structuredClone(run)));
  const retry = await backend.createJob(buildRetryPayload({ runId: 'run-0001', sampleIds: run.samples.map((s) => s.sample_id) }));
  assert.equal(retry.status, 'queued');
});

test('pilot chạy một job tại một thời điểm', async () => {
  const { clock, backend } = setup();
  await backend.createJob(payload('fake-ok', 2));   // chạy 1000 -> 4000
  await backend.createJob(payload('fake-ok', 2));   // phải chờ tới 4000
  clock.t = 3999;
  assert.equal((await backend.getJob('job-0002')).status, 'queued');
  clock.t = 4000;
  assert.equal((await backend.getJob('job-0001')).status, 'completed');
  assert.equal((await backend.getJob('job-0002')).status, 'running');
  const { jobs } = await backend.listJobs();
  assert.deepEqual(jobs.map((job) => job.job_id), ['job-0002', 'job-0001']);
  assert.notEqual(jobs[0].run_id, jobs[1].run_id);
});

test('kiểm tra payload phía "máy chủ" giả lập', async () => {
  const { clock, backend } = setup();
  const good = payload('fake-ok', 2);
  await rejects(backend.createJob(null), 400);
  await rejects(backend.createJob({ ...good, kind: 'evaluate' }), 400, /kind "infer"/);
  await rejects(backend.createJob({ ...good, config: { model_id: 'nope', dataset_id: 'mmhal' } }), 400, /Model không có/);
  await rejects(backend.createJob({ ...good, config: { model_id: 'fake-ok', dataset_id: 'nope' } }), 400, /Dataset không có/);
  await rejects(backend.createJob({ ...good, config: { model_id: 'smolvlm2-256m-video-instruct', dataset_id: 'mmhal' } }), 409, /chưa được tải về máy/);
  await rejects(backend.createJob({ ...good, sample_ids: [] }), 400, /không rỗng/);
  await rejects(backend.createJob({ ...good, sample_ids: ['mmhal-001', 'mmhal-001'] }), 400, /trùng/);
  await rejects(backend.createJob({ ...good, sample_ids: ['mmhal-097'] }), 400, /không thuộc dataset/);
  await rejects(backend.createJob({ ...good, sample_ids: ['pope-0001'] }), 400, /không thuộc dataset/);
  assert.deepEqual((await backend.listJobs()).jobs, []);

  await backend.createJob(good);
  // Job chưa kết thúc thì không cho chạy lại cùng lượt chạy.
  await rejects(backend.createJob(buildRetryPayload({ runId: 'run-0001', sampleIds: ['mmhal-001'] })), 409, /còn job đang hoạt động/);
  clock.t = 20_000;
  // Mẫu đã có đầu ra thì không chạy lại.
  await rejects(backend.createJob(buildRetryPayload({ runId: 'run-0001', sampleIds: ['mmhal-001'] })), 409, /đã có đầu ra/);
  await rejects(backend.createJob(buildRetryPayload({ runId: 'run-0001', sampleIds: ['mmhal-050'] })), 400, /không thuộc lượt chạy/);
  await rejects(backend.createJob(buildRetryPayload({ runId: 'run-9999', sampleIds: ['mmhal-001'] })), 404);
  await rejects(backend.getJob('job-9999'), 404);
  await rejects(backend.getRun('run-9999'), 404);
});

test('lưu và khôi phục trạng thái qua storage, bỏ qua dữ liệu hỏng, reset xóa sạch', async () => {
  const store = new Map();
  const storage = { getItem: (k) => store.get(k) ?? null, setItem: (k, v) => store.set(k, v), removeItem: (k) => store.delete(k) };
  const clock = { t: 0 };
  const first = createMockBackend({ now: () => clock.t, timing, storage });
  await first.createJob(payload('fake-ok', 2));
  clock.t = 2000;
  const second = createMockBackend({ now: () => clock.t, timing, storage });
  assert.equal((await second.getJob('job-0001')).status, 'running');
  const next = await second.createJob(payload('fake-ok', 1));
  assert.equal(next.job_id, 'job-0002');
  assert.equal(next.run_id, 'run-0002');

  await second.reset();
  assert.deepEqual((await second.listJobs()).jobs, []);
  assert.deepEqual((await createMockBackend({ now: () => clock.t, timing, storage }).listJobs()).jobs, []);

  store.set('vlm.benchmark.mock.v1', '{không phải json');
  assert.deepEqual((await createMockBackend({ now: () => clock.t, timing, storage }).listJobs()).jobs, []);
  const throwing = { getItem: () => null, setItem: () => { throw new Error('đầy'); }, removeItem() {} };
  const resilient = createMockBackend({ now: () => clock.t, timing, storage: throwing });
  await assert.doesNotReject(resilient.createJob(payload('fake-ok', 1)));
});

test('getCatalog trả về fixture có đánh dấu nguồn', async () => {
  const { backend } = setup();
  const catalog = await backend.getCatalog();
  assert.equal(catalog.source, 'fixture');
  assert.ok(catalog.models.length >= 3 && catalog.datasets.length === 3);
  assert.equal(backend.mode, 'mock');
});

test('đầu ra từ giao diện (phạm vi ngẫu nhiên, danh sách) được backend chấp nhận', async () => {
  const { backend } = setup();
  const dataset = findDataset('hallusionbench');
  for (const scope of [
    { mode: 'random', count: '5', seed: '3' },
    { mode: 'list', text: '1-3, 1129' },
    { mode: 'range', start: '10', end: '12' },
  ]) {
    const check = validateScope(scope, dataset.total);
    assert.equal(check.ok, true);
    const job = await backend.createJob(buildJobPayload({ model: { id: 'fake-ok' }, dataset, selection: check.selection, positions: check.positions }));
    assert.equal(job.progress.requested, check.positions.length);
    assert.deepEqual(job.selection, check.selection);
  }
});
