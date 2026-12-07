import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ApiError } from '../src/benchmark/errors.js';
import { createHttpBackend } from '../src/benchmark/httpBackend.js';

function fakeFetch(handler) {
  const calls = [];
  const fetchImpl = async (url, options = {}) => {
    calls.push({ url, method: options.method ?? 'GET', body: options.body, headers: options.headers });
    const { status = 200, body, raw } = await handler(url, options);
    return { ok: status >= 200 && status < 300, status, json: async () => { if (raw) throw new Error('not json'); return body; } };
  };
  return { calls, fetchImpl };
}

test('gọi đúng endpoint đề xuất và gửi JSON khi tạo job', async () => {
  const { calls, fetchImpl } = fakeFetch(async (url) => ({
    status: url.endsWith('/jobs') ? 201 : 200,
    body: url.endsWith('/models') ? { models: [{ id: 'm' }] } : url.endsWith('/datasets') ? { datasets: [{ id: 'd' }] } : { job_id: 'job-1', jobs: [] },
  }));
  const api = createHttpBackend({ fetchImpl });
  assert.equal(api.mode, 'http');
  assert.deepEqual(await api.getCatalog(), { models: [{ id: 'm' }], datasets: [{ id: 'd' }], source: 'api' });
  const job = await api.createJob({ kind: 'infer', sample_ids: ['a'] });
  assert.equal(job.job_id, 'job-1');
  await api.listJobs();
  await api.getJob('job 1/x');
  await api.getRun('run-1');
  const post = calls.find((call) => call.method === 'POST');
  assert.equal(post.url, '/api/jobs');
  assert.equal(post.headers['Content-Type'], 'application/json');
  assert.deepEqual(JSON.parse(post.body), { kind: 'infer', sample_ids: ['a'] });
  assert.ok(calls.some((call) => call.url === '/api/jobs/job%201%2Fx'));
  assert.ok(calls.some((call) => call.url === '/api/runs/run-1'));
});

test('dùng thông báo lỗi tiếng Việt của API, hoặc thông báo theo mã HTTP', async () => {
  const withMessage = createHttpBackend({ fetchImpl: fakeFetch(async () => ({ status: 409, body: { error: 'Model chưa tải về.' } })).fetchImpl });
  await assert.rejects(withMessage.getJob('x'), (error) => error instanceof ApiError && error.status === 409 && error.message === 'Model chưa tải về.');
  const notJson = createHttpBackend({ fetchImpl: fakeFetch(async () => ({ status: 502, raw: true })).fetchImpl });
  await assert.rejects(notJson.listJobs(), (error) => error.status === 502 && /HTTP 502/.test(error.message));
});

test('lỗi mạng trở thành ApiError với hướng dẫn kiểm tra API', async () => {
  const down = createHttpBackend({ fetchImpl: async () => { throw new TypeError('fetch failed'); } });
  await assert.rejects(down.listJobs(), (error) => error instanceof ApiError && error.status === 0 && /npm run dev/.test(error.message));
});
