// Client HTTP cùng giao diện với mockBackend.js, để nối vào API thật của B02.
//
// ĐỀ XUẤT endpoint (chưa tồn tại; B02 và nhóm cần thống nhất, xem docs/B01_FRONTEND_BENCHMARK.md):
//   GET  /api/models      -> { models: [...] }
//   GET  /api/datasets    -> { datasets: [...] }
//   POST /api/jobs        -> job vừa tạo (HTTP 201 hoặc 200)
//   GET  /api/jobs        -> { jobs: [...] }
//   GET  /api/jobs/:id    -> job
//   GET  /api/runs/:id    -> run bundle đầy đủ (endpoint này đã có)
// Lỗi trả về dạng { error: "thông báo tiếng Việt" } như các endpoint hiện có.

import { ApiError } from './errors.js';

export function createHttpBackend({ baseUrl = '/api', fetchImpl = (...args) => fetch(...args) } = {}) {
  async function request(path, { method = 'GET', body } = {}) {
    let response;
    try {
      response = await fetchImpl(`${baseUrl}${path}`, {
        method,
        headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
        body: body === undefined ? undefined : JSON.stringify(body),
      });
    } catch {
      throw new ApiError('Không kết nối được tới API. Kiểm tra API đã chạy chưa (npm run dev).', { status: 0 });
    }
    let data = null;
    try {
      data = await response.json();
    } catch {
      // Phản hồi không phải JSON: dùng thông báo theo mã HTTP bên dưới.
    }
    if (!response.ok) {
      const message = typeof data?.error === 'string' ? data.error : `API trả về lỗi HTTP ${response.status}.`;
      throw new ApiError(message, { status: response.status, details: data });
    }
    return data;
  }

  const encode = encodeURIComponent;

  return {
    mode: 'http',
    describe: 'Đang gọi API thật qua /api.',

    async getCatalog() {
      const [{ models }, { datasets }] = await Promise.all([request('/models'), request('/datasets')]);
      return { models, datasets, source: 'api' };
    },
    createJob: (payload) => request('/jobs', { method: 'POST', body: payload }),
    listJobs: () => request('/jobs'),
    getJob: (jobId) => request(`/jobs/${encode(jobId)}`),
    getRun: (runId) => request(`/runs/${encode(runId)}`),
  };
}
