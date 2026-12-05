
import express from 'express';
import {
  validateCreateJob,
  isValidJobStatus,
} from './job-contracts.js';

function summary({ samples, ...run }) {
  return run;
}

const ALLOWED_TRANSITIONS = {
  queued: ['running'],
  running: ['completed', 'failed'],
  completed: [],
  failed: [],
};

export function createApp(store) {
  const app = express();

  app.disable('x-powered-by');
  app.use(express.json());

  // ==========================================
  // HEALTH CHECK
  // ==========================================

  app.get('/api/health', (_request, response) => {
    response.json({
      status: 'ok',
      storage: store.mode,
    });
  });

  // ==========================================
  // RUN BUNDLE APIs
  // ==========================================

  app.get('/api/runs', async (_request, response) => {
    response.json({
      runs: (await store.list()).map(summary),
    });
  });

  app.get('/api/runs/:runId', async (request, response) => {
    const run = await store.get(request.params.runId);

    if (!run) {
      return response.status(404).json({
        error: 'Lượt chạy không tồn tại.',
      });
    }

    response.json(run);
  });

  app.get(
    '/api/runs/:runId/samples/:sampleId',
    async (request, response) => {
      const run = await store.get(request.params.runId);

      const sample = run?.samples.find(
        (item) => item.sample_id === request.params.sampleId,
      );

      if (!sample) {
        return response.status(404).json({
          error: 'Mẫu không tồn tại.',
        });
      }

      response.json(sample);
    },
  );

  // ==========================================
  // JOB APIs
  // ==========================================

  // POST /api/jobs
  // Tạo Job mới
  app.post('/api/jobs', async (request, response) => {
    let data;

    try {
      data = validateCreateJob(request.body);
    } catch (error) {
      return response.status(400).json({
        error: error.message,
      });
    }

    // Kiểm tra Run có tồn tại không
    const run = await store.get(data.run_id);

    if (!run) {
      return response.status(404).json({
        error: 'Run không tồn tại.',
      });
    }

    // Kiểm tra các sample có thuộc Run không
    const existingSampleIds = new Set(
      run.samples.map((sample) => sample.sample_id),
    );

    const invalidSampleIds = data.sample_ids.filter(
      (sampleId) => !existingSampleIds.has(sampleId),
    );

    if (invalidSampleIds.length > 0) {
      return response.status(400).json({
        error: 'Một hoặc nhiều sample_id không thuộc Run này.',
        invalid_sample_ids: invalidSampleIds,
      });
    }

    const job = await store.createJob(data);

    response.status(201).json({
      message: 'Tạo Job thành công.',
      job,
    });
  });

  // GET /api/jobs
  // Lấy danh sách Job
  app.get('/api/jobs', async (_request, response) => {
    const jobs = await store.listJobs();

    response.json({ jobs });
  });

  // GET /api/jobs/:jobId
  // Lấy chi tiết một Job
  app.get('/api/jobs/:jobId', async (request, response) => {
    const job = await store.getJob(request.params.jobId);

    if (!job) {
      return response.status(404).json({
        error: 'Job không tồn tại.',
      });
    }

    response.json(job);
  });

  // PATCH /api/jobs/:jobId/status
  // Cập nhật trạng thái Job
  app.patch(
    '/api/jobs/:jobId/status',
    async (request, response) => {
      const { status, result, error: jobError } = request.body ?? {};

      if (!isValidJobStatus(status)) {
        return response.status(400).json({
          error: 'Trạng thái Job không hợp lệ.',
        });
      }

      const job = await store.getJob(request.params.jobId);

      if (!job) {
        return response.status(404).json({
          error: 'Job không tồn tại.',
        });
      }

      const allowedStatuses = ALLOWED_TRANSITIONS[job.status];

      if (!allowedStatuses.includes(status)) {
        return response.status(409).json({
          error: `Không thể chuyển trạng thái từ ${job.status} sang ${status}.`,
        });
      }

      if (
        status === 'completed' &&
        (!result || typeof result !== 'object' || Array.isArray(result))
      ) {
        return response.status(400).json({
          error: 'Khi hoàn thành Job, result phải là một object.',
        });
      }

      if (
        status === 'failed' &&
        (typeof jobError !== 'string' || !jobError.trim())
      ) {
        return response.status(400).json({
          error: 'Khi Job thất bại, error phải là chuỗi không rỗng.',
        });
      }

      const updates = { status };

      if (status === 'completed') {
        updates.result = result;
        updates.error = null;
      }

      if (status === 'failed') {
        updates.error = jobError.trim();
      }

      const updatedJob = await store.updateJob(
        request.params.jobId,
        updates,
      );

      response.json({
        message: 'Cập nhật trạng thái Job thành công.',
        job: updatedJob,
      });
    },
  );

  // ==========================================
  // 404 HANDLER
  // ==========================================

  app.use('/api', (_request, response) => {
    response.status(404).json({
      error: 'API không tồn tại.',
    });
  });

  // ==========================================
  // ERROR HANDLER
  // ==========================================

  app.use((error, _request, response, _next) => {
    console.error(error.name);

    if (error instanceof SyntaxError && error.status === 400) {
      return response.status(400).json({
        error: 'JSON request không hợp lệ.',
      });
    }

    response.status(500).json({
      error: 'Đã xảy ra lỗi phía máy chủ.',
    });
  });

  return app;
}
