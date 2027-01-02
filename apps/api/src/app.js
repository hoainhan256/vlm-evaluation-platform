
import express from 'express';
import { readFile } from 'node:fs/promises';
import { classifyRunArchitecture, detectDatasetProfile } from '../../../shared/tasks.mjs';
import { createCloudGpuRouter } from './cloud-gpu.js';
import { createHuggingFaceRouter } from './hugging-face.js';
import { canDetect } from './pilot-detect.js';
import {
  validateCreateJob,
  isValidJobStatus,
} from './job-contracts.js';

function summary(run, pilot, savedSidecars = []) {
  const { samples, ...details } = run;
  const detector_ids = [...new Set((samples ?? []).flatMap((sample) => (sample.findings ?? []).map((item) => item.detector_id)).filter(Boolean))];
  const detected_count = (samples ?? []).filter((sample) => (sample.findings ?? []).length > 0).length;
  const dataset_profile = detectDatasetProfile(run);
  const architecture = classifyRunArchitecture({ ...details, detector_ids, detected_count, dataset_profile });
  const managedRun = run.run_id.startsWith('web-') || run.run_id.startsWith('hb-web-');
  const compactSidecars = (savedSidecars ?? []).map(({ backend, detector_id, label, detected_count: count, total_count, updated_at }) => ({
    backend, detector_id, label, detected_count: count, total_count, updated_at,
  }));
  const has_detect_history = detected_count > 0 || compactSidecars.some((item) => item.detected_count > 0);
  return {
    ...details,
    detector_ids,
    detected_count,
    saved_sidecars: compactSidecars,
    has_detect_history,
    dataset_profile,
    architecture,
    can_detect: Boolean(pilot && managedRun && canDetect(run)),
  };
}

const ALLOWED_TRANSITIONS = {
  queued: ['running'],
  running: ['completed', 'failed'],
  completed: [],
  failed: [],
};

export function createApp(store, pilot = null, {
  detectorReportPath = new URL('../../../artifacts/d05-mmhal/web-result.json', import.meta.url),
  detectorComparisonPath = new URL('../../../artifacts/d05-mmhal-v2/web-comparison.json', import.meta.url),
  hubFetch,
} = {}) {
  const app = express();

  app.disable('x-powered-by');
  if (pilot) app.use('/api/runs/:runId/mmhal-judging', express.json({ limit: '1mb' }));
  app.use(express.json());
  app.use('/api/cloud-gpu', createCloudGpuRouter({ env: process.env, fetchImpl: hubFetch }));
  app.use('/api/hugging-face', createHuggingFaceRouter(hubFetch));

  // ====================================================
  // HEALTH CHECK
  // ====================================================

  app.get('/api/health', (_request, response) => {
    response.json({
      status: 'ok',
      storage: store.mode,
    });
  });

  app.get('/api/detector-evaluation', async (_request, response) => {
    let report;
    try {
      report = JSON.parse(await readFile(detectorReportPath, 'utf8'));
    } catch (error) {
      if (error.code === 'ENOENT') {
        return response.status(404).json({ error: 'Chưa có kết quả D05 cục bộ. Chạy đánh giá trên tập đã review để tạo báo cáo.' });
      }
      throw error;
    }
    if (report.d05_schema_version !== '1.0' || !Array.isArray(report.per_sample_rows)
      || report.overall?.counts?.total_ground_truth !== report.per_sample_rows.length || !report.experiment) {
      throw new Error('Invalid D05 result');
    }
    try {
      const comparison = JSON.parse(await readFile(detectorComparisonPath, 'utf8'));
      if (report.experiment.ground_truth_sha256 && comparison.ground_truth_sha256 === report.experiment.ground_truth_sha256
        && comparison.baseline_experiment_id === report.experiment.experiment_id) {
        report.after = comparison.after;
      }
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
    }
    response.set('Cache-Control', 'no-store');
    return response.json(report);
  });

  // ====================================================
  // RUN BUNDLE API
  // Giữ nguyên các API hiện có của nhóm.
  // ====================================================

  app.get('/api/runs', async (_request, response) => {
    const allRuns = [...await store.list(), ...await (pilot?.listRuns() ?? [])];
    const runs = await Promise.all(allRuns.map(async (run) => {
      const sidecars = pilot?.listSidecars ? await pilot.listSidecars(run).catch(() => []) : [];
      return summary(run, pilot, sidecars);
    }));
    response.json({ runs });
  });

  app.get('/api/runs/:runId', async (request, response) => {
    const detectBackend = typeof request.query.detect_backend === 'string' ? request.query.detect_backend : null;
    const run = await pilot?.getRun(request.params.runId, detectBackend) ?? await store.get(request.params.runId);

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
      const run = await pilot?.getRun(request.params.runId) ?? await store.get(request.params.runId);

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

  // ====================================================
  // JOB API
  // ====================================================

  if (pilot) app.use('/api', pilot.router);
  app.get('/api/activity', (_request, response) => response.json({ active: [], paused: [] }));

  // Tạo Job mới
app.post('/api/jobs', async (request, response) => {
  let data;

  // Validate dữ liệu đầu vào.
  try {
    data = validateCreateJob(request.body);
  } catch (error) {
    return response.status(400).json({
      error: error.message,
    });
  }

  // Kiểm tra Run có tồn tại không.
  const run = await store.get(data.run_id);

  if (!run) {
    return response.status(404).json({
      error: 'Run không tồn tại.',
    });
  }

  // Kiểm tra tất cả sample_ids có thuộc Run.
  const availableSampleIds = new Set(
    run.samples.map((sample) => sample.sample_id),
  );

  const invalidSampleIds = data.sample_ids.filter(
    (id) => !availableSampleIds.has(id),
  );

  if (invalidSampleIds.length > 0) {
    return response.status(400).json({
      error: 'Một hoặc nhiều sample_id không thuộc Run này.',
      invalid_sample_ids: invalidSampleIds,
    });
  }

  const job = await store.createJob(data);

  return response.status(201).json({
    message: 'Tạo Job thành công.',
    job,
  });
});


  // Lấy danh sách Job
  app.get('/api/jobs', async (_request, response) => {
    const jobs = await store.listJobs();

    response.json({ jobs });
  });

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

  // Cập nhật trạng thái Job
  app.patch(
    '/api/jobs/:jobId/status',
    async (request, response) => {
      const { status, result, error } = request.body ?? {};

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

      const allowed = ALLOWED_TRANSITIONS[job.status] ?? [];

    if (!allowed.includes(status)) {
  return response.status(409).json({
    error: `Không thể chuyển trạng thái từ ${job.status} sang ${status}.`,
  });
}

      if (
        status === 'completed' &&
        (!result || typeof result !== 'object' || Array.isArray(result))
      ) {
        return response.status(400).json({
          error: 'result phải là một object khi Job hoàn thành.',
        });
      }

      if (
        status === 'failed' &&
        (typeof error !== 'string' || !error.trim())
      ) {
        return response.status(400).json({
          error: 'error phải là chuỗi không rỗng khi Job thất bại.',
        });
      }

      const updates = { status };

      if (status === 'completed') {
        updates.result = result;
        updates.error = null;
      }

      if (status === 'failed') {
        updates.result = null;
        updates.error = error.trim();
      }

      const updatedJob = await store.updateJob(
        request.params.jobId,
        updates,
        job.status,
      );

      if (!updatedJob) {
        return response.status(409).json({
          error: 'Job đã được cập nhật bởi tiến trình khác.',
        });
      }

      response.json({
  message: 'Cập nhật trạng thái Job thành công.',
  job: updatedJob,
});
    },
  );

  // ====================================================
  // 404 + ERROR HANDLING
  // ====================================================

  app.use('/api', (_request, response) => {
    response.status(404).json({
      error: 'API không tồn tại.',
    });
  });

  app.use((error, _request, response, _next) => {
    if (error.type === 'entity.too.large') {
      return response.status(413).json({ error: 'Tệp JSON vượt quá dung lượng cho phép.' });
    }
    // JSON gửi lên không hợp lệ.
    if (error instanceof SyntaxError && error.status === 400) {
      return response.status(400).json({
        error: 'Request body JSON không hợp lệ.',
      });
    }

    console.error(error.name);

    response.status(500).json({
      error: 'Không thể xử lý yêu cầu API.',
    });
  });

  return app;
}
