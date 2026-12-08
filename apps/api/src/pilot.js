import { execFile } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { mkdtemp, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import express from 'express';
import { validateBundle } from './contracts.js';
import { createPilotDetector } from './pilot-detect.js';

const runPython = promisify(execFile);
const repoRoot = fileURLToPath(new URL('../../../', import.meta.url));
const webRunId = /^web-[0-9a-f-]{36}$/;
const active = (job) => job.status === 'queued' || job.status === 'running';
const isInference = (job) => job.runner === 'b03-local';
const isDetection = (job) => job.runner === 'd04-local';

function progressOf(job, run) {
  const byId = new Map(run?.samples.map((sample) => [sample.sample_id, sample]));
  const statuses = job.sample_ids.map((id) => byId.get(id)?.status);
  return {
    requested: statuses.length,
    outputs: statuses.filter((status) => status === 'completed').length,
    failed: statuses.filter((status) => status === 'failed').length,
    running: statuses.filter((status) => status === 'running').length,
  };
}

export async function createLocalPilot(store, env = process.env) {
  if (!env.VLM_WORKER_CONFIG) return null;
  const root = resolve(repoRoot, env.VLM_ARTIFACT_ROOT || 'artifacts/runs');
  const childOptions = {
    cwd: repoRoot,
    env: { ...env, VLM_WORKER_CONFIG: resolve(repoRoot, env.VLM_WORKER_CONFIG) },
    windowsHide: true,
    timeout: 60 * 60 * 1000,
  };
  const python = env.VLM_PYTHON || 'python';
  const detector = createPilotDetector({
    root,
    invoke: async (args, options) => (await runPython(python, args, { ...childOptions, ...options })).stdout,
  });
  const { stdout } = await runPython(python, ['-m', 'worker.runner.catalog'], {
    ...childOptions, timeout: 30000,
  });
  const { models, datasets } = JSON.parse(stdout);
  const datasetById = new Map(datasets.map((dataset) => [dataset.id, dataset]));
  const modelById = new Map(models.map((model) => [model.id, model]));
  const router = express.Router();
  let work = null;
  let stopping = false;
  let submissions = Promise.resolve();

  async function readRawRun(runId) {
    if (!webRunId.test(runId)) return null;
    try {
      const bytes = await readFile(join(root, runId, 'run-bundle.json'));
      const run = validateBundle(JSON.parse(bytes.toString('utf8')));
      return run.run_id === runId
        ? { run, bytes, fingerprint: createHash('sha256').update(bytes).digest('hex') }
        : null;
    } catch (error) {
      if (error.code === 'ENOENT') return null;
      throw error;
    }
  }

  async function getRun(runId) {
    const raw = await readRawRun(runId);
    if (!raw) return null;
    let run = raw.run;
    try {
      const saved = JSON.parse(await readFile(join(root, runId, 'mmhal-evaluation.json'), 'utf8'));
      if (saved.run_fingerprint === raw.fingerprint && saved.run?.run_id === runId) {
        run = validateBundle(saved.run);
      }
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
    }
    return validateBundle(await detector.decorate(run));
  }

  async function managedJobs() {
    return (await store.listJobs()).filter((job) => isInference(job) || isDetection(job));
  }

  async function publicJob(job) {
    const { runner, runner_config, all_sample_ids, recovering, ...view } = job;
    if (job.progress) return view;
    const run = job.status === 'queued' ? null : await getRun(job.run_id);
    return {
      ...view,
      phase: job.status === 'running' && run?.status !== 'queued' && run ? 'inference' : job.phase,
      progress: progressOf(job, run),
    };
  }

  async function execute(job) {
    let directory;
    let exitCode;
    let progress = progressOf(job, null);
    try {
      const resume = job.retry_of || (job.recovering && await readRawRun(job.run_id));
      const explicitRetry = job.retry_of && !job.recovering;
      const spec = {
        job_schema_version: '0.1',
        kind: 'infer',
        job_id: job.job_id,
        run_id: job.run_id,
        mode: resume ? 'resume' : 'create',
        config: job.runner_config,
        sample_ids: job.all_sample_ids,
        retry_of: explicitRetry ? job.retry_of : null,
        retry_sample_ids: explicitRetry ? job.sample_ids : [],
      };
      directory = await mkdtemp(join(tmpdir(), 'vlm-job-'));
      const jobFile = join(directory, 'job.json');
      await writeFile(jobFile, JSON.stringify(spec), { mode: 0o600 });
      try {
        await runPython(python, ['-m', 'worker.runner', '--job', jobFile, '--artifact-root', root], childOptions);
        exitCode = 0;
      } catch (error) {
        exitCode = error.code;
        if (exitCode !== 1) console.error('B03 subprocess failed', job.job_id, exitCode ?? error.signal);
      }
      progress = progressOf(job, (await readRawRun(job.run_id))?.run);
    } catch (error) {
      console.error('Could not run B03 job', job.job_id, error.name);
    } finally {
      if (directory) await rm(directory, { recursive: true, force: true }).catch(() => {});
    }
    const completed = (exitCode === 0 || exitCode === 1) && progress.outputs === progress.requested;
    await store.updateJob(job.job_id, {
      status: completed ? 'completed' : 'failed',
      phase: 'done',
      finished_at: new Date().toISOString(),
      progress: { ...progress, running: 0 },
      result: completed ? { run_id: job.run_id } : null,
      error: completed ? null : 'Lượt suy luận chưa hoàn tất. Kiểm tra trạng thái từng mẫu và log worker.',
    }, 'running');
  }

  async function executeDetection(job) {
    let result = null;
    try {
      const raw = await readRawRun(job.run_id);
      if (raw) result = await detector.execute(raw, job.sample_ids);
    } catch (error) {
      console.error('D04 subprocess failed', job.job_id, error.code ?? error.name);
    }
    const ok = Boolean(result?.processed_sample_ids.length);
    await store.updateJob(job.job_id, {
      status: ok ? 'completed' : 'failed',
      finished_at: new Date().toISOString(),
      result,
      error: ok ? null : 'Không kiểm tra được mẫu nào. Xem lỗi kỹ thuật theo mẫu hoặc kiểm tra worker.',
    }, 'running');
  }

  async function drain() {
    while (!stopping) {
      const jobs = await managedJobs();
      const activeIds = new Set(jobs.filter(active).map((job) => job.job_id));
      const next = jobs.filter((job) => job.status === 'queued' && !activeIds.has(job.depends_on)).at(-1);
      if (!next || stopping) return;
      const claimed = await store.updateJob(next.job_id, {
        status: 'running',
        phase: 'loading_model',
        started_at: new Date().toISOString(),
      }, 'queued');
      if (claimed) {
        if (isDetection(claimed)) await executeDetection(claimed);
        else await execute(claimed);
      }
    }
  }

  function kick() {
    if (!work && !stopping) {
      work = drain()
        .catch((error) => console.error('B03 queue unavailable', error.name))
        .finally(() => { work = null; });
    }
  }

  // A poll also recovers a submission made just as the previous drain finished.
  for (const job of (await managedJobs()).filter((item) => item.status === 'running')) {
    await store.updateJob(job.job_id, { status: 'queued', phase: 'queued', recovering: true }, 'running');
  }
  const timer = setInterval(kick, 1000);
  timer.unref();
  kick();

  router.get('/models', (_request, response) => response.json({ models }));
  router.get('/datasets', (_request, response) => response.json({ datasets }));
  router.get('/jobs', async (_request, response) => {
    response.json({ jobs: await Promise.all((await managedJobs()).filter(isInference).map(publicJob)) });
  });
  router.get('/jobs/:id', async (request, response) => {
    const job = await store.getJob(request.params.id);
    if (!job || !isInference(job)) return response.status(404).json({ error: 'Job không tồn tại.' });
    return response.json(await publicJob(job));
  });
  router.patch('/jobs/:id/status', (_request, response) => {
    response.status(405).json({ error: 'Trạng thái job do worker cập nhật.' });
  });

  async function queueInferenceRetry(jobs, sampleIds) {
    const original = jobs.find((job) => !job.retry_of);
    const { run_id, model, dataset, runner_config, all_sample_ids } = original;
    return store.createJob({
      run_id, model, dataset, runner_config, all_sample_ids, retry_of: original.job_id,
      runner: 'b03-local', kind: 'infer', sample_ids: sampleIds, phase: 'queued',
    });
  }

  router.get('/runs/:id/samples/:sampleId/image', async (request, response) => {
    const raw = await readRawRun(request.params.id);
    if (!raw?.run.samples.some((sample) => sample.sample_id === request.params.sampleId && sample.image_ref)) {
      return response.status(404).json({ error: 'Không tìm thấy ảnh của mẫu.' });
    }
    const image = await detector.image(raw.run.run_id, request.params.sampleId);
    if (!image) return response.status(404).json({ error: 'Ảnh gốc không còn hoặc không khớp dữ liệu lượt chạy.' });
    response.set('X-Content-Type-Options', 'nosniff').set('Cache-Control', 'private, no-store');
    return response.type(image.content_type).send(image.bytes);
  });

  router.get('/runs/:id/detect', async (request, response) => {
    const raw = await readRawRun(request.params.id);
    if (raw?.run.dataset.id !== 'mmhal') return response.status(404).json({ error: 'Không tìm thấy lượt MMHal.' });
    const job = (await managedJobs()).find((item) => isDetection(item) && item.run_id === raw.run.run_id);
    const state = await detector.read(raw.run);
    return response.json({
      job: job ?? null,
      detector: state ? { id: state.detector_id, model_id: state.model_id, revision: state.model_revision } : null,
      errors: (state?.rows ?? []).filter((row) => row.error).map((row) => ({
        sample_id: row.sample_id, error: row.error,
      })),
    });
  });

  router.post('/runs/:id/detect', async (request, response) => {
    const submit = submissions.then(async () => {
      if (stopping) return response.status(503).json({ error: 'Worker đang dừng.' });
      const raw = await readRawRun(request.params.id);
      if (raw?.run.dataset.id !== 'mmhal') return response.status(404).json({ error: 'Không tìm thấy lượt MMHal.' });
      const run = raw.run;
      const jobs = (await managedJobs()).filter((job) => job.run_id === run.run_id);
      const inference = jobs.filter(isInference);
      if (!inference.length) return response.status(404).json({ error: 'Lượt suy luận không thuộc worker web.' });
      if (jobs.some(active)) return response.status(409).json({ error: 'Lượt chạy đã có job đang chờ hoặc đang chạy.' });
      const byId = new Map(run.samples.map((sample) => [sample.sample_id, sample]));
      const hasResponse = (sample) => sample.status === 'completed' && Boolean(sample.response?.trim());
      const sampleIds = request.body?.sample_ids ?? run.samples.filter(hasResponse).map((sample) => sample.sample_id);
      if (!Array.isArray(sampleIds) || !sampleIds.length || sampleIds.length > 100
        || new Set(sampleIds).size !== sampleIds.length || sampleIds.some((sampleId) => !byId.has(sampleId))) {
        return response.status(400).json({ error: 'Chọn ít nhất một mã mẫu hợp lệ trong lượt này.' });
      }
      const missing = sampleIds.filter((sampleId) => !hasResponse(byId.get(sampleId)));
      if (missing.some((sampleId) => byId.get(sampleId).status !== 'failed')) {
        return response.status(409).json({ error: 'Có mẫu chưa suy luận xong.', missing_inference_sample_ids: missing });
      }
      const dependency = missing.length ? await queueInferenceRetry(inference, missing) : null;
      const job = await store.createJob({
        run_id: run.run_id, kind: 'detect', runner: 'd04-local', sample_ids: sampleIds,
        depends_on: dependency?.job_id ?? null,
      });
      kick();
      return response.status(201).json(job);
    });
    submissions = submit.catch(() => {});
    return submit;
  });

  async function judgingInput(runId, response) {
    const raw = await readRawRun(runId);
    if (!raw || raw.run.dataset.id !== 'mmhal') {
      response.status(404).json({ error: 'Không tìm thấy lượt suy luận MMHal.' });
      return null;
    }
    const jobs = (await managedJobs()).filter((job) => isInference(job) && job.run_id === runId);
    const completed = raw.run.samples.filter((sample) => sample.status === 'completed');
    if (!jobs.length || jobs.some(active) || !completed.length || raw.run.samples.some((sample) => active(sample))) {
      response.status(409).json({ error: 'Đợi lượt suy luận kết thúc và có câu trả lời trước khi chấm.' });
      return null;
    }
    if (completed.some((sample) => !sample.reference?.trim() || !sample.response?.trim()
      || !Array.isArray(sample.metadata.image_content))) {
      response.status(422).json({ error: 'Có mẫu thiếu câu trả lời, tham chiếu hoặc mô tả ảnh để chấm.' });
      return null;
    }
    return { ...raw, completed };
  }

  router.get('/runs/:id/mmhal-judging', async (request, response) => {
    const input = await judgingInput(request.params.id, response);
    if (!input) return;
    const { run, completed, fingerprint } = input;
    response.json({
      run_id: run.run_id,
      run_fingerprint: fingerprint,
      judge: 'GPT-6',
      samples: completed.map((sample) => ({
        sample_id: sample.sample_id,
        image_content: sample.metadata.image_content,
        question: sample.question,
        reference: sample.reference,
        response: sample.response,
      })),
    });
  });

  router.post('/runs/:id/mmhal-judging', async (request, response) => {
    // Serialize against retries and score imports for this local API process.
    const submit = submissions.then(async () => {
      if (stopping) return response.status(503).json({ error: 'Worker đang dừng.' });
      const input = await judgingInput(request.params.id, response);
      if (!input) return;
      const { run, bytes, fingerprint } = input;
      if (request.body?.run_id !== run.run_id || request.body?.run_fingerprint !== fingerprint) {
        return response.status(409).json({ error: 'Gói điểm không khớp với lượt suy luận hiện tại. Hãy tải lại gói chấm.' });
      }
      const directory = await mkdtemp(join(tmpdir(), 'vlm-mmhal-'));
      const temporary = join(root, run.run_id, `.mmhal-evaluation-${randomUUID()}.tmp`);
      try {
        const rawFile = join(directory, 'bundle.json');
        const scoreFile = join(directory, 'scores.json');
        await writeFile(rawFile, bytes, { mode: 0o600 });
        await writeFile(scoreFile, JSON.stringify(request.body), { mode: 0o600 });
        let evaluated;
        try {
          const { stdout } = await runPython(
            python, ['-m', 'worker.evaluators', 'apply-mmhal-chat-scores', rawFile, scoreFile],
            { ...childOptions, env: { ...childOptions.env, PYTHONIOENCODING: 'utf-8' }, timeout: 30000, maxBuffer: 4 * 1024 * 1024 },
          );
          evaluated = validateBundle(JSON.parse(stdout));
        } catch (error) {
          const detail = error.stderr?.split('\n').find((line) => line.startsWith('Evaluator command failed: '));
          if (error.code === 2 && detail) {
            return response.status(422).json({ error: detail.slice('Evaluator command failed: '.length).trim() });
          }
          throw error;
        }
        if ((await readRawRun(run.run_id))?.fingerprint !== fingerprint) {
          return response.status(409).json({ error: 'Đầu ra đã thay đổi. Hãy tải lại gói chấm.' });
        }
        await writeFile(temporary, JSON.stringify({ run_fingerprint: fingerprint, run: evaluated }), { mode: 0o600 });
        await rename(temporary, join(root, run.run_id, 'mmhal-evaluation.json'));
        return response.json(evaluated);
      } finally {
        await rm(temporary, { force: true });
        await rm(directory, { recursive: true, force: true });
      }
    });
    submissions = submit.catch(() => {});
    return submit;
  });

  router.post('/jobs', async (request, response) => {
    const body = request.body;
    const ids = body?.sample_ids;
    if (body?.kind !== 'infer' || !Array.isArray(ids) || ids.length < 1 || ids.length > 100
      || ids.some((id) => typeof id !== 'string' || !id.trim()) || new Set(ids).size !== ids.length) {
      return response.status(400).json({ error: 'Chọn từ 1 đến 100 mã mẫu khác nhau cho job suy luận.' });
    }
    if (Boolean(body.config) === Boolean(body.run_id) || (body.run_id && typeof body.run_id !== 'string')) {
      return response.status(400).json({ error: 'Cần cấu hình model và dataset hoặc mã lượt chạy để thử lại.' });
    }

    // Serialize retry validation and insert in the single local API process.
    const submit = submissions.then(async () => {
      if (stopping) return response.status(503).json({ error: 'Worker đang dừng.' });
      let data;
      if (body.config) {
        const model = modelById.get(body.config.model_id);
        const dataset = datasetById.get(body.config.dataset_id);
        if (!model || !dataset || Object.keys(body.config).some((key) => !['model_id', 'dataset_id'].includes(key))) {
          return response.status(400).json({ error: 'Model hoặc dataset không có trong danh mục worker.' });
        }
        if (ids.some((id) => !dataset.sample_ids.includes(id))) {
          return response.status(400).json({ error: 'Có mã mẫu không thuộc dataset đã chọn.' });
        }
        const { sample_ids, ...datasetInfo } = dataset;
        const selection = ['first', 'random', 'range', 'list', 'all'].includes(body.selection?.mode)
          ? { mode: body.selection.mode, count: ids.length } : null;
        if (selection?.mode === 'random' && Number.isInteger(body.selection.seed)) selection.seed = body.selection.seed;
        if (selection?.mode === 'range' || selection?.mode === 'list') {
          const positions = ids.map((id) => dataset.sample_ids.indexOf(id) + 1);
          if (selection.mode === 'list') selection.positions = positions;
          else [selection.start, selection.end] = [positions[0], positions.at(-1)];
        }
        data = {
          run_id: `web-${randomUUID()}`, model, dataset: datasetInfo, selection, retry_of: null,
          runner_config: { model_id: model.id, dataset_id: dataset.id },
          all_sample_ids: ids,
        };
      } else {
        const jobs = (await managedJobs()).filter((job) => isInference(job) && job.run_id === body.run_id);
        const [latest] = jobs;
        if (!latest) return response.status(404).json({ error: 'Lượt chạy không tồn tại.' });
        if (jobs.some(active)) return response.status(409).json({ error: 'Lượt chạy còn job đang hoạt động.' });
        const run = await getRun(latest.run_id);
        const failed = new Set(run?.samples.filter((sample) => sample.status === 'failed').map((sample) => sample.sample_id));
        if (ids.some((id) => !failed.has(id))) {
          return response.status(409).json({ error: 'Chỉ có thể thử lại các mẫu bị lỗi của lượt chạy này.' });
        }
        const job = await queueInferenceRetry(jobs, ids);
        kick();
        return response.status(201).json(await publicJob(job));
      }
      const job = await store.createJob({
        ...data, runner: 'b03-local', kind: 'infer', sample_ids: ids, phase: 'queued',
      });
      kick();
      return response.status(201).json(await publicJob(job));
    });
    submissions = submit.catch(() => {});
    return submit;
  });

  return {
    router,
    getRun,
    listRuns: async () => {
      const ids = new Set((await managedJobs()).map((job) => job.run_id));
      return (await Promise.all([...ids].map(getRun))).filter(Boolean);
    },
    close: async () => {
      stopping = true;
      clearInterval(timer);
      await submissions;
      await work;
    },
  };
}
