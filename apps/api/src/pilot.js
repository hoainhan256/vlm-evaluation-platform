import { execFile } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import express from 'express';
import { API_PROVIDER_PRESETS, GEMINI_DEFAULTS, MMHAL_BACKENDS, MMHAL_LOCAL_JUDGES, isMMHal } from '../../../shared/tasks.mjs';
import { validateBundle } from './contracts.js';
import { canDetect, eligibleSample, createPilotDetector, isHubSample, normalizeMMHalBackend } from './pilot-detect.js';
import { createHubRunner, readHubImage } from './hub-runner.js';
import { createHuggingFaceRouter } from './hugging-face.js';

const runPython = promisify(execFile);
const repoRoot = fileURLToPath(new URL('../../../', import.meta.url));
const webRunId = /^web-[0-9a-f-]{36}$/;
const active = (job) => job.status === 'queued' || job.status === 'running';
const isInference = (job) => job.runner === 'b03-local' || job.runner === 'hf-benchmark';
const isDetection = (job) => job.runner === 'd04-local';
const isKaggle = (job) => job.runner === 'hf-benchmark' && job.runner_config.execution === 'kaggle';
const DETECTION_BATCH_SIZE = 100;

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

export async function createLocalPilot(store, env = process.env, {
  invoke = runPython, hubFetch, pollMs,
} = {}) {
  if (!env.VLM_WORKER_CONFIG && env.VLM_HF_BENCHMARK === '0') return null;
  const root = resolve(repoRoot, env.VLM_ARTIFACT_ROOT || 'artifacts/runs');
  const inferenceTimeout = Number(env.VLM_INFERENCE_TIMEOUT_MS ?? 60 * 60 * 1000);
  const hubLimit = Number(env.VLM_HUB_MAX_SAMPLES ?? 10_000);
  if (!Number.isSafeInteger(inferenceTimeout) || inferenceTimeout < 1 || inferenceTimeout > 2_147_483_647) {
    throw new Error('VLM_INFERENCE_TIMEOUT_MS must be a positive timeout in milliseconds.');
  }
  if (!Number.isSafeInteger(hubLimit) || hubLimit < 1 || hubLimit > 10_000) {
    throw new Error('VLM_HUB_MAX_SAMPLES must be between 1 and 10000.');
  }
  const childOptions = {
    cwd: repoRoot,
    env: { ...env, ...(env.VLM_WORKER_CONFIG ? { VLM_WORKER_CONFIG: resolve(repoRoot, env.VLM_WORKER_CONFIG) } : {}) },
    windowsHide: true,
    timeout: 60 * 60 * 1000,
  };
  const projectPython = resolve(repoRoot, process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python');
  const python = env.VLM_PYTHON || (existsSync(projectPython) ? projectPython : 'python');
  const hubCheck = createHuggingFaceRouter(hubFetch).checkSources;
  const hub = createHubRunner({
    root, python, env, inferenceTimeout, pollMs,
    invoke: (executable, args, options) => invoke(executable, args, { ...childOptions, ...options }),
  });
  const shutdown = new AbortController();
  const ephemeralDetectKeys = new Map();
  const autoJudgeJobs = new Map();
  const hasJudgeEnvKey = () => Boolean(
    env.MMHAL_JUDGE_API_KEY?.trim()
    || env.MMHAL_API_KEY?.trim()
    || env.GEMINI_API_KEY?.trim()
    || env.BEEKNOEE_API_KEY?.trim()
    || env.OPENAI_API_KEY?.trim(),
  );
  async function readAutoJudgeStatus(runId) {
    const job = autoJudgeJobs.get(runId);
    if (!job) return null;
    if (job.status === 'running' && job.progress_file) {
      try {
        const progress = JSON.parse(await readFile(job.progress_file, 'utf8'));
        if (Number.isInteger(progress.completed_count)) job.completed_count = progress.completed_count;
        if (Number.isInteger(progress.total_count)) job.total_count = progress.total_count;
        if (typeof progress.current_sample_id === 'string') job.current_sample_id = progress.current_sample_id;
      } catch {
        // Progress file may not exist yet or be mid-replace.
      }
    }
    const { progress_file, ...publicView } = job;
    return publicView;
  }
  const detector = createPilotDetector({
    root,
    invoke: async (args, options = {}) => {
      const { extraEnv, ...rest } = options;
      const mergedEnv = extraEnv ? { ...childOptions.env, ...extraEnv } : childOptions.env;
      return (await invoke(python, args, { ...childOptions, ...rest, env: mergedEnv })).stdout;
    },
  });
  const { models, datasets } = env.VLM_WORKER_CONFIG
    ? JSON.parse((await runPython(python, ['-m', 'worker.runner.catalog'], { ...childOptions, timeout: 30000 })).stdout)
    : { models: [], datasets: [] };
  const datasetById = new Map(datasets.map((dataset) => [dataset.id, dataset]));
  const modelById = new Map(models.map((model) => [model.id, model]));
  const router = express.Router();
  const work = new Map();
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
        const executable = job.runner_config.model_id === 'phi4-multimodal-instruct'
          ? env.VLM_PHI4_PYTHON || python : python;
        await runPython(executable, ['-m', 'worker.runner', '--job', jobFile, '--artifact-root', root], {
          ...childOptions, timeout: inferenceTimeout,
        });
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
    const result = job.result ?? {
      processed_sample_ids: [], missing_inference_sample_ids: [], technical_error_count: 0, attempted_count: 0,
    };
    let failed = false;
    let customError = null;
    try {
      const raw = await readRawRun(job.run_id);
      if (!raw) throw new Error('Missing benchmark output');
      const needsApiKey = job.detect_config?.backend === 'tri-jury-api';
      if (needsApiKey && !ephemeralDetectKeys.has(job.job_id) && !hasJudgeEnvKey()) {
        customError = 'API server vừa khởi động lại nên API key nhập tạm trên web không còn trong bộ nhớ. Các mẫu đã chạy theo lô vẫn được lưu nguyên; hãy nhập lại API key (hoặc thêm GEMINI_API_KEY vào .env) rồi bấm tiếp tục các mẫu còn lại.';
        throw new Error(customError);
      }
      const detectOpts = {
        ...(job.detect_config ?? {}),
        ...(ephemeralDetectKeys.has(job.job_id) ? { api_key: ephemeralDetectKeys.get(job.job_id) } : {}),
      };
      const batchSize = isMMHal(raw.run) ? 8 : DETECTION_BATCH_SIZE;
      while (result.attempted_count < job.sample_ids.length) {
        if (stopping) return;
        const batch = job.sample_ids.slice(result.attempted_count, result.attempted_count + batchSize);
        const checked = await detector.execute(raw, batch, detectOpts);
        result.processed_sample_ids.push(...checked.processed_sample_ids);
        result.missing_inference_sample_ids.push(...checked.missing_inference_sample_ids);
        result.technical_error_count += checked.technical_error_count;
        result.attempted_count += batch.length;
        await store.updateJob(job.job_id, { phase: 'detecting', result }, 'running');
      }
    } catch (error) {
      failed = true;
      console.error('D04 subprocess failed', job.job_id, error.code ?? error.name);
    } finally {
      ephemeralDetectKeys.delete(job.job_id);
    }
    const ok = !failed && result.processed_sample_ids.length > 0;
    await store.updateJob(job.job_id, {
      status: ok ? 'completed' : 'failed',
      finished_at: new Date().toISOString(),
      result,
      error: ok ? null : (customError || 'Lượt Detect chưa hoàn tất. Kết quả đã lưu theo lô vẫn có thể xem. Hãy kiểm tra lại các mẫu còn lại.'),
    }, 'running');
  }

  async function executeHub(job) {
    const update = (patch) => store.updateJob(job.job_id, patch, 'running');
    let bundle;
    let error = null;
    try {
      bundle = await hub.run(job, (phase) => update({ phase }), (kaggle_run) => update({ kaggle_run }), shutdown.signal);
      if (bundle.status === 'failed') error = 'Một số mẫu lỗi kỹ thuật. Xem trạng thái từng mẫu.';
    } catch (failure) {
      if (shutdown.signal.aborted && job.runner_config.execution === 'kaggle') return;
      error = failure instanceof SyntaxError ? 'Không đọc được JSON kết quả từ worker.' : failure.message;
    }
    await update({
      status: error ? 'failed' : 'completed', phase: 'done', error,
      progress: progressOf(job, bundle), finished_at: new Date().toISOString(),
    });
  }

  async function drain(kaggleLane) {
    while (!stopping) {
      const jobs = await managedJobs();
      const activeIds = new Set(jobs.filter(active).map((job) => job.job_id));
      const next = jobs.filter((job) =>
        job.status === 'queued' && isKaggle(job) === kaggleLane && !activeIds.has(job.depends_on)).at(-1);
      if (!next || stopping) return;
      const claimed = await store.updateJob(next.job_id, {
        status: 'running',
        phase: 'loading_model',
        started_at: next.recovering && next.started_at ? next.started_at : new Date().toISOString(),
      }, 'queued');
      if (claimed) {
        if (isDetection(claimed)) await executeDetection(claimed);
        else if (claimed.runner === 'hf-benchmark') await executeHub(claimed);
        else await execute(claimed);
      }
    }
  }

  function kick() {
    if (stopping) return;
    for (const kaggleLane of [false, true]) {
      if (work.has(kaggleLane)) continue;
      const task = drain(kaggleLane)
        .catch((error) => console.error('Benchmark queue unavailable', error.name))
        .finally(() => work.delete(kaggleLane));
      work.set(kaggleLane, task);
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
  router.get('/activity', async (_request, response) => {
    const jobs = await managedJobs();
    const inferByRun = new Map();
    for (const job of jobs) {
      if (isInference(job) && !inferByRun.has(job.run_id)) inferByRun.set(job.run_id, job);
    }
    const activeTasks = [];
    for (const job of jobs) {
      if (!active(job)) continue;
      if (isDetection(job)) {
        const raw = await readRawRun(job.run_id);
        const run = raw?.run;
        const backend = job.detect_config?.backend ?? null;
        const methodText = backend === 'tri-jury-api'
          ? `Tri-Jury v1 · API (${job.detect_config?.api_model || GEMINI_DEFAULTS.model})`
          : backend === 'tri-jury'
            ? 'Tri-Jury v1 · Gemma-4-12B cục bộ'
            : 'Kiểm tra theo giao thức';
        activeTasks.push({
          id: job.job_id,
          kind: 'detect',
          status: job.status,
          phase: job.phase ?? 'detecting',
          run_id: job.run_id,
          job_id: job.job_id,
          backend,
          title: `Detect ảo giác · ${run?.dataset?.label || 'Benchmark'}`,
          subtitle: `${run?.model?.label || job.run_id} · ${methodText}`,
          completed: job.result?.attempted_count ?? 0,
          total: job.sample_ids.length,
          started_at: job.started_at ?? job.created_at ?? null,
          route: 'detect',
        });
      } else if (isInference(job)) {
        const view = await publicJob(job);
        const prog = view.progress ?? { outputs: 0, requested: job.sample_ids.length };
        activeTasks.push({
          id: job.job_id,
          kind: 'infer',
          status: job.status,
          phase: job.phase ?? job.status,
          run_id: job.run_id,
          job_id: job.job_id,
          monitor_job_id: job.job_id,
          title: `Chạy benchmark · ${job.dataset?.label || 'Dataset'}`,
          subtitle: job.model?.label || job.run_id,
          completed: prog.outputs ?? 0,
          total: prog.requested ?? job.sample_ids.length,
          started_at: job.started_at ?? job.created_at ?? null,
          route: 'monitor',
        });
      }
    }
    for (const runId of autoJudgeJobs.keys()) {
      const judgeJob = await readAutoJudgeStatus(runId);
      if (!judgeJob || judgeJob.status !== 'running') continue;
      const raw = await readRawRun(runId);
      const run = raw?.run;
      const monitorJob = inferByRun.get(runId);
      activeTasks.push({
        id: judgeJob.job_id,
        kind: 'judge',
        status: 'running',
        phase: 'judging',
        run_id: runId,
        job_id: judgeJob.job_id,
        monitor_job_id: monitorJob?.job_id ?? null,
        title: `Chấm điểm MMHal (B06) · ${judgeJob.judge_label}`,
        subtitle: `${run?.model?.label || runId} · ${run?.dataset?.label || 'MMHal-Bench'}`,
        completed: judgeJob.completed_count ?? 0,
        total: judgeJob.total_count ?? 0,
        started_at: judgeJob.started_at ?? null,
        route: 'monitor',
      });
    }
    response.set('Cache-Control', 'no-store');
    return response.json({ active: activeTasks });
  });
  router.get('/hugging-face/execution', (_request, response) => response.json({
    local: env.VLM_HF_BENCHMARK !== '0', kaggle: env.VLM_HF_BENCHMARK !== '0' && store.mode === 'mongo' && hub.kaggleConfigured,
    phi4_local: Boolean(env.VLM_PHI4_PYTHON), max_samples: hubLimit,
  }));
  router.post('/hugging-face/jobs', async (request, response) => {
    const body = request.body;
    if (env.VLM_HF_BENCHMARK === '0') return response.status(409).json({ error: 'Benchmark Hub bị tắt trên backend.' });
    const offset = body?.offset ?? 0;
    if (!['local', 'kaggle'].includes(body?.execution) || !Number.isInteger(body.count)
      || body.count < 1 || !Number.isInteger(offset) || offset < 0 || offset > 1_000_000) {
      return response.status(400).json({ error: 'Chọn nơi chạy, số mẫu nguyên dương và vị trí bắt đầu hợp lệ.' });
    }
    if (body.count > hubLimit) {
      return response.status(400).json({ error: `Giới hạn hệ thống là ${hubLimit.toLocaleString('vi-VN')} mẫu mỗi lượt.` });
    }
    if (body.execution === 'kaggle' && (store.mode !== 'mongo' || !hub.kaggleConfigured)) {
      return response.status(409).json({ error: 'Kaggle cần MongoDB và VLM_KAGGLE_USERNAME trên backend.' });
    }
    let sources;
    try {
      sources = await hubCheck(body);
    } catch (error) {
      return response.status(error.status || 502).json({ error: error.message });
    }
    if (!sources.compatible) return response.status(422).json({ error: sources.errors.join(' ') });
    if (sources.model.revision !== body.model_revision || sources.dataset.revision !== body.dataset_revision) {
      return response.status(409).json({ error: 'Nguồn trên Hub đã đổi phiên bản. Kiểm tra tương thích lại trước khi chạy.' });
    }
    if (body.execution === 'local' && sources.model.adapter === 'phi4' && !env.VLM_PHI4_PYTHON) {
      return response.status(409).json({ error: 'Chạy Phi-4 qua Kaggle hoặc cấu hình môi trường Python dành cho Phi-4.' });
    }
    if (sources.total !== null && offset + body.count > sources.total) {
      const remaining = Math.max(0, sources.total - offset).toLocaleString('vi-VN');
      return response.status(422).json({ error: `Split chỉ còn ${remaining} mẫu từ vị trí bắt đầu đã chọn.` });
    }
    if (stopping) return response.status(503).json({ error: 'Worker đang dừng.' });
    const run_id = `web-${randomUUID()}`;
    const sample_ids = Array.from({ length: body.count }, (_, index) => `hf-${String(offset + index).padStart(4, '0')}`);
    const runner_config = {
      run_id, sample_ids, model: sources.model, dataset: sources.dataset, protocol: sources.protocol,
      columns: Object.fromEntries(['image', 'question', 'reference', 'imageContent', 'options', 'pairKey', 'figureId']
        .filter((key) => typeof body.columns[key] === 'string' && body.columns[key]).map((key) => [key, body.columns[key]])),
      execution: body.execution, offset, max_new_tokens: ['yes-no', 'pope', 'hallusionbench', 'mmmu-pro'].includes(sources.protocol) ? 32 : 256,
    };
    const job = await store.createJob({
      run_id, kind: 'infer', runner: 'hf-benchmark', runner_config, sample_ids,
      execution: body.execution, retry_supported: false, phase: 'queued',
      model: { id: sources.model.id, label: sources.model.id, revision: sources.model.revision },
      dataset: { id: sources.dataset.id, label: `${sources.dataset.id} · ${sources.dataset.config}/${sources.dataset.split}`, revision: sources.dataset.revision },
      selection: offset === 0 ? { mode: 'first', count: body.count } : { mode: 'range', start: offset + 1, end: offset + body.count },
    });
    kick();
    return response.status(201).json(await publicJob(job));
  });
  router.post('/hugging-face/jobs/:id/collect', async (request, response) => {
    const job = await store.getJob(request.params.id);
    if (job?.runner !== 'hf-benchmark' || !job.kaggle_run || job.status !== 'failed') {
      return response.status(409).json({ error: 'Lượt này chưa có kết quả Kaggle cần tải lại.' });
    }
    if (await readRawRun(job.run_id)) return response.status(409).json({ error: 'Kết quả của lượt này đã lưu.' });
    const queued = await store.updateJob(job.job_id, {
      status: 'queued', phase: 'queued', error: null, progress: null, finished_at: null,
    }, 'failed');
    if (!queued) return response.status(409).json({ error: 'Trạng thái lượt chạy đã thay đổi.' });
    kick();
    return response.json(await publicJob(queued));
  });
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
    const sample = raw?.run.samples.find((item) => item.sample_id === request.params.sampleId && item.image_ref);
    if (!sample) {
      return response.status(404).json({ error: 'Không tìm thấy ảnh của mẫu.' });
    }
    const image = isHubSample(sample) ? await readHubImage(root, raw.run.run_id, sample)
      : await detector.image(raw.run.run_id, request.params.sampleId);
    if (!image) return response.status(404).json({ error: 'Ảnh gốc không còn hoặc không khớp dữ liệu lượt chạy.' });
    response.set('X-Content-Type-Options', 'nosniff').set('Cache-Control', 'private, no-store');
    return response.type(image.content_type).send(image.bytes);
  });

  router.get('/runs/:id/detect', async (request, response) => {
    const raw = await readRawRun(request.params.id);
    if (!canDetect(raw?.run)) return response.status(404).json({ error: 'Lượt chạy thiếu dữ liệu cho giao thức này.' });
    const job = (await managedJobs()).find((item) => isDetection(item) && item.run_id === raw.run.run_id);
    const reqBackend = typeof request.query.backend === 'string' ? normalizeMMHalBackend(request.query.backend) : null;
    const readOpts = isMMHal(raw.run) && reqBackend ? {
      backend: reqBackend,
      ...(reqBackend === 'tri-jury-api' ? {
        api_provider: typeof request.query.api_provider === 'string' ? request.query.api_provider : GEMINI_DEFAULTS.provider,
        api_base_url: typeof request.query.api_base_url === 'string' ? request.query.api_base_url : (env.MMHAL_API_BASE_URL || GEMINI_DEFAULTS.base_url),
        api_model: typeof request.query.api_model === 'string' ? request.query.api_model : (env.MMHAL_API_MODEL || GEMINI_DEFAULTS.model),
        api_vision_mode: typeof request.query.api_vision_mode === 'string' ? request.query.api_vision_mode : GEMINI_DEFAULTS.vision_mode,
      } : {}),
    } : undefined;
    const state = await detector.read(raw.run, readOpts);
    const checked = new Set((state?.rows ?? []).filter((row) => !row.error).map((row) => row.sample_id));
    return response.json({
      job: job?.status === 'completed' && !state ? null : job ?? null,
      remaining_count: raw.run.samples.filter((sample) => sample.status === 'completed'
        && sample.response?.trim() && eligibleSample(sample, raw.run) && !checked.has(sample.sample_id)).length,
      detector: state ? { id: state.detector_id, model_id: state.model_id, revision: state.model_revision, backend: state.mmhal_backend ?? null } : null,
      api_key_configured: Boolean(env.MMHAL_API_KEY || env.GEMINI_API_KEY || env.BEEKNOEE_API_KEY || env.OPENAI_API_KEY),
      mmhal_backends: MMHAL_BACKENDS,
      api_defaults: {
        provider: GEMINI_DEFAULTS.provider,
        base_url: env.MMHAL_API_BASE_URL || GEMINI_DEFAULTS.base_url,
        model: env.MMHAL_API_MODEL || GEMINI_DEFAULTS.model,
        vision_mode: GEMINI_DEFAULTS.vision_mode,
      },
      errors: (state?.rows ?? []).filter((row) => row.error).map((row) => ({
        sample_id: row.sample_id, error: row.error,
      })),
    });
  });

  router.post('/runs/:id/detect', async (request, response) => {
    const submit = submissions.then(async () => {
      if (stopping) return response.status(503).json({ error: 'Worker đang dừng.' });
      const raw = await readRawRun(request.params.id);
      if (!canDetect(raw?.run)) return response.status(404).json({ error: 'Lượt chạy thiếu dữ liệu cho giao thức này.' });
      const run = raw.run;
      const jobs = (await managedJobs()).filter((job) => job.run_id === run.run_id);
      const inference = jobs.filter(isInference);
      if (!inference.length) return response.status(404).json({ error: 'Lượt suy luận không thuộc worker web.' });
      if (jobs.some(active)) return response.status(409).json({ error: 'Lượt chạy đã có job đang chờ hoặc đang chạy.' });
      const byId = new Map(run.samples.map((sample) => [sample.sample_id, sample]));
      const hubRun = run.samples.some(isHubSample);
      const hasResponse = (sample) => sample.status === 'completed' && Boolean(sample.response?.trim());
      const { sample_ids, scope, count, backend, api_provider, api_base_url, api_model, api_vision_mode, api_key } = request.body ?? {};
      let detectConfig = null;
      let runtimeApiKey = null;
      if (isMMHal(run)) {
        const chosen = backend ?? 'tri-jury';
        if (!['tri-jury', 'tri-jury-api'].includes(chosen)) {
          return response.status(400).json({ error: 'Chọn chế độ phân xử Tri-Jury v1 hợp lệ (tri-jury hoặc tri-jury-api).' });
        }
        detectConfig = { backend: chosen };
        if (chosen === 'tri-jury-api') {
          const provider = Object.hasOwn(API_PROVIDER_PRESETS, api_provider) ? api_provider : GEMINI_DEFAULTS.provider;
          const preset = API_PROVIDER_PRESETS[provider];
          const baseUrl = String(api_base_url || env.MMHAL_API_BASE_URL || preset.base_url).trim();
          const model = String(api_model || env.MMHAL_API_MODEL || preset.model).trim();
          const visionMode = ['auto', 'api_vision', 'local_vision_bridge'].includes(api_vision_mode) ? api_vision_mode : preset.vision_mode;
          if (!/^https?:\/\//i.test(baseUrl) || !model) {
            return response.status(400).json({ error: 'Nhập API Base URL (http/https) và tên model API hợp lệ.' });
          }
          runtimeApiKey = typeof api_key === 'string' && api_key.trim() ? api_key.trim() : null;
          if (!runtimeApiKey && !env.MMHAL_API_KEY && !env.GEMINI_API_KEY && !env.BEEKNOEE_API_KEY && !env.OPENAI_API_KEY) {
            return response.status(400).json({ error: 'Thiếu API key: nhập API key trên giao diện hoặc đặt GEMINI_API_KEY / MMHAL_API_KEY trong .env.' });
          }
          detectConfig = { backend: chosen, api_provider: provider, api_base_url: baseUrl, api_model: model, api_vision_mode: visionMode };
        }
      }
      if (scope !== undefined && (sample_ids !== undefined || !['next', 'all'].includes(scope)
        || (scope === 'next' && (!Number.isSafeInteger(count) || count < 1)))) {
        return response.status(400).json({ error: 'Chọn số mẫu cần kiểm tra hoặc toàn bộ mẫu còn lại.' });
      }
      const checked = new Set(scope === undefined ? [] : (await detector.read(run, detectConfig ?? undefined))?.rows
        .filter((row) => !row.error).map((row) => row.sample_id));
      const eligible = run.samples.filter((sample) =>
        hasResponse(sample) && eligibleSample(sample, run) && !checked.has(sample.sample_id));
      if (scope === 'next' && count > eligible.length) {
        return response.status(400).json({ error: `Chỉ còn ${eligible.length} mẫu có thể kiểm tra.` });
      }
      const sampleIds = sample_ids ?? eligible
        .slice(0, scope === 'all' ? eligible.length : scope === 'next' ? count : DETECTION_BATCH_SIZE)
        .map((sample) => sample.sample_id);
      if (!Array.isArray(sampleIds) || !sampleIds.length || sampleIds.length > run.samples.length
        || new Set(sampleIds).size !== sampleIds.length || sampleIds.some((sampleId) => !byId.has(sampleId))) {
        return response.status(400).json({ error: 'Chọn ít nhất một mã mẫu hợp lệ trong lượt này.' });
      }
      const missing = sampleIds.filter((sampleId) => !hasResponse(byId.get(sampleId)));
      if (hubRun && (missing.length || sampleIds.some((id) => !eligibleSample(byId.get(id), run)))) {
        return response.status(409).json({ error: 'Thiếu câu trả lời hoặc ảnh bắt buộc cho giao thức này.' });
      }
      if (missing.some((sampleId) => byId.get(sampleId).status !== 'failed')) {
        return response.status(409).json({ error: 'Có mẫu chưa suy luận xong.', missing_inference_sample_ids: missing });
      }
      const dependency = missing.length ? await queueInferenceRetry(inference, missing) : null;
      const job = await store.createJob({
        run_id: run.run_id, kind: 'detect', runner: 'd04-local', sample_ids: sampleIds,
        depends_on: dependency?.job_id ?? null,
        ...(detectConfig ? { detect_config: detectConfig } : {}),
      });
      if (runtimeApiKey) ephemeralDetectKeys.set(job.job_id, runtimeApiKey);
      kick();
      return response.status(201).json(job);
    });
    submissions = submit.catch(() => {});
    return submit;
  });

  async function judgingInput(runId, response) {
    const raw = await readRawRun(runId);
    if (!raw || !(raw.run.dataset.id === 'mmhal' || raw.run.samples.every((sample) => sample.metadata.hub_protocol === 'mmhal'))) {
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
      api_key_configured: hasJudgeEnvKey(),
      auto_job: await readAutoJudgeStatus(run.run_id),
      samples: completed.map((sample) => ({
        sample_id: sample.sample_id,
        image_content: sample.metadata.image_content,
        question: sample.question,
        reference: sample.reference,
        response: sample.response,
      })),
    });
  });

  router.post('/runs/:id/mmhal-judging/auto', async (request, response) => {
    const submit = submissions.then(async () => {
      if (stopping) return response.status(503).json({ error: 'Worker đang dừng.' });
      const input = await judgingInput(request.params.id, response);
      if (!input) return;
      const { run, bytes, fingerprint, completed } = input;
      const existing = autoJudgeJobs.get(run.run_id);
      if (existing?.status === 'running') {
        return response.status(409).json({ error: 'Lượt chạy này đang có phiên chấm điểm tự động chạy dở.' });
      }
      const body = request.body ?? {};
      const mode = body.mode === 'api' || body.mode === 'local' ? body.mode : '';
      if (!mode) {
        return response.status(400).json({ error: 'Chọn chế độ giám khảo là "api" hoặc "local".' });
      }
      let args;
      let judgeLabel;
      let runtimeApiKey = '';
      const directory = await mkdtemp(join(tmpdir(), 'vlm-mmhal-judge-'));
      const rawFile = join(directory, 'bundle.json');
      const progressFile = join(directory, 'progress.json');
      if (mode === 'api') {
        const provider = typeof body.provider === 'string' && API_PROVIDER_PRESETS[body.provider]
          ? body.provider : GEMINI_DEFAULTS.provider;
        const preset = API_PROVIDER_PRESETS[provider] ?? GEMINI_DEFAULTS;
        const baseUrl = typeof body.base_url === 'string' && body.base_url.trim()
          ? body.base_url.trim() : preset.base_url;
        const model = typeof body.model === 'string' && body.model.trim()
          ? body.model.trim() : preset.model;
        if (!/^https?:\/\//i.test(baseUrl)) {
          await rm(directory, { recursive: true, force: true });
          return response.status(400).json({ error: 'API Base URL phải bắt đầu bằng http:// hoặc https://.' });
        }
        runtimeApiKey = typeof body.api_key === 'string' ? body.api_key.trim() : '';
        if (!runtimeApiKey && !hasJudgeEnvKey()) {
          await rm(directory, { recursive: true, force: true });
          return response.status(400).json({ error: 'Nhập API key hoặc cấu hình GEMINI_API_KEY / MMHAL_API_KEY trong .env để chấm bằng API.' });
        }
        judgeLabel = `API (${model})`;
        args = [
          '-m', 'worker.evaluators', 'judge-mmhal', rawFile,
          '--mode', 'api',
          '--provider', provider,
          '--base-url', baseUrl,
          '--api-model', model,
          '--progress-file', progressFile,
        ];
      } else {
        const localId = typeof body.local_model === 'string' && body.local_model.trim()
          ? body.local_model.trim() : MMHAL_LOCAL_JUDGES[0].id;
        const localMeta = MMHAL_LOCAL_JUDGES.find((item) => item.id === localId);
        if (!localMeta) {
          await rm(directory, { recursive: true, force: true });
          return response.status(400).json({ error: `Mô hình giám khảo cục bộ không hợp lệ: ${localId}.` });
        }
        judgeLabel = `Cục bộ (${localMeta.repo.split('/').pop()})`;
        args = [
          '-m', 'worker.evaluators', 'judge-mmhal', rawFile,
          '--mode', 'local',
          '--local-model', localId,
          '--progress-file', progressFile,
        ];
      }

      await writeFile(rawFile, bytes, { mode: 0o600 });
      const jobId = `judge-${randomUUID()}`;
      const record = {
        job_id: jobId,
        run_id: run.run_id,
        mode,
        judge_label: judgeLabel,
        status: 'running',
        completed_count: 0,
        total_count: completed.length,
        current_sample_id: completed[0]?.sample_id ?? null,
        error: null,
        started_at: new Date().toISOString(),
        finished_at: null,
        progress_file: progressFile,
      };
      autoJudgeJobs.set(run.run_id, record);

      const task = (async () => {
        const temporary = join(root, run.run_id, `.mmhal-evaluation-${randomUUID()}.tmp`);
        try {
          const mergedEnv = {
            ...childOptions.env,
            PYTHONIOENCODING: 'utf-8',
            ...(runtimeApiKey ? { MMHAL_JUDGE_API_KEY: runtimeApiKey } : {}),
          };
          const { stdout } = await invoke(python, args, {
            ...childOptions,
            env: mergedEnv,
            signal: shutdown.signal,
            timeout: Math.max(inferenceTimeout, 60 * 60 * 1000),
            maxBuffer: 16 * 1024 * 1024,
          });
          const evaluated = validateBundle(JSON.parse(stdout));
          if ((await readRawRun(run.run_id))?.fingerprint !== fingerprint) {
            throw new Error('Đầu ra gốc đã thay đổi trong lúc chấm. Hãy chạy chấm điểm lại.');
          }
          await writeFile(temporary, JSON.stringify({ run_fingerprint: fingerprint, run: evaluated }), { mode: 0o600 });
          await rename(temporary, join(root, run.run_id, 'mmhal-evaluation.json'));
          record.status = 'completed';
          record.completed_count = completed.length;
          record.finished_at = new Date().toISOString();
        } catch (error) {
          const detail = error.stderr?.split('\n').find((line) => line.startsWith('Evaluator command failed: '));
          record.status = 'failed';
          record.error = detail
            ? detail.slice('Evaluator command failed: '.length).trim()
            : (error.message || 'Không thể chạy mô hình giám khảo tự động.');
          record.finished_at = new Date().toISOString();
        } finally {
          record.progress_file = null;
          await rm(temporary, { force: true });
          await rm(directory, { recursive: true, force: true });
          work.delete(jobId);
        }
      })();
      work.set(jobId, task);

      return response.status(202).json(await readAutoJudgeStatus(run.run_id));
    });
    submissions = submit.catch(() => {});
    return submit;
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
        if (model.availability !== 'ready') {
          return response.status(409).json({ error: 'Thiếu trọng số hoặc môi trường Python của model.' });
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
        if (latest.runner !== 'b03-local') {
          return response.status(409).json({ error: 'Tạo lượt mới để suy luận lại nguồn Hugging Face.' });
        }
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
      shutdown.abort();
      clearInterval(timer);
      await submissions;
      await Promise.all(work.values());
    },
  };
}
