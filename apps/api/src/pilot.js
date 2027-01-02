import { execFile, spawn } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { existsSync } from 'node:fs';
import { mkdtemp, readdir, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import express from 'express';
import {
  API_PROVIDER_PRESETS,
  CLOUD_PLATFORMS,
  EXECUTION_MODES,
  GEMINI_DEFAULTS,
  HALLUSION_BACKENDS,
  MMHAL_BACKENDS,
  MMHAL_LOCAL_JUDGES,
  TRI_JURY_PRESETS,
  TRI_JURY_SLOTS,
  deriveBackendFromSlots,
  detectDatasetProfile,
  isHallusionBench,
  isMMHal,
  normalizeCloudPlatform,
  normalizeExecutionMode,
  normalizeKaggleGpu,
  normalizeSlotModes,
  slotModesUse,
} from '../../../shared/tasks.mjs';
import { normalizeCloudUrl, resolveCloudStatus } from './cloud-gpu.js';
import { resolveKaggleCredentials } from './kaggle-api.js';
import { validateBundle } from './contracts.js';
import {
  canDetect,
  eligibleSample,
  createPilotDetector,
  isHubSample,
  normalizeHallusionBackend,
  normalizeMMHalBackend,
} from './pilot-detect.js';
import { createHubRunner, readHubImage } from './hub-runner.js';
import { createHuggingFaceRouter } from './hugging-face.js';

const runPython = promisify(execFile);
const repoRoot = fileURLToPath(new URL('../../../', import.meta.url));
const webRunId = /^(?:web-[0-9a-f-]{36}|hb-web-[a-z0-9._-]+)$/;
const diskHallusionRunId = /^hb-web-[a-z0-9._-]+$/;
const active = (job) => job.status === 'queued' || job.status === 'running';
const isInference = (job) => job.runner === 'b03-local' || job.runner === 'hf-benchmark';
const isDetection = (job) => job.runner === 'd04-local';
const isKaggle = (job) => job.runner === 'hf-benchmark' && ['kaggle', 'kaggle_api'].includes(job.runner_config.execution);
const DETECTION_BATCH_SIZE = 100;
const MMHAL_BATCH_SIZE = 4;
const MMHAL_REMOTE_BATCH_SIZE = 12;
const MMHAL_KAGGLE_BATCH_SIZE = 5;

function makeAbortError(message = 'Operation aborted') {
  const err = new Error(message);
  err.name = 'AbortError';
  err.code = 'ABORT_ERR';
  return err;
}

function isAbortLike(error) {
  return error?.name === 'AbortError' || error?.code === 'ABORT_ERR';
}

function killProcessTree(child) {
  if (!child?.pid || child.exitCode !== null) return;
  if (process.platform === 'win32') {
    const killer = spawn('taskkill', ['/pid', String(child.pid), '/t', '/f'], {
      stdio: 'ignore',
      windowsHide: true,
    });
    killer.on('error', () => {
      try { child.kill('SIGKILL'); } catch {}
    });
    return;
  }
  try {
    child.kill('SIGTERM');
    const force = setTimeout(() => {
      try { if (child.exitCode === null) child.kill('SIGKILL'); } catch {}
    }, 3000);
    force.unref?.();
  } catch {}
}

function runCommandWithTreeKill(executable, args, options = {}) {
  const { signal, timeout = 0, maxBuffer = 4 * 1024 * 1024, ...spawnOptions } = options;
  if (signal?.aborted) return Promise.reject(makeAbortError());
  return new Promise((resolvePromise, rejectPromise) => {
    let stdout = '';
    let stderr = '';
    let settled = false;
    let outBytes = 0;
    let errBytes = 0;
    let timeoutId = null;

    const finish = (err, result) => {
      if (settled) return;
      settled = true;
      if (timeoutId) clearTimeout(timeoutId);
      if (signal) signal.removeEventListener('abort', onAbort);
      if (err) rejectPromise(err);
      else resolvePromise(result);
    };

    const child = spawn(executable, args, {
      ...spawnOptions,
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
    });

    const onAbort = () => {
      killProcessTree(child);
      finish(makeAbortError());
    };

    if (signal) signal.addEventListener('abort', onAbort, { once: true });
    if (timeout > 0) {
      timeoutId = setTimeout(() => {
        killProcessTree(child);
        const err = new Error(`Command timed out after ${timeout}ms`);
        err.killed = true;
        err.stderr = stderr;
        finish(err);
      }, timeout);
      timeoutId.unref?.();
    }

    child.stdout?.on('data', (chunk) => {
      outBytes += chunk.length;
      if (outBytes > maxBuffer) {
        killProcessTree(child);
        const err = new Error('stdout maxBuffer length exceeded');
        err.code = 'ERR_CHILD_PROCESS_STDIO_MAXBUFFER';
        err.stderr = stderr;
        finish(err);
        return;
      }
      stdout += chunk.toString('utf8');
    });

    child.stderr?.on('data', (chunk) => {
      errBytes += chunk.length;
      if (errBytes <= maxBuffer) stderr += chunk.toString('utf8');
    });

    child.on('error', (error) => finish(error));
    child.on('close', (code, exitSignal) => {
      if (signal?.aborted) {
        finish(makeAbortError());
        return;
      }
      if (code === 0) {
        finish(null, { stdout, stderr });
      } else {
        const err = new Error(`Command failed (${code ?? exitSignal})`);
        err.code = code;
        err.signal = exitSignal;
        err.stdout = stdout;
        err.stderr = stderr;
        finish(err);
      }
    });
  });
}

function pauseMessage(kind, completed = 0, total = 0) {
  if (kind === 'detect') {
    return `Đã tạm ngưng theo yêu cầu (đã lưu ${completed}/${total} mẫu). Bấm Tiếp tục để chạy phần còn lại.`;
  }
  if (kind === 'judge') {
    return 'Đã tạm ngưng chấm điểm theo yêu cầu. Bấm Tiếp tục để chấm lại lượt này.';
  }
  return 'Đã tạm ngưng theo yêu cầu. Các mẫu đã có đầu ra vẫn được giữ nguyên; bấm Tiếp tục để chạy nốt.';
}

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
  const runManagedCommand = (executable, args, options = {}) => (
    invoke === runPython
      ? runCommandWithTreeKill(executable, args, options)
      : invoke(executable, args, options)
  );
  const hub = createHubRunner({
    root, python, env, inferenceTimeout, pollMs, fetchImpl: hubFetch,
    invoke: (executable, args, options = {}) => {
      const { extraEnv, ...rest } = options;
      const mergedEnv = extraEnv ? { ...childOptions.env, ...extraEnv } : childOptions.env;
      return runManagedCommand(executable, args, { ...childOptions, ...rest, env: mergedEnv });
    },
  });
  const shutdown = new AbortController();
  const ephemeralDetectKeys = new Map();
  const ephemeralDetectCloudTokens = new Map();
  const ephemeralDetectKaggleCreds = new Map();
  const ephemeralJudgeKeys = new Map();
  const ephemeralJudgeCloudTokens = new Map();
  const ephemeralJudgeKaggleCreds = new Map();
  const ephemeralInferSecrets = new Map();
  const taskControls = new Map();
  const autoJudgeJobs = new Map();
  const kaggleStatusFiles = new Map();
  async function readKaggleLiveStatus(key) {
    const file = kaggleStatusFiles.get(key);
    if (!file) return null;
    try {
      const parsed = JSON.parse(await readFile(file, 'utf8'));
      return parsed && typeof parsed === 'object' ? parsed : null;
    } catch {
      return null;
    }
  }
  const hasJudgeEnvKey = () => Boolean(
    env.MMHAL_JUDGE_API_KEY?.trim()
    || env.MMHAL_API_KEY?.trim()
    || env.GEMINI_API_KEY?.trim()
    || env.BEEKNOEE_API_KEY?.trim()
    || env.OPENAI_API_KEY?.trim(),
  );
  const hasCloudEnvToken = () => Boolean(env.VLM_CLOUD_GPU_TOKEN?.trim());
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
    const cloudLive = job.status === 'running' ? await readKaggleLiveStatus(`judge:${runId}`) : null;
    const { progress_file, request_config, ...publicView } = job;
    return {
      ...publicView,
      ...(cloudLive ? { phase: cloudLive.phase, cloud_live: cloudLive } : {}),
      ...(publicView.status === 'paused' ? {
        needs_api_key: publicView.mode === 'api' && !ephemeralJudgeKeys.has(runId) && !hasJudgeEnvKey(),
      } : {}),
    };
  }
  const detector = createPilotDetector({
    root,
    invoke: async (args, options = {}) => {
      const { extraEnv, ...rest } = options;
      const mergedEnv = extraEnv ? { ...childOptions.env, ...extraEnv } : childOptions.env;
      return (await runManagedCommand(python, args, { ...childOptions, ...rest, env: mergedEnv })).stdout;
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

  async function getRun(runId, detectBackend = null) {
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
    const validBackend = isHallusionBench(run)
      ? (['single_sample', 'paired_audit'].includes(detectBackend) ? detectBackend : null)
      : (['tri-jury', 'tri-jury-api', 'tri-jury-cloud'].includes(detectBackend) ? detectBackend : null);
    return validateBundle(await detector.decorate(run, validBackend));
  }

  async function managedJobs() {
    return (await store.listJobs()).filter((job) => isInference(job) || isDetection(job));
  }

  async function publicJob(job) {
    const { runner, runner_config, all_sample_ids, recovering, ...view } = job;
    if (job.progress) return view;
    const run = job.status === 'queued' ? null : await getRun(job.run_id);
    let liveHubProgress = null;
    if (job.runner === 'hf-benchmark' && job.status === 'running' && !run) {
      try {
        const rawProg = JSON.parse(await readFile(join(root, job.run_id, 'hub-progress.json'), 'utf8'));
        if (Number.isInteger(rawProg.outputs) && Number.isInteger(rawProg.requested)) {
          liveHubProgress = {
            requested: rawProg.requested,
            outputs: rawProg.outputs,
            failed: Number.isInteger(rawProg.failed) ? rawProg.failed : 0,
            running: Number.isInteger(rawProg.running) ? rawProg.running : 1,
          };
        }
      } catch {
        // Progress file not created yet.
      }
    }
    return {
      ...view,
      phase: job.status === 'running' && run?.status !== 'queued' && run ? 'inference' : job.phase,
      progress: liveHubProgress ?? progressOf(job, run),
    };
  }

  async function execute(job) {
    let directory;
    let exitCode;
    let progress = progressOf(job, null);
    const control = { controller: new AbortController(), pauseRequested: false };
    taskControls.set(job.job_id, control);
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
        const execCfg = job.execution_config || {};
        const execMode = normalizeExecutionMode(execCfg.execution, 'local');
        const secrets = ephemeralInferSecrets.get(job.job_id) || {};
        const inferEnv = { ...childOptions.env };
        if (execMode === 'cloud') {
          inferEnv.VLM_INFER_EXECUTION = 'cloud';
          inferEnv.VLM_CLOUD_PLATFORM = normalizeCloudPlatform(execCfg.cloud_platform, 'kaggle_api');
          if (execCfg.cloud_gpu) inferEnv.VLM_CLOUD_GPU_TYPE = normalizeKaggleGpu(execCfg.cloud_gpu);
          if (execCfg.cloud_url) inferEnv.VLM_CLOUD_GPU_URL = execCfg.cloud_url;
          if (secrets.cloud_token) inferEnv.VLM_CLOUD_GPU_TOKEN = secrets.cloud_token;
          if (secrets.kaggle_username) inferEnv.VLM_KAGGLE_USERNAME = secrets.kaggle_username;
          if (secrets.kaggle_key) inferEnv.VLM_KAGGLE_KEY = secrets.kaggle_key;
          if (execCfg.cloud_platform === 'kaggle_api') {
            const statusFile = join(directory, 'kaggle-status.json');
            kaggleStatusFiles.set(job.job_id, statusFile);
            inferEnv.VLM_KAGGLE_STATUS_FILE = statusFile;
          }
        } else if (execMode === 'api') {
          inferEnv.VLM_INFER_EXECUTION = 'api';
          if (execCfg.api_provider) inferEnv.VLM_INFER_API_PROVIDER = execCfg.api_provider;
          if (execCfg.api_base_url) inferEnv.VLM_INFER_API_BASE_URL = execCfg.api_base_url;
          if (execCfg.api_model) inferEnv.VLM_INFER_API_MODEL = execCfg.api_model;
          if (secrets.api_key) inferEnv.VLM_INFER_API_KEY = secrets.api_key;
        }
        const executable = execMode === 'local' && job.runner_config.model_id === 'phi4-multimodal-instruct'
          ? env.VLM_PHI4_PYTHON || python : python;
        const cmdTimeout = (execMode === 'cloud' && execCfg.cloud_platform === 'kaggle_api')
          ? Math.max(inferenceTimeout, 3 * 60 * 60 * 1000)
          : inferenceTimeout;
        await runManagedCommand(executable, ['-m', 'worker.runner', '--job', jobFile, '--artifact-root', root], {
          ...childOptions, env: inferEnv, timeout: cmdTimeout, signal: control.controller.signal,
        });
        exitCode = 0;
      } catch (error) {
        if (control.pauseRequested || isAbortLike(error)) {
          exitCode = 'PAUSED';
        } else {
          exitCode = error.code;
          if (exitCode !== 1) console.error('B03 subprocess failed', job.job_id, exitCode ?? error.signal);
        }
      }
      progress = progressOf(job, (await readRawRun(job.run_id))?.run);
    } catch (error) {
      if (!control.pauseRequested) console.error('Could not run B03 job', job.job_id, error.name);
    } finally {
      taskControls.delete(job.job_id);
      kaggleStatusFiles.delete(job.job_id);
      if (!control.pauseRequested) ephemeralInferSecrets.delete(job.job_id);
      if (directory) await rm(directory, { recursive: true, force: true }).catch(() => {});
    }
    if (control.pauseRequested) {
      await store.updateJob(job.job_id, {
        status: 'failed',
        paused: true,
        phase: 'paused',
        finished_at: new Date().toISOString(),
        progress: { ...progress, running: 0 },
        error: pauseMessage('infer', progress.outputs, progress.requested),
      }, 'running');
      return;
    }
    const completed = (exitCode === 0 || exitCode === 1) && progress.outputs === progress.requested;
    await store.updateJob(job.job_id, {
      status: completed ? 'completed' : 'failed',
      paused: false,
      phase: 'done',
      finished_at: new Date().toISOString(),
      progress: { ...progress, running: 0 },
      result: completed ? { run_id: job.run_id } : null,
      error: completed ? null : 'Lượt suy luận chưa hoàn tất. Kiểm tra trạng thái từng mẫu và log worker.',
    }, 'running');
  }

  async function executeDetection(job) {
    const result = job.result ? structuredClone(job.result) : {
      processed_sample_ids: [], missing_inference_sample_ids: [], technical_error_count: 0, attempted_count: 0,
    };
    const control = { controller: new AbortController(), pauseRequested: false };
    taskControls.set(job.job_id, control);
    let failed = false;
    let customError = null;
    let statusDir = null;
    try {
      const raw = await readRawRun(job.run_id);
      if (!raw) throw new Error('Missing benchmark output');
      const cfg = job.detect_config ?? {};
      const slots = isMMHal(raw.run) ? normalizeSlotModes(cfg.slot_modes, cfg.backend || 'tri-jury') : null;
      const needsApiKey = isMMHal(raw.run)
        ? slotModesUse(slots, 'api')
        : cfg.visual_mode === 'api';
      if (needsApiKey && !ephemeralDetectKeys.has(job.job_id) && !hasJudgeEnvKey()) {
        customError = 'API server vừa khởi động lại nên API key nhập tạm trên web không còn trong bộ nhớ. Các mẫu đã chạy theo lô vẫn được lưu nguyên; hãy nhập lại API key (hoặc thêm GEMINI_API_KEY vào .env) rồi bấm tiếp tục các mẫu còn lại.';
        throw new Error(customError);
      }
      const usesKaggleRest = cfg.cloud_platform === 'kaggle_api'
        && (isMMHal(raw.run) ? Boolean(slots && slotModesUse(slots, 'cloud')) : cfg.visual_mode === 'cloud');
      let statusFile = null;
      if (usesKaggleRest) {
        statusDir = await mkdtemp(join(tmpdir(), 'vlm-kaggle-status-'));
        statusFile = join(statusDir, 'status.json');
        kaggleStatusFiles.set(job.job_id, statusFile);
      }
      const kaggleCreds = ephemeralDetectKaggleCreds.get(job.job_id);
      const detectOpts = {
        ...cfg,
        ...(ephemeralDetectKeys.has(job.job_id) ? { api_key: ephemeralDetectKeys.get(job.job_id) } : {}),
        ...(ephemeralDetectCloudTokens.has(job.job_id) ? { cloud_token: ephemeralDetectCloudTokens.get(job.job_id) } : {}),
        ...(kaggleCreds?.username ? { kaggle_username: kaggleCreds.username } : {}),
        ...(kaggleCreds?.key ? { kaggle_key: kaggleCreds.key } : {}),
        ...(statusFile ? { cloud_status_file: statusFile } : {}),
        signal: control.controller.signal,
      };
      const allRemoteMmhal = isMMHal(raw.run) && slots && !slotModesUse(slots, 'local');
      const batchSize = isHallusionBench(raw.run)
        ? 1200
        : isMMHal(raw.run)
          ? (allRemoteMmhal ? (usesKaggleRest ? MMHAL_KAGGLE_BATCH_SIZE : MMHAL_REMOTE_BATCH_SIZE) : MMHAL_BATCH_SIZE)
          : DETECTION_BATCH_SIZE;
      while (result.attempted_count < job.sample_ids.length) {
        if (stopping) return;
        if (control.pauseRequested) break;
        const batch = job.sample_ids.slice(result.attempted_count, result.attempted_count + batchSize);
        const checked = await detector.execute(raw, batch, detectOpts);
        result.processed_sample_ids.push(...checked.processed_sample_ids);
        result.missing_inference_sample_ids.push(...checked.missing_inference_sample_ids);
        result.technical_error_count += checked.technical_error_count;
        result.attempted_count += batch.length;
        if (control.pauseRequested) {
          await store.updateJob(job.job_id, { phase: 'paused', result }, 'running');
          break;
        }
        await store.updateJob(job.job_id, { phase: 'detecting', result }, 'running');
      }
    } catch (error) {
      if (!control.pauseRequested && !isAbortLike(error)) {
        failed = true;
        console.error('D04 subprocess failed', job.job_id, error.code ?? error.name);
      }
    } finally {
      taskControls.delete(job.job_id);
      kaggleStatusFiles.delete(job.job_id);
      if (statusDir) await rm(statusDir, { recursive: true, force: true }).catch(() => {});
      if (!control.pauseRequested) {
        ephemeralDetectKeys.delete(job.job_id);
        ephemeralDetectCloudTokens.delete(job.job_id);
        ephemeralDetectKaggleCreds.delete(job.job_id);
      }
    }
    if (control.pauseRequested) {
      await store.updateJob(job.job_id, {
        status: 'failed',
        paused: true,
        phase: 'paused',
        finished_at: new Date().toISOString(),
        result,
        error: pauseMessage('detect', result.attempted_count, job.sample_ids.length),
      }, 'running');
      return;
    }
    const ok = !failed && result.processed_sample_ids.length > 0;
    await store.updateJob(job.job_id, {
      status: ok ? 'completed' : 'failed',
      paused: false,
      phase: ok ? 'done' : 'failed',
      finished_at: new Date().toISOString(),
      result,
      error: ok ? null : (customError || 'Lượt Detect chưa hoàn tất. Kết quả đã lưu theo lô vẫn có thể xem. Hãy kiểm tra lại các mẫu còn lại.'),
    }, 'running');
  }

  async function executeHub(job) {
    const update = (patch) => store.updateJob(job.job_id, patch, 'running');
    const control = { controller: new AbortController(), pauseRequested: false };
    taskControls.set(job.job_id, control);
    const combinedSignal = AbortSignal.any([shutdown.signal, control.controller.signal]);
    let bundle;
    let error = null;
    try {
      const secrets = ephemeralInferSecrets.get(job.job_id) || {};
      const extraEnv = {};
      if (secrets.api_key) extraEnv.VLM_INFER_API_KEY = secrets.api_key;
      if (secrets.cloud_token) extraEnv.VLM_CLOUD_GPU_TOKEN = secrets.cloud_token;
      if (secrets.kaggle_username) extraEnv.VLM_KAGGLE_USERNAME = secrets.kaggle_username;
      if (secrets.kaggle_key) extraEnv.VLM_KAGGLE_KEY = secrets.kaggle_key;
      bundle = await hub.run(job, (phase) => update({ phase }), (kaggle_run) => update({ kaggle_run }), combinedSignal, extraEnv);
      if (bundle.status === 'failed') error = 'Một số mẫu lỗi kỹ thuật. Xem trạng thái từng mẫu.';
    } catch (failure) {
      if (shutdown.signal.aborted && job.runner_config.execution === 'kaggle') return;
      if (control.pauseRequested || isAbortLike(failure)) {
        const progress = progressOf(job, (await readRawRun(job.run_id))?.run);
        await update({
          status: 'failed',
          paused: true,
          phase: 'paused',
          error: pauseMessage('infer', progress.outputs, progress.requested),
          progress: { ...progress, running: 0 },
          finished_at: new Date().toISOString(),
        });
        return;
      }
      error = failure instanceof SyntaxError ? 'Không đọc được JSON kết quả từ worker.' : failure.message;
    } finally {
      taskControls.delete(job.job_id);
      if (!control.pauseRequested) ephemeralInferSecrets.delete(job.job_id);
    }
    await update({
      status: error ? 'failed' : 'completed', paused: false, phase: 'done', error,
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
  // Never blindly auto-resume a remote Cloud/API job whose ephemeral token was cleared on restart.
  for (const job of (await managedJobs()).filter((item) => item.status === 'running')) {
    const exec = String(job.runner_config?.execution || job.execution || '').toLowerCase();
    const isRemoteTunnel = ['cloud', 'colab', 'kaggle_live'].includes(exec)
      && job.runner_config?.cloud_platform !== 'kaggle_api'
      && !hasCloudEnvToken();
    const isRemoteApi = exec === 'api' && !hasJudgeEnvKey();
    if (job.runner === 'hf-benchmark' && (isRemoteTunnel || isRemoteApi)) {
      await store.updateJob(job.job_id, {
        status: 'failed',
        paused: true,
        phase: 'paused',
        finished_at: new Date().toISOString(),
        error: 'Server vừa khởi động lại nên token Cloud/API trong RAM đã hết hạn. Các mẫu đã lưu vẫn giữ nguyên — hãy nhập lại token/key và bấm Tiếp tục.',
      }, 'running');
      continue;
    }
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
    const pausedTasks = [];
    const activeRunKinds = new Set();
    const seenPausedRunKinds = new Set();
    const newerNonPausedByRunKind = new Set();
    for (const job of jobs) {
      const kind = isDetection(job) ? 'detect' : 'infer';
      const rk = `${kind}:${job.run_id}`;
      if (active(job)) activeRunKinds.add(rk);
      else if (!job.paused && !newerNonPausedByRunKind.has(rk)) newerNonPausedByRunKind.add(rk);
    }
    for (const job of jobs) {
      if (isDetection(job)) {
        const raw = await readRawRun(job.run_id);
        const run = raw?.run;
        const backend = job.detect_config?.backend ?? null;
        const slots = job.detect_config?.slot_modes ? normalizeSlotModes(job.detect_config.slot_modes, backend || 'tri-jury') : null;
        const cloudGpuShort = String(job.detect_config?.cloud_gpu || '').includes('P100')
          ? 'P100'
          : String(job.detect_config?.cloud_gpu || '') === 'None'
            ? 'CPU'
            : 'T4 x2';
        const cloudPlatTag = job.detect_config?.cloud_platform === 'kaggle_api'
          ? `Kaggle ${cloudGpuShort}`
          : String(job.detect_config?.cloud_platform || '').startsWith('kaggle')
            ? 'Kaggle'
            : 'Colab';
        const methodText = backend === 'paired_audit'
          ? 'HallusionBench · Kiểm toán cặp ảnh (paired_audit)'
          : backend === 'single_sample'
            ? 'HallusionBench · Xác suất đơn lẻ (single_sample)'
            : backend === 'tri-jury-cloud'
              ? `Tri-Jury v1 · GPU Cloud (${cloudPlatTag}${slots && slotModesUse(slots, 'api') ? ' + API' : ''}${slots && slotModesUse(slots, 'local') ? ' + Cục bộ' : ''})`
              : backend === 'tri-jury-api'
                ? `Tri-Jury v1 · API (${job.detect_config?.api_model || GEMINI_DEFAULTS.model})`
                : backend === 'tri-jury'
                  ? 'Tri-Jury v1 · GPU cục bộ'
                  : job.detect_config?.visual_mode === 'cloud'
                    ? `Kiểm tra thị giác · GPU Cloud (${cloudPlatTag})`
                    : job.detect_config?.visual_mode === 'api'
                      ? `Kiểm tra thị giác · API (${job.detect_config?.api_model || GEMINI_DEFAULTS.model})`
                      : 'Kiểm tra theo giao thức';
        if (active(job)) {
          const cloudLive = await readKaggleLiveStatus(job.job_id);
          activeTasks.push({
            id: job.job_id,
            kind: 'detect',
            status: job.status,
            phase: cloudLive?.phase ?? job.phase ?? 'detecting',
            ...(cloudLive ? { cloud_live: cloudLive } : {}),
            run_id: job.run_id,
            job_id: job.job_id,
            backend,
            title: `Detect ảo giác · ${run?.dataset?.label || 'Benchmark'}`,
            subtitle: `${run?.model?.label || job.run_id} · ${methodText}`,
            completed: job.result?.attempted_count ?? 0,
            total: job.sample_ids.length,
            started_at: job.started_at ?? job.created_at ?? null,
            route: 'detect',
            can_stop: true,
          });
        } else if (job.paused && !activeRunKinds.has(`detect:${job.run_id}`) && !seenPausedRunKinds.has(`detect:${job.run_id}`)) {
          // Only surface paused detect if no newer completed/running job replaced it on this run.
          const firstForRun = jobs.find((item) => isDetection(item) && item.run_id === job.run_id);
          if (firstForRun?.job_id === job.job_id) {
            seenPausedRunKinds.add(`detect:${job.run_id}`);
            const needsApiKey = (backend === 'tri-jury-api' || Boolean(slots && slotModesUse(slots, 'api')) || job.detect_config?.visual_mode === 'api')
              && !ephemeralDetectKeys.has(job.job_id) && !hasJudgeEnvKey();
            pausedTasks.push({
              id: job.job_id,
              kind: 'detect',
              status: 'paused',
              phase: 'paused',
              run_id: job.run_id,
              job_id: job.job_id,
              backend,
              title: `Detect ảo giác · ${run?.dataset?.label || 'Benchmark'}`,
              subtitle: `${run?.model?.label || job.run_id} · ${methodText}`,
              completed: job.result?.attempted_count ?? 0,
              total: job.sample_ids.length,
              started_at: job.started_at ?? job.created_at ?? null,
              updated_at: job.updated_at ?? job.finished_at ?? null,
              route: 'detect',
              needs_api_key: needsApiKey,
              can_resume: true,
            });
          }
        }
      } else if (isInference(job)) {
        if (active(job)) {
          const view = await publicJob(job);
          const prog = view.progress ?? { outputs: 0, requested: job.sample_ids.length };
          const cloudLive = await readKaggleLiveStatus(job.job_id) ?? (job.kaggle_run?.notebook ? {
            phase: job.phase,
            kernel_slug: job.kaggle_run.notebook,
            kernel_url: `https://www.kaggle.com/code/${job.kaggle_run.notebook}`,
            gpu: job.kaggle_run.gpu || 'NvidiaTeslaT4',
          } : null);
          activeTasks.push({
            id: job.job_id,
            kind: 'infer',
            status: job.status,
            phase: cloudLive?.phase ?? job.phase ?? job.status,
            ...(cloudLive ? { cloud_live: cloudLive } : {}),
            run_id: job.run_id,
            job_id: job.job_id,
            monitor_job_id: job.job_id,
            title: `Chạy benchmark · ${job.dataset?.label || 'Dataset'}`,
            subtitle: job.model?.label || job.run_id,
            completed: prog.outputs ?? 0,
            total: prog.requested ?? job.sample_ids.length,
            started_at: job.started_at ?? job.created_at ?? null,
            route: 'monitor',
            can_stop: !isKaggle(job),
          });
        } else if (job.paused && !activeRunKinds.has(`infer:${job.run_id}`) && !seenPausedRunKinds.has(`infer:${job.run_id}`)) {
          const firstForRun = jobs.find((item) => isInference(item) && item.run_id === job.run_id);
          if (firstForRun?.job_id === job.job_id) {
            seenPausedRunKinds.add(`infer:${job.run_id}`);
            const view = await publicJob(job);
            const prog = view.progress ?? { outputs: 0, requested: job.sample_ids.length };
            pausedTasks.push({
              id: job.job_id,
              kind: 'infer',
              status: 'paused',
              phase: 'paused',
              run_id: job.run_id,
              job_id: job.job_id,
              monitor_job_id: job.job_id,
              title: `Chạy benchmark · ${job.dataset?.label || 'Dataset'}`,
              subtitle: job.model?.label || job.run_id,
              completed: prog.outputs ?? 0,
              total: prog.requested ?? job.sample_ids.length,
              started_at: job.started_at ?? job.created_at ?? null,
              updated_at: job.updated_at ?? job.finished_at ?? null,
              route: 'monitor',
              needs_api_key: false,
              can_resume: !isKaggle(job),
            });
          }
        }
      }
    }
    for (const runId of autoJudgeJobs.keys()) {
      const judgeJob = await readAutoJudgeStatus(runId);
      if (!judgeJob) continue;
      const raw = await readRawRun(runId);
      const run = raw?.run;
      const monitorJob = inferByRun.get(runId);
      if (judgeJob.status === 'running') {
        activeTasks.push({
          id: judgeJob.job_id,
          kind: 'judge',
          status: 'running',
          phase: judgeJob.phase ?? 'judging',
          ...(judgeJob.cloud_live ? { cloud_live: judgeJob.cloud_live } : {}),
          run_id: runId,
          job_id: judgeJob.job_id,
          monitor_job_id: monitorJob?.job_id ?? null,
          title: `Chấm điểm MMHal (B06) · ${judgeJob.judge_label}`,
          subtitle: `${run?.model?.label || runId} · ${run?.dataset?.label || 'MMHal-Bench'}`,
          completed: judgeJob.completed_count ?? 0,
          total: judgeJob.total_count ?? 0,
          started_at: judgeJob.started_at ?? null,
          route: 'monitor',
          can_stop: true,
        });
      } else if (judgeJob.status === 'paused') {
        pausedTasks.push({
          id: judgeJob.job_id,
          kind: 'judge',
          status: 'paused',
          phase: 'paused',
          run_id: runId,
          job_id: judgeJob.job_id,
          monitor_job_id: monitorJob?.job_id ?? null,
          title: `Chấm điểm MMHal (B06) · ${judgeJob.judge_label}`,
          subtitle: `${run?.model?.label || runId} · ${run?.dataset?.label || 'MMHal-Bench'}`,
          completed: judgeJob.completed_count ?? 0,
          total: judgeJob.total_count ?? 0,
          started_at: judgeJob.started_at ?? null,
          updated_at: judgeJob.finished_at ?? null,
          route: 'monitor',
          needs_api_key: Boolean(judgeJob.needs_api_key),
          can_resume: true,
        });
      }
    }
    response.set('Cache-Control', 'no-store');
    return response.json({ active: activeTasks, paused: pausedTasks });
  });

  function launchAutoJudgeTask({ run, bytes, fingerprint, completed, mode, judgeLabel, args, runtimeApiKey, runtimeCloudToken, runtimeKaggleCreds, requestConfig }) {
    const directory = requestConfig.directory;
    const progressFile = requestConfig.progressFile;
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
      request_config: requestConfig,
    };
    const control = { controller: new AbortController(), pauseRequested: false };
    taskControls.set(jobId, control);
    if (runtimeApiKey) ephemeralJudgeKeys.set(run.run_id, runtimeApiKey);
    if (runtimeCloudToken) ephemeralJudgeCloudTokens.set(run.run_id, runtimeCloudToken);
    if (runtimeKaggleCreds) ephemeralJudgeKaggleCreds.set(run.run_id, runtimeKaggleCreds);
    autoJudgeJobs.set(run.run_id, record);

    const task = (async () => {
      const temporary = join(root, run.run_id, `.mmhal-evaluation-${randomUUID()}.tmp`);
      const combinedSignal = AbortSignal.any([shutdown.signal, control.controller.signal]);
      const judgeStatusFile = mode === 'cloud' && requestConfig?.cloudPlatform === 'kaggle_api'
        ? join(directory, 'kaggle-status.json')
        : null;
      if (judgeStatusFile) kaggleStatusFiles.set(`judge:${run.run_id}`, judgeStatusFile);
      try {
        const mergedEnv = {
          ...childOptions.env,
          PYTHONIOENCODING: 'utf-8',
          ...(runtimeApiKey ? { MMHAL_JUDGE_API_KEY: runtimeApiKey } : {}),
          ...(runtimeCloudToken ? { VLM_CLOUD_GPU_TOKEN: runtimeCloudToken } : {}),
          ...(runtimeKaggleCreds?.username ? { VLM_KAGGLE_USERNAME: runtimeKaggleCreds.username } : {}),
          ...(runtimeKaggleCreds?.key ? { VLM_KAGGLE_KEY: runtimeKaggleCreds.key } : {}),
          ...(judgeStatusFile ? { VLM_KAGGLE_STATUS_FILE: judgeStatusFile } : {}),
        };
        const { stdout } = await runManagedCommand(python, args, {
          ...childOptions,
          env: mergedEnv,
          signal: combinedSignal,
          timeout: Math.max(inferenceTimeout, 3 * 60 * 60 * 1000),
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
        ephemeralJudgeKeys.delete(run.run_id);
        ephemeralJudgeCloudTokens.delete(run.run_id);
        ephemeralJudgeKaggleCreds.delete(run.run_id);
      } catch (error) {
        if (control.pauseRequested || isAbortLike(error)) {
          record.status = 'paused';
          record.error = pauseMessage('judge', record.completed_count, record.total_count);
          record.finished_at = new Date().toISOString();
        } else {
          const detail = error.stderr?.split('\n').find((line) => line.startsWith('Evaluator command failed: '));
          record.status = 'failed';
          record.error = detail
            ? detail.slice('Evaluator command failed: '.length).trim()
            : (error.message || 'Không thể chạy mô hình giám khảo tự động.');
          record.finished_at = new Date().toISOString();
          ephemeralJudgeKeys.delete(run.run_id);
          ephemeralJudgeCloudTokens.delete(run.run_id);
          ephemeralJudgeKaggleCreds.delete(run.run_id);
        }
      } finally {
        taskControls.delete(jobId);
        kaggleStatusFiles.delete(`judge:${run.run_id}`);
        record.progress_file = null;
        await rm(temporary, { force: true });
        await rm(directory, { recursive: true, force: true });
        work.delete(jobId);
      }
    })();
    work.set(jobId, task);
    return record;
  }

  router.post('/activity/:kind/:id/stop', async (request, response) => {
    const { kind, id } = request.params;
    if (!['detect', 'infer', 'judge'].includes(kind)) {
      return response.status(400).json({ error: 'Loại tác vụ không hợp lệ.' });
    }
    if (kind === 'judge') {
      const record = autoJudgeJobs.get(id);
      if (!record || record.status !== 'running') {
        return response.status(409).json({ error: 'Không có lượt chấm điểm đang chạy để ngưng.' });
      }
      const control = taskControls.get(record.job_id);
      if (control) {
        control.pauseRequested = true;
        control.controller.abort();
      }
      return response.json({ ok: true, status: 'stopping', job_id: record.job_id });
    }
    const job = await store.getJob(id);
    if (!job || (kind === 'detect' ? !isDetection(job) : !isInference(job))) {
      return response.status(404).json({ error: 'Không tìm thấy tác vụ.' });
    }
    if (!active(job)) {
      return response.status(409).json({ error: 'Tác vụ không còn ở trạng thái đang chạy.' });
    }
    if (job.status === 'queued') {
      const progress = isInference(job) ? progressOf(job, (await readRawRun(job.run_id))?.run) : null;
      const done = isDetection(job) ? (job.result?.attempted_count ?? 0) : (progress?.outputs ?? 0);
      const total = job.sample_ids.length;
      const updated = await store.updateJob(job.job_id, {
        status: 'failed',
        paused: true,
        phase: 'paused',
        finished_at: new Date().toISOString(),
        ...(progress ? { progress: { ...progress, running: 0 } } : {}),
        error: pauseMessage(kind, done, total),
      }, 'queued');
      if (!updated) return response.status(409).json({ error: 'Trạng thái tác vụ vừa thay đổi.' });
      return response.json({ ok: true, status: 'paused', job: updated });
    }
    const control = taskControls.get(job.job_id);
    if (!control) {
      return response.status(409).json({ error: 'Tác vụ đang chuyển trạng thái, thử lại sau vài giây.' });
    }
    control.pauseRequested = true;
    control.controller.abort();
    return response.json({ ok: true, status: 'stopping', job_id: job.job_id });
  });

  router.post('/activity/:kind/:id/resume', async (request, response) => {
    const submit = submissions.then(async () => {
      if (stopping) return response.status(503).json({ error: 'Worker đang dừng.' });
      const { kind, id } = request.params;
      if (!['detect', 'infer', 'judge'].includes(kind)) {
        return response.status(400).json({ error: 'Loại tác vụ không hợp lệ.' });
      }
      const providedKey = typeof request.body?.api_key === 'string' ? request.body.api_key.trim() : '';
      const providedCloudToken = typeof request.body?.cloud_token === 'string' ? request.body.cloud_token.trim() : '';
      const providedKaggleUsername = typeof request.body?.kaggle_username === 'string' ? request.body.kaggle_username.trim() : '';
      const providedKaggleKey = typeof request.body?.kaggle_key === 'string' ? request.body.kaggle_key.trim() : '';

      if (kind === 'judge') {
        const prev = autoJudgeJobs.get(id);
        if (!prev || prev.status !== 'paused' || !prev.request_config) {
          return response.status(409).json({ error: 'Không có lượt chấm điểm đã tạm ngưng để tiếp tục.' });
        }
        const input = await judgingInput(id, response);
        if (!input) return;
        const { run, bytes, fingerprint, completed } = input;
        const cfg = prev.request_config;
        let runtimeApiKey = '';
        let runtimeCloudToken = '';
        let runtimeKaggleCreds = null;
        if (cfg.mode === 'api') {
          runtimeApiKey = providedKey || ephemeralJudgeKeys.get(id) || '';
          if (!runtimeApiKey && !hasJudgeEnvKey()) {
            return response.status(400).json({
              error: 'Nhập API key (hoặc đặt GEMINI_API_KEY trong .env) để tiếp tục chấm điểm.',
              needs_api_key: true,
            });
          }
        } else if (cfg.mode === 'cloud') {
          if (cfg.cloudPlatform === 'kaggle_api') {
            const cached = ephemeralJudgeKaggleCreds.get(id);
            const creds = resolveKaggleCredentials({
              username: providedKaggleUsername || cached?.username || '',
              key: providedKaggleKey || cached?.key || '',
              env,
            });
            if (!creds.configured) {
              return response.status(400).json({
                error: 'Nhập Kaggle Username & API Key (hoặc lưu vào ~/.kaggle/kaggle.json) để tiếp tục chấm điểm trên Kaggle.',
              });
            }
            runtimeKaggleCreds = { username: creds.username, key: creds.key };
          } else {
            runtimeCloudToken = providedCloudToken || ephemeralJudgeCloudTokens.get(id) || '';
          }
        }
        const directory = await mkdtemp(join(tmpdir(), 'vlm-mmhal-judge-'));
        const rawFile = join(directory, 'bundle.json');
        const progressFile = join(directory, 'progress.json');
        await writeFile(rawFile, bytes, { mode: 0o600 });
        const args = cfg.mode === 'api'
          ? ['-m', 'worker.evaluators', 'judge-mmhal', rawFile, '--mode', 'api', '--provider', cfg.provider, '--base-url', cfg.baseUrl, '--api-model', cfg.model, '--progress-file', progressFile]
          : cfg.mode === 'cloud'
            ? [
              '-m', 'worker.evaluators', 'judge-mmhal', rawFile,
              '--mode', 'cloud',
              '--local-model', cfg.localId,
              '--cloud-platform', cfg.cloudPlatform,
              '--cloud-gpu', cfg.cloudGpu || 'NvidiaTeslaT4',
              ...(cfg.cloudUrl ? ['--cloud-url', cfg.cloudUrl] : []),
              '--progress-file', progressFile,
            ]
            : ['-m', 'worker.evaluators', 'judge-mmhal', rawFile, '--mode', 'local', '--local-model', cfg.localId, '--progress-file', progressFile];
        launchAutoJudgeTask({
          run, bytes, fingerprint, completed,
          mode: cfg.mode,
          judgeLabel: prev.judge_label,
          args,
          runtimeApiKey,
          runtimeCloudToken,
          runtimeKaggleCreds,
          requestConfig: { ...cfg, directory, progressFile },
        });
        return response.status(202).json(await readAutoJudgeStatus(run.run_id));
      }

      const job = await store.getJob(id);
      if (!job || (kind === 'detect' ? !isDetection(job) : !isInference(job))) {
        return response.status(404).json({ error: 'Không tìm thấy tác vụ.' });
      }
      if (job.status !== 'failed' || !job.paused) {
        return response.status(409).json({ error: 'Chỉ có thể tiếp tục tác vụ đang tạm ngưng.' });
      }
      const sameRunJobs = (await managedJobs()).filter((item) => item.run_id === job.run_id);
      if (sameRunJobs.some(active)) {
        return response.status(409).json({ error: 'Lượt chạy này đã có tác vụ đang hoạt động.' });
      }
      if (kind === 'detect') {
        const dcfg = job.detect_config ?? {};
        const dslots = dcfg.slot_modes ? normalizeSlotModes(dcfg.slot_modes, dcfg.backend || 'tri-jury') : null;
        const detectNeedsApi = dcfg.backend === 'tri-jury-api' || Boolean(dslots && slotModesUse(dslots, 'api')) || dcfg.visual_mode === 'api';
        if (providedCloudToken) ephemeralDetectCloudTokens.set(job.job_id, providedCloudToken);
        if (providedKaggleUsername && providedKaggleKey) {
          ephemeralDetectKaggleCreds.set(job.job_id, { username: providedKaggleUsername, key: providedKaggleKey });
        }
        if (detectNeedsApi) {
          if (providedKey) ephemeralDetectKeys.set(job.job_id, providedKey);
          if (!ephemeralDetectKeys.has(job.job_id) && !hasJudgeEnvKey()) {
            return response.status(400).json({
              error: 'Nhập API key (hoặc thêm GEMINI_API_KEY vào .env) để tiếp tục lượt Detect API.',
              needs_api_key: true,
            });
          }
        }
      } else if (kind === 'infer') {
        const existingSecrets = ephemeralInferSecrets.get(job.job_id) || {};
        const nextSecrets = {
          ...existingSecrets,
          ...(providedKey ? { api_key: providedKey } : {}),
          ...(providedCloudToken ? { cloud_token: providedCloudToken } : {}),
          ...(providedKaggleUsername ? { kaggle_username: providedKaggleUsername } : {}),
          ...(providedKaggleKey ? { kaggle_key: providedKaggleKey } : {}),
        };
        if (Object.keys(nextSecrets).length) ephemeralInferSecrets.set(job.job_id, nextSecrets);
      }
      const resumed = await store.updateJob(job.job_id, {
        status: 'queued',
        paused: false,
        phase: 'queued',
        error: null,
        finished_at: null,
        recovering: kind === 'infer',
      }, 'failed');
      if (!resumed) return response.status(409).json({ error: 'Trạng thái tác vụ vừa thay đổi.' });
      kick();
      return response.json({ ok: true, status: 'queued', job: kind === 'infer' ? await publicJob(resumed) : resumed });
    });
    submissions = submit.catch(() => {});
    return submit;
  });
  router.get('/hugging-face/execution', (_request, response) => response.json({
    local: env.VLM_HF_BENCHMARK !== '0',
    kaggle: env.VLM_HF_BENCHMARK !== '0' && store.mode === 'mongo' && hub.kaggleConfigured,
    kaggle_api: env.VLM_HF_BENCHMARK !== '0',
    cloud: env.VLM_HF_BENCHMARK !== '0',
    colab: env.VLM_HF_BENCHMARK !== '0',
    kaggle_live: env.VLM_HF_BENCHMARK !== '0',
    api: env.VLM_HF_BENCHMARK !== '0',
    phi4_local: Boolean(env.VLM_PHI4_PYTHON),
    max_samples: hubLimit,
    api_key_configured: hasJudgeEnvKey(),
    ...resolveCloudStatus(env),
  }));
  router.post('/hugging-face/jobs', async (request, response) => {
    const body = request.body;
    if (env.VLM_HF_BENCHMARK === '0') return response.status(409).json({ error: 'Benchmark Hub bị tắt trên backend.' });
    const offset = body?.offset ?? 0;
    const rawExec = body?.execution;
    if (!['local', 'kaggle', 'kaggle_api', 'cloud', 'colab', 'kaggle_live', 'api'].includes(rawExec) || !Number.isInteger(body.count)
      || body.count < 1 || !Number.isInteger(offset) || offset < 0 || offset > 1_000_000) {
      return response.status(400).json({ error: 'Chọn nơi chạy, số mẫu nguyên dương và vị trí bắt đầu hợp lệ.' });
    }
    const cloudPlatform = rawExec === 'kaggle'
      ? 'kaggle_cli'
      : rawExec === 'kaggle_api'
        ? 'kaggle_api'
        : normalizeCloudPlatform(body.cloud_platform, rawExec === 'kaggle_live' ? 'kaggle_live' : (rawExec === 'colab' ? 'colab' : 'kaggle_api'));
    const resolvedExecution = (rawExec === 'kaggle' || (rawExec === 'cloud' && cloudPlatform === 'kaggle_cli'))
      ? 'kaggle'
      : (rawExec === 'kaggle_api' || (rawExec === 'cloud' && cloudPlatform === 'kaggle_api'))
        ? 'kaggle_api'
        : ['cloud', 'colab', 'kaggle_live'].includes(rawExec)
          ? 'cloud'
          : rawExec;
    if (body.count > hubLimit) {
      return response.status(400).json({ error: `Giới hạn hệ thống là ${hubLimit.toLocaleString('vi-VN')} mẫu mỗi lượt.` });
    }
    if (resolvedExecution === 'kaggle' && (store.mode !== 'mongo' || !hub.kaggleConfigured)) {
      return response.status(409).json({ error: 'Kaggle CLI cần MongoDB và VLM_KAGGLE_USERNAME trên backend. Hãy dùng Kaggle 1-Click Tự động (REST API) không cần MongoDB/CLI.' });
    }
    let cloudConfig = null;
    let apiConfig = null;
    const runtimeSecrets = {};
    if (resolvedExecution === 'kaggle_api') {
      const creds = resolveKaggleCredentials({
        username: typeof body.kaggle_username === 'string' ? body.kaggle_username : '',
        key: typeof body.kaggle_key === 'string' ? body.kaggle_key : '',
        env,
      });
      if (!creds.configured) {
        return response.status(400).json({ error: 'Nhập Kaggle Username và API Key (hoặc chọn file kaggle.json) để chạy Kaggle 1-Click.' });
      }
      cloudConfig = {
        platform: 'kaggle_api',
        gpu: normalizeKaggleGpu(body.cloud_gpu, 'NvidiaTeslaT4'),
        kaggle_username: creds.username,
      };
      runtimeSecrets.kaggle_username = creds.username;
      runtimeSecrets.kaggle_key = creds.key;
    } else if (resolvedExecution === 'cloud') {
      const cloudUrl = normalizeCloudUrl(body.cloud_url, env);
      if (!cloudUrl) {
        return response.status(400).json({ error: 'Nhập Cloud GPU Worker URL hợp lệ (từ Google Colab / Kaggle Notebook) hoặc đặt VLM_CLOUD_GPU_URL trong .env.' });
      }
      cloudConfig = { platform: cloudPlatform, url: cloudUrl };
      if (typeof body.cloud_token === 'string' && body.cloud_token.trim()) {
        runtimeSecrets.cloud_token = body.cloud_token.trim();
      }
    } else if (resolvedExecution === 'api') {
      const provider = Object.hasOwn(API_PROVIDER_PRESETS, body.api_provider) ? body.api_provider : GEMINI_DEFAULTS.provider;
      const preset = API_PROVIDER_PRESETS[provider];
      const baseUrl = String(body.api_base_url || env.MMHAL_API_BASE_URL || preset.base_url).trim();
      const apiModel = String(body.api_model || env.MMHAL_API_MODEL || preset.model).trim();
      if (!/^https?:\/\//i.test(baseUrl) || !apiModel) {
        return response.status(400).json({ error: 'Nhập API Base URL và Model ID hợp lệ cho chế độ Mô hình API.' });
      }
      const key = typeof body.api_key === 'string' ? body.api_key.trim() : '';
      if (!key && !hasJudgeEnvKey()) {
        return response.status(400).json({ error: 'Thiếu API key: nhập API key trên giao diện hoặc đặt GEMINI_API_KEY / MMHAL_API_KEY trong .env.' });
      }
      apiConfig = { provider, base_url: baseUrl, model: apiModel };
      if (key) runtimeSecrets.api_key = key;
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
    if (resolvedExecution === 'local' && sources.model.adapter === 'phi4' && !env.VLM_PHI4_PYTHON) {
      return response.status(409).json({ error: 'Chạy Phi-4 qua GPU Cloud (Colab/Kaggle) hoặc cấu hình môi trường Python dành cho Phi-4.' });
    }
    if (sources.total !== null && offset + body.count > sources.total) {
      const remaining = Math.max(0, sources.total - offset).toLocaleString('vi-VN');
      return response.status(422).json({ error: `Split chỉ còn ${remaining} mẫu từ vị trí bắt đầu đã chọn.` });
    }
    if (stopping) return response.status(503).json({ error: 'Worker đang dừng.' });
    const run_id = `web-${randomUUID()}`;
    const sample_ids = Array.from({ length: body.count }, (_, index) => `hf-${String(offset + index).padStart(4, '0')}`);
    const modelForBundle = resolvedExecution === 'api'
      ? { id: `${apiConfig.provider}:${apiConfig.model}`, revision: 'api', adapter: 'api' }
      : sources.model;
    const runner_config = {
      run_id, sample_ids, model: modelForBundle, dataset: sources.dataset, protocol: sources.protocol,
      columns: Object.fromEntries(['image', 'question', 'reference', 'imageContent', 'options', 'pairKey', 'figureId']
        .filter((key) => typeof body.columns[key] === 'string' && body.columns[key]).map((key) => [key, body.columns[key]])),
      execution: resolvedExecution,
      ...(cloudConfig ? { cloud_config: cloudConfig } : {}),
      ...(apiConfig ? { api_config: apiConfig } : {}),
      offset, max_new_tokens: ['yes-no', 'pope', 'hallusionbench', 'mmmu-pro'].includes(sources.protocol) ? 32 : 256,
    };
    const job = await store.createJob({
      run_id, kind: 'infer', runner: 'hf-benchmark', runner_config, sample_ids,
      execution: resolvedExecution, retry_supported: false, phase: 'queued',
      model: { id: modelForBundle.id, label: modelForBundle.id, revision: modelForBundle.revision },
      dataset: { id: sources.dataset.id, label: `${sources.dataset.id} · ${sources.dataset.config}/${sources.dataset.split}`, revision: sources.dataset.revision },
      selection: offset === 0 ? { mode: 'first', count: body.count } : { mode: 'range', start: offset + 1, end: offset + body.count },
    });
    if (Object.keys(runtimeSecrets).length) ephemeralInferSecrets.set(job.job_id, runtimeSecrets);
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
      : await detector.image(raw.run.run_id, request.params.sampleId, raw.run);
    if (!image) return response.status(404).json({ error: 'Ảnh gốc không còn hoặc không khớp dữ liệu lượt chạy.' });
    response.set('X-Content-Type-Options', 'nosniff').set('Cache-Control', 'private, no-store');
    return response.type(image.content_type).send(image.bytes);
  });

  router.get('/runs/:id/detect', async (request, response) => {
    const raw = await readRawRun(request.params.id);
    if (!canDetect(raw?.run)) return response.status(404).json({ error: 'Lượt chạy thiếu dữ liệu cho giao thức này.' });
    const job = (await managedJobs()).find((item) => isDetection(item) && item.run_id === raw.run.run_id);
    const hallusion = isHallusionBench(raw.run);
    const hasSlotQuery = !hallusion && (
      typeof request.query.slot1_mode === 'string'
      || typeof request.query.slot2_mode === 'string'
      || typeof request.query.slot3_mode === 'string'
    );
    const querySlots = hasSlotQuery ? normalizeSlotModes({
      v10: request.query.slot1_mode,
      internvl: request.query.slot2_mode,
      gemma4: request.query.slot3_mode,
    }, typeof request.query.backend === 'string' ? request.query.backend : 'tri-jury') : null;
    const reqBackend = hallusion
      ? (typeof request.query.backend === 'string' ? normalizeHallusionBackend(request.query.backend) : null)
      : querySlots
        ? deriveBackendFromSlots(querySlots)
        : (typeof request.query.backend === 'string' ? normalizeMMHalBackend(request.query.backend) : null);
    const hasApiQuery = typeof request.query.api_model === 'string' || typeof request.query.api_provider === 'string'
      || typeof request.query.api_base_url === 'string' || typeof request.query.api_vision_mode === 'string';
    const hasCloudQuery = typeof request.query.cloud_url === 'string' || typeof request.query.cloud_platform === 'string' || typeof request.query.cloud_gpu === 'string';
    const readOpts = isMMHal(raw.run) && reqBackend ? {
      backend: reqBackend,
      ...(querySlots ? { slot_modes: querySlots } : {}),
      ...(hasCloudQuery ? {
        cloud_platform: normalizeCloudPlatform(request.query.cloud_platform, 'kaggle_api'),
        cloud_gpu: normalizeKaggleGpu(request.query.cloud_gpu, 'NvidiaTeslaT4'),
        cloud_url: typeof request.query.cloud_url === 'string' ? request.query.cloud_url : (env.VLM_CLOUD_GPU_URL || ''),
      } : {}),
      ...((reqBackend === 'tri-jury-api' || Boolean(querySlots && slotModesUse(querySlots, 'api'))) && hasApiQuery ? {
        api_provider: typeof request.query.api_provider === 'string' ? request.query.api_provider : GEMINI_DEFAULTS.provider,
        api_base_url: typeof request.query.api_base_url === 'string' ? request.query.api_base_url : (env.MMHAL_API_BASE_URL || GEMINI_DEFAULTS.base_url),
        api_model: typeof request.query.api_model === 'string' ? request.query.api_model : (env.MMHAL_API_MODEL || GEMINI_DEFAULTS.model),
        api_vision_mode: typeof request.query.api_vision_mode === 'string' ? request.query.api_vision_mode : GEMINI_DEFAULTS.vision_mode,
      } : {}),
    } : hallusion && reqBackend ? { backend: reqBackend } : (!isMMHal(raw.run) && !hallusion && typeof request.query.visual_mode === 'string' ? {
      visual_mode: normalizeExecutionMode(request.query.visual_mode, 'local'),
      ...(hasCloudQuery ? {
        cloud_platform: normalizeCloudPlatform(request.query.cloud_platform, 'kaggle_api'),
        cloud_gpu: normalizeKaggleGpu(request.query.cloud_gpu, 'NvidiaTeslaT4'),
        cloud_url: typeof request.query.cloud_url === 'string' ? request.query.cloud_url : (env.VLM_CLOUD_GPU_URL || ''),
      } : {}),
      ...(hasApiQuery ? {
        api_provider: typeof request.query.api_provider === 'string' ? request.query.api_provider : GEMINI_DEFAULTS.provider,
        api_base_url: typeof request.query.api_base_url === 'string' ? request.query.api_base_url : (env.MMHAL_API_BASE_URL || GEMINI_DEFAULTS.base_url),
        api_model: typeof request.query.api_model === 'string' ? request.query.api_model : (env.MMHAL_API_MODEL || GEMINI_DEFAULTS.model),
        api_vision_mode: typeof request.query.api_vision_mode === 'string' ? request.query.api_vision_mode : GEMINI_DEFAULTS.vision_mode,
      } : {}),
    } : undefined);
    const state = await detector.read(raw.run, readOpts);
    const savedSidecars = await detector.listSidecars(raw.run);
    const checked = new Set((state?.rows ?? []).filter((row) => !row.error).map((row) => row.sample_id));
    const liveCloud = job && active(job) ? await readKaggleLiveStatus(job.job_id) : null;
    const jobPayload = job?.status === 'completed' && !state
      ? null
      : job
        ? { ...job, ...(liveCloud ? { phase: liveCloud.phase, cloud_live: liveCloud } : {}) }
        : null;
    return response.json({
      job: jobPayload,
      remaining_count: raw.run.samples.filter((sample) => sample.status === 'completed'
        && sample.response?.trim() && eligibleSample(sample, raw.run) && !checked.has(sample.sample_id)).length,
      detector: state ? {
        id: state.detector_id,
        model_id: state.model_id,
        revision: state.model_revision,
        backend: state.mmhal_backend ?? state.hallusion_backend ?? null,
        slot_modes: state.slot_modes ?? null,
      } : null,
      saved_sidecars: savedSidecars,
      api_key_configured: hasJudgeEnvKey(),
      cloud_gpu_status: resolveCloudStatus(env),
      execution_modes: EXECUTION_MODES,
      cloud_platforms: CLOUD_PLATFORMS,
      tri_jury_slots: TRI_JURY_SLOTS,
      tri_jury_presets: TRI_JURY_PRESETS,
      mmhal_backends: MMHAL_BACKENDS,
      hallusion_backends: HALLUSION_BACKENDS,
      hallusion_summary: hallusion ? (state?.run_summary ?? null) : null,
      dataset_profile: detectDatasetProfile(raw.run),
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
      const isDiskHallusion = diskHallusionRunId.test(run.run_id) && isHallusionBench(run);
      if (!inference.length && !isDiskHallusion) return response.status(404).json({ error: 'Lượt suy luận không thuộc worker web.' });
      if (jobs.some(active)) return response.status(409).json({ error: 'Lượt chạy đã có job đang chờ hoặc đang chạy.' });
      const byId = new Map(run.samples.map((sample) => [sample.sample_id, sample]));
      const hubRun = run.samples.some(isHubSample);
      const hasResponse = (sample) => sample.status === 'completed' && Boolean(sample.response?.trim());
      const {
        sample_ids, scope, count, backend, slot_modes, slot_api_models, visual_mode,
        cloud_platform, cloud_gpu, cloud_url, cloud_token, kaggle_username, kaggle_key,
        api_provider, api_base_url, api_model, api_vision_mode, api_key,
      } = request.body ?? {};
      let detectConfig = null;
      let runtimeApiKey = null;
      let runtimeCloudToken = null;
      let runtimeKaggleCreds = null;
      if (isHallusionBench(run)) {
        const chosen = backend ?? 'single_sample';
        if (!['single_sample', 'paired_audit'].includes(chosen)) {
          return response.status(400).json({ error: 'Chọn chế độ HallusionBench hợp lệ (single_sample hoặc paired_audit).' });
        }
        detectConfig = { backend: chosen };
      } else if (isMMHal(run)) {
        if (backend !== undefined && !['tri-jury', 'tri-jury-api', 'tri-jury-cloud'].includes(backend)) {
          return response.status(400).json({ error: 'Chọn chế độ Tri-Jury v1 hợp lệ (tri-jury, tri-jury-cloud hoặc tri-jury-api).' });
        }
        const resolvedSlots = normalizeSlotModes(slot_modes, backend ?? 'tri-jury');
        const chosen = slot_modes ? deriveBackendFromSlots(resolvedSlots) : (backend ?? 'tri-jury');
        const usesApi = slotModesUse(resolvedSlots, 'api');
        const usesCloud = slotModesUse(resolvedSlots, 'cloud');
        detectConfig = { backend: chosen, slot_modes: resolvedSlots };
        if (usesCloud) {
          const plat = normalizeCloudPlatform(cloud_platform, 'kaggle_api');
          if (plat === 'kaggle_api') {
            const creds = resolveKaggleCredentials({
              username: typeof kaggle_username === 'string' ? kaggle_username : '',
              key: typeof kaggle_key === 'string' ? kaggle_key : '',
              env,
            });
            if (!creds.configured) {
              return response.status(400).json({
                error: 'Thiếu Kaggle Username & API Key: chọn file kaggle.json hoặc nhập trực tiếp trên web để chạy Kaggle 1-Click.',
              });
            }
            detectConfig.cloud_platform = 'kaggle_api';
            detectConfig.cloud_gpu = normalizeKaggleGpu(cloud_gpu, 'NvidiaTeslaT4');
            runtimeKaggleCreds = { username: creds.username, key: creds.key };
          } else {
            if (plat === 'kaggle_cli' && !hub.kaggleConfigured) {
              return response.status(409).json({
                error: 'Chế độ Kaggle CLI cần VLM_KAGGLE_USERNAME trên backend. Hãy dùng Kaggle 1-Click Tự động (REST API) hoặc Google Colab.',
              });
            }
            const resolvedUrl = normalizeCloudUrl(cloud_url, env);
            if (plat !== 'kaggle_cli' && !resolvedUrl) {
              return response.status(400).json({
                error: 'Thiếu Cloud GPU Worker URL: mở Notebook Google Colab / Kaggle, sao chép URL tunnel dán vào giao diện hoặc đặt VLM_CLOUD_GPU_URL trong .env.',
              });
            }
            detectConfig.cloud_platform = plat;
            if (resolvedUrl) detectConfig.cloud_url = resolvedUrl;
            runtimeCloudToken = typeof cloud_token === 'string' && cloud_token.trim() ? cloud_token.trim() : null;
          }
        }
        if (usesApi) {
          const provider = Object.hasOwn(API_PROVIDER_PRESETS, api_provider) ? api_provider : GEMINI_DEFAULTS.provider;
          const preset = API_PROVIDER_PRESETS[provider];
          const baseUrl = String(api_base_url || env.MMHAL_API_BASE_URL || preset.base_url).trim();
          const model = String(api_model || env.MMHAL_API_MODEL || preset.model).trim();
          const visionMode = ['auto', 'api_vision', 'local_vision_bridge'].includes(api_vision_mode) ? api_vision_mode : preset.vision_mode;
          if (!/^https?:\/\//i.test(baseUrl) || !model) {
            return response.status(400).json({ error: 'Nhập API Base URL (http/https) và tên model API hợp lệ.' });
          }
          runtimeApiKey = typeof api_key === 'string' && api_key.trim() ? api_key.trim() : null;
          if (!runtimeApiKey && !hasJudgeEnvKey()) {
            return response.status(400).json({ error: 'Thiếu API key: nhập API key trên giao diện hoặc đặt GEMINI_API_KEY / MMHAL_API_KEY trong .env.' });
          }
          Object.assign(detectConfig, {
            api_provider: provider,
            api_base_url: baseUrl,
            api_model: model,
            api_vision_mode: visionMode,
          });
          if (slot_api_models && typeof slot_api_models === 'object') {
            const cleanOverrides = Object.fromEntries(
              ['v10', 'internvl', 'gemma4']
                .map((k) => [k, String(slot_api_models[k] || '').trim()])
                .filter(([, v]) => Boolean(v)),
            );
            if (Object.keys(cleanOverrides).length) detectConfig.slot_api_models = cleanOverrides;
          }
        }
      } else if (visual_mode && visual_mode !== 'local') {
        const vmode = normalizeExecutionMode(visual_mode, 'local');
        detectConfig = { visual_mode: vmode };
        if (vmode === 'cloud') {
          const plat = normalizeCloudPlatform(cloud_platform, 'kaggle_api');
          if (plat === 'kaggle_api') {
            const creds = resolveKaggleCredentials({
              username: typeof kaggle_username === 'string' ? kaggle_username : '',
              key: typeof kaggle_key === 'string' ? kaggle_key : '',
              env,
            });
            if (!creds.configured) {
              return response.status(400).json({ error: 'Thiếu Kaggle Username & API Key để chạy kiểm tra thị giác trên Kaggle 1-Click.' });
            }
            detectConfig.cloud_platform = 'kaggle_api';
            detectConfig.cloud_gpu = normalizeKaggleGpu(cloud_gpu, 'NvidiaTeslaT4');
            runtimeKaggleCreds = { username: creds.username, key: creds.key };
          } else {
            const resolvedUrl = normalizeCloudUrl(cloud_url, env);
            if (!resolvedUrl) {
              return response.status(400).json({ error: 'Nhập Cloud GPU Worker URL hợp lệ cho bước kiểm tra thị giác trên Colab/Kaggle.' });
            }
            detectConfig.cloud_platform = plat;
            detectConfig.cloud_url = resolvedUrl;
            runtimeCloudToken = typeof cloud_token === 'string' && cloud_token.trim() ? cloud_token.trim() : null;
          }
        } else if (vmode === 'api') {
          const provider = Object.hasOwn(API_PROVIDER_PRESETS, api_provider) ? api_provider : GEMINI_DEFAULTS.provider;
          const preset = API_PROVIDER_PRESETS[provider];
          const baseUrl = String(api_base_url || env.MMHAL_API_BASE_URL || preset.base_url).trim();
          const model = String(api_model || env.MMHAL_API_MODEL || preset.model).trim();
          const visionMode = ['auto', 'api_vision', 'local_vision_bridge'].includes(api_vision_mode) ? api_vision_mode : preset.vision_mode;
          if (!/^https?:\/\//i.test(baseUrl) || !model) {
            return response.status(400).json({ error: 'Nhập API Base URL và Model ID hợp lệ.' });
          }
          runtimeApiKey = typeof api_key === 'string' && api_key.trim() ? api_key.trim() : null;
          if (!runtimeApiKey && !hasJudgeEnvKey()) {
            return response.status(400).json({ error: 'Thiếu API key cho bước kiểm tra thị giác API.' });
          }
          Object.assign(detectConfig, { api_provider: provider, api_base_url: baseUrl, api_model: model, api_vision_mode: visionMode });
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
      if (missing.length && !inference.length) {
        return response.status(409).json({
          error: 'Lượt chạy trên đĩa không hỗ trợ suy luận lại mẫu lỗi.',
          missing_inference_sample_ids: missing,
        });
      }
      const dependency = missing.length ? await queueInferenceRetry(inference, missing) : null;
      const job = await store.createJob({
        run_id: run.run_id, kind: 'detect', runner: 'd04-local', sample_ids: sampleIds,
        depends_on: dependency?.job_id ?? null,
        ...(detectConfig ? { detect_config: detectConfig } : {}),
      });
      if (runtimeApiKey) ephemeralDetectKeys.set(job.job_id, runtimeApiKey);
      if (runtimeCloudToken) ephemeralDetectCloudTokens.set(job.job_id, runtimeCloudToken);
      if (runtimeKaggleCreds) ephemeralDetectKaggleCreds.set(job.job_id, runtimeKaggleCreds);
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
      cloud_gpu_status: resolveCloudStatus(env),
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
      const mode = ['api', 'local', 'cloud'].includes(body.mode) ? body.mode : '';
      if (!mode) {
        return response.status(400).json({ error: 'Chọn chế độ giám khảo là "api", "cloud" hoặc "local".' });
      }
      let args;
      let judgeLabel;
      let runtimeApiKey = '';
      let runtimeCloudToken = '';
      let requestConfig;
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
        requestConfig = { mode: 'api', provider, baseUrl, model, directory, progressFile };
        args = [
          '-m', 'worker.evaluators', 'judge-mmhal', rawFile,
          '--mode', 'api',
          '--provider', provider,
          '--base-url', baseUrl,
          '--api-model', model,
          '--progress-file', progressFile,
        ];
      } else if (mode === 'cloud') {
        const localId = typeof body.local_model === 'string' && body.local_model.trim()
          ? body.local_model.trim() : MMHAL_LOCAL_JUDGES[0].id;
        const localMeta = MMHAL_LOCAL_JUDGES.find((item) => item.id === localId);
        if (!localMeta) {
          await rm(directory, { recursive: true, force: true });
          return response.status(400).json({ error: `Mô hình giám khảo GPU Cloud không hợp lệ: ${localId}.` });
        }
        const cloudPlatform = normalizeCloudPlatform(body.cloud_platform, 'kaggle_api');
        const cloudGpu = normalizeKaggleGpu(body.cloud_gpu, 'NvidiaTeslaT4');
        let runtimeKaggleCreds = null;
        let cloudUrl = '';
        if (cloudPlatform === 'kaggle_api') {
          const creds = resolveKaggleCredentials({
            username: typeof body.kaggle_username === 'string' ? body.kaggle_username : '',
            key: typeof body.kaggle_key === 'string' ? body.kaggle_key : '',
            env,
          });
          if (!creds.configured) {
            await rm(directory, { recursive: true, force: true });
            return response.status(400).json({ error: 'Nhập Kaggle Username & API Key (hoặc chọn file kaggle.json) để chấm điểm 1-Click trên Kaggle.' });
          }
          runtimeKaggleCreds = { username: creds.username, key: creds.key };
        } else {
          cloudUrl = normalizeCloudUrl(body.cloud_url, env);
          if (!cloudUrl) {
            await rm(directory, { recursive: true, force: true });
            return response.status(400).json({ error: 'Nhập Cloud GPU Worker URL hợp lệ (Google Colab / Kaggle) hoặc đặt VLM_CLOUD_GPU_URL trong .env.' });
          }
          runtimeCloudToken = typeof body.cloud_token === 'string' ? body.cloud_token.trim() : '';
        }
        const gpuShort = cloudGpu.includes('T4') ? 'T4 x2' : (cloudGpu.includes('P100') ? 'P100' : 'CPU');
        const platTag = cloudPlatform === 'kaggle_api' ? `Kaggle ${gpuShort}` : (cloudPlatform.startsWith('kaggle') ? 'Kaggle' : 'Colab');
        judgeLabel = `GPU Cloud · ${platTag} (${localMeta.repo.split('/').pop()})`;
        requestConfig = { mode: 'cloud', localId, cloudPlatform, cloudGpu, cloudUrl, directory, progressFile };
        args = [
          '-m', 'worker.evaluators', 'judge-mmhal', rawFile,
          '--mode', 'cloud',
          '--local-model', localId,
          '--cloud-platform', cloudPlatform,
          '--cloud-gpu', cloudGpu,
          ...(cloudUrl ? ['--cloud-url', cloudUrl] : []),
          '--progress-file', progressFile,
        ];
        await writeFile(rawFile, bytes, { mode: 0o600 });
        launchAutoJudgeTask({
          run, bytes, fingerprint, completed, mode, judgeLabel, args, runtimeApiKey, runtimeCloudToken, runtimeKaggleCreds, requestConfig,
        });
        return response.status(202).json(await readAutoJudgeStatus(run.run_id));
      } else {
        const localId = typeof body.local_model === 'string' && body.local_model.trim()
          ? body.local_model.trim() : MMHAL_LOCAL_JUDGES[0].id;
        const localMeta = MMHAL_LOCAL_JUDGES.find((item) => item.id === localId);
        if (!localMeta) {
          await rm(directory, { recursive: true, force: true });
          return response.status(400).json({ error: `Mô hình giám khảo cục bộ không hợp lệ: ${localId}.` });
        }
        judgeLabel = `Cục bộ (${localMeta.repo.split('/').pop()})`;
        requestConfig = { mode: 'local', localId, directory, progressFile };
        args = [
          '-m', 'worker.evaluators', 'judge-mmhal', rawFile,
          '--mode', 'local',
          '--local-model', localId,
          '--progress-file', progressFile,
        ];
      }

      await writeFile(rawFile, bytes, { mode: 0o600 });
      launchAutoJudgeTask({
        run, bytes, fingerprint, completed, mode, judgeLabel, args, runtimeApiKey, runtimeCloudToken, requestConfig,
      });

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
      let runtimeSecrets = null;
      if (body.config) {
        const execMode = normalizeExecutionMode(body.execution, 'local');
        const model = modelById.get(body.config.model_id);
        const dataset = datasetById.get(body.config.dataset_id);
        if (!dataset || (execMode !== 'api' && !model) || Object.keys(body.config).some((key) => !['model_id', 'dataset_id'].includes(key))) {
          return response.status(400).json({ error: 'Model hoặc dataset không có trong danh mục worker.' });
        }
        if (execMode === 'local' && model.availability !== 'ready') {
          return response.status(409).json({ error: 'Thiếu trọng số hoặc môi trường Python của model trên máy. Hãy chọn GPU Cloud (Colab/Kaggle) hoặc Mô hình API.' });
        }
        let executionConfig = { execution: execMode };
        let displayModel = model;
        if (execMode === 'cloud') {
          const cloudPlatform = normalizeCloudPlatform(body.cloud_platform, 'kaggle_api');
          if (cloudPlatform === 'kaggle_api') {
            const creds = resolveKaggleCredentials({
              username: typeof body.kaggle_username === 'string' ? body.kaggle_username : '',
              key: typeof body.kaggle_key === 'string' ? body.kaggle_key : '',
              env,
            });
            if (!creds.configured) {
              return response.status(400).json({ error: 'Nhập Kaggle Username & API Key (hoặc chọn file kaggle.json) để chạy Kaggle 1-Click.' });
            }
            const cloudGpu = normalizeKaggleGpu(body.cloud_gpu, 'NvidiaTeslaT4');
            executionConfig = { execution: 'cloud', cloud_platform: 'kaggle_api', cloud_gpu: cloudGpu };
            runtimeSecrets = { kaggle_username: creds.username, kaggle_key: creds.key };
          } else {
            const cloudUrl = normalizeCloudUrl(body.cloud_url, env);
            if (!cloudUrl) {
              return response.status(400).json({ error: 'Nhập Cloud GPU Worker URL hợp lệ (Google Colab / Kaggle) hoặc đặt VLM_CLOUD_GPU_URL trong .env.' });
            }
            executionConfig = { execution: 'cloud', cloud_platform: cloudPlatform, cloud_url: cloudUrl };
            if (typeof body.cloud_token === 'string' && body.cloud_token.trim()) {
              runtimeSecrets = { cloud_token: body.cloud_token.trim() };
            }
          }
        } else if (execMode === 'api') {
          const provider = Object.hasOwn(API_PROVIDER_PRESETS, body.api_provider) ? body.api_provider : GEMINI_DEFAULTS.provider;
          const preset = API_PROVIDER_PRESETS[provider];
          const baseUrl = String(body.api_base_url || env.MMHAL_API_BASE_URL || preset.base_url).trim();
          const apiModel = String(body.api_model || env.MMHAL_API_MODEL || preset.model).trim();
          if (!/^https?:\/\//i.test(baseUrl) || !apiModel) {
            return response.status(400).json({ error: 'Nhập API Base URL và Model ID hợp lệ.' });
          }
          const key = typeof body.api_key === 'string' ? body.api_key.trim() : '';
          if (!key && !hasJudgeEnvKey()) {
            return response.status(400).json({ error: 'Thiếu API key: nhập API key trên web hoặc đặt GEMINI_API_KEY / MMHAL_API_KEY trong .env.' });
          }
          executionConfig = { execution: 'api', api_provider: provider, api_base_url: baseUrl, api_model: apiModel };
          if (key) runtimeSecrets = { api_key: key };
          displayModel = {
            id: `${provider}:${apiModel}`,
            label: `API · ${apiModel}`,
            revision: 'api',
            kind: 'api',
            availability: 'ready',
          };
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
          run_id: `web-${randomUUID()}`, model: displayModel, dataset: datasetInfo, selection, retry_of: null,
          runner_config: { model_id: model?.id || 'smolvlm2-2.2b-instruct', dataset_id: dataset.id },
          execution: execMode,
          execution_config: executionConfig,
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
      if (runtimeSecrets) ephemeralInferSecrets.set(job.job_id, runtimeSecrets);
      kick();
      return response.status(201).json(await publicJob(job));
    });
    submissions = submit.catch(() => {});
    return submit;
  });

  return {
    router,
    getRun,
    listSidecars: async (run) => {
      const raw = await readRawRun(run.run_id);
      return detector.listSidecars(raw?.run ?? run);
    },
    listRuns: async () => {
      const ids = new Set((await managedJobs()).map((job) => job.run_id));
      try {
        for (const entry of await readdir(root, { withFileTypes: true })) {
          if (entry.isDirectory() && diskHallusionRunId.test(entry.name)) {
            ids.add(entry.name);
          }
        }
      } catch (error) {
        if (error.code !== 'ENOENT') throw error;
      }
      return (await Promise.all([...ids].map((id) => getRun(id)))).filter(Boolean);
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
