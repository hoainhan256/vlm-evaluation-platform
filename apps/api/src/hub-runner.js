import { choiceAnswer } from './protocol-detect.js';
import { createHash, randomUUID } from 'node:crypto';
import { mkdir, mkdtemp, readFile, rename, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { validateBundle } from './contracts.js';
import { runHubNotebookOnKaggleRest } from './kaggle-api.js';

const workerSource = new URL('../../../worker/hub_benchmark.py', import.meta.url);
const compatibilityFiles = ['worker/__init__.py', 'worker/model_adapters/__init__.py', 'worker/model_adapters/base.py',
  'worker/model_adapters/mmhal_models.py'];
const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');
const outputName = 'benchmark-result.json';
const binaryProtocol = 'hub-yes-no-v1';
const mmmuProtocol = 'mmmu-pro-direct-v1';
const choiceLabels = 'ABCDEFGHIJ';
const label = (text) => text.trim().toLowerCase();
const ratio = (key, label, value) => ({ key, label, value, unit: 'ratio' });
const count = (key, label, value) => ({ key, label, value, unit: 'count' });
const imageHash = /^[a-f0-9]{64}$/;
const hubSample = /^hf-[0-9]{4,8}$/;
const maxImage = 12 * 1024 * 1024;
const pngSignature = Buffer.from('89504e470d0a1a0a', 'hex');

async function readPng(path, digest) {
  if ((await stat(path)).size > maxImage) throw new Error('Ảnh kết quả vượt quá 12 MiB.');
  const bytes = await readFile(path);
  if (!bytes.subarray(0, 8).equals(pngSignature) || sha(bytes) !== digest) {
    throw new Error('Ảnh kết quả không khớp dữ liệu lượt chạy.');
  }
  return bytes;
}

export async function readHubImage(root, runId, sample) {
  if (!hubSample.test(sample.sample_id) || !imageHash.test(sample.metadata.image_sha256)
    || sample.image_ref !== `hub-images/${sample.sample_id}.png`) return null;
  try {
    return { content_type: 'image/png', bytes: await readPng(join(root, runId, sample.image_ref), sample.metadata.image_sha256) };
  } catch {
    return null;
  }
}

export function buildHubBundle(spec, specBytes, result) {
  if (result?.run_id !== spec.run_id || result.spec_sha256 !== sha(specBytes)
    || JSON.stringify(result.model) !== JSON.stringify(spec.model)
    || JSON.stringify(result.dataset) !== JSON.stringify(spec.dataset)
    || !Array.isArray(result.samples) || result.samples.length !== spec.sample_ids.length
    || !result.runtime || typeof result.runtime !== 'object') {
    throw new Error('Kết quả không khớp mã lượt chạy, cấu hình hoặc số mẫu đã gửi.');
  }
  const received = new Map(result.samples.map((sample) => [sample.sample_id, sample]));
  if (received.size !== spec.sample_ids.length || spec.sample_ids.some((id) => !received.has(id))) {
    throw new Error('Kết quả có mã mẫu bị trùng, sai hoặc bị thiếu.');
  }
  const binary = { tp: 0, tn: 0, fp: 0, fn: 0, invalid: 0 };
  const choices = { correct: 0, invalid: 0 };
  const samples = spec.sample_ids.map((sampleId) => {
    const row = received.get(sampleId);
    const done = row.status === 'completed';
    if (typeof row.question !== 'string' || !row.question.trim()
      || (done ? typeof row.response !== 'string' || !row.response.trim()
        : row.status !== 'failed' || row.response !== null)
      || (row.reference !== null && typeof row.reference !== 'string')) {
      throw new Error('Kết quả chứa mẫu không hợp lệ.');
    }
    const metadata = { hub_protocol: spec.protocol };
    if (spec.protocol === 'yes-no' && spec.columns?.pairKey) {
      for (const key of ['figure_id', 'pair_key']) {
        if (typeof row.metadata?.[key] !== 'string' || !row.metadata[key].trim()) throw new Error('Thiếu mã nhóm hoặc mã hình.');
        metadata[key] = row.metadata[key];
      }
      metadata.visual_input = '1';
    }
    if (spec.protocol === 'inference' && spec.columns?.options) {
      const items = row.metadata?.options;
      if (!Array.isArray(items) || items.length < 2 || items.length > 10
        || !items.every((v) => typeof v === 'string' && v.trim())
        || !row.reference || choiceAnswer(row.reference, items.length) !== row.reference) {
        throw new Error('Lựa chọn hoặc đáp án không hợp lệ.');
      }
      metadata.options = items;
    }
    if (row.image_sha256 !== undefined) {
      if (!hubSample.test(sampleId) || !imageHash.test(row.image_sha256)) throw new Error('Mã ảnh trong kết quả không hợp lệ.');
      metadata.image_sha256 = row.image_sha256;
    }
    if (typeof row.metadata?.image_unavailable === 'string') metadata.image_unavailable = row.metadata.image_unavailable;
    if (spec.protocol === 'pope') {
      const strategy = row.metadata?.strategy;
      if (!['random', 'popular', 'adversarial'].includes(strategy) || !['yes', 'no'].includes(row.reference)) {
        throw new Error('Kết quả POPE thiếu nhãn hoặc nhóm câu hỏi hợp lệ.');
      }
      metadata.strategy = strategy;
      if (['string', 'number'].includes(typeof row.metadata.question_id)) metadata.question_id = row.metadata.question_id;
    }
    if (spec.protocol === 'hallusionbench') {
      const keys = ['category', 'subcategory', 'visual_input', 'set_id', 'figure_id', 'question_id', 'pair_key'];
      if (!['0', '1'].includes(row.reference) || !keys.every((key) => typeof row.metadata?.[key] === 'string' && row.metadata[key])
        || (row.metadata.visual_input === '1' && typeof row.metadata.figure_key !== 'string')) {
        throw new Error('Kết quả HallusionBench thiếu nhãn hoặc mã nhóm.');
      }
      for (const key of [...keys, 'figure_key']) {
        if (typeof row.metadata[key] === 'string') metadata[key] = row.metadata[key];
      }
    }
    let evaluation = null;
    if (spec.protocol === 'mmhal') {
      if (!row.reference?.trim() || !Array.isArray(row.metadata?.image_content)
        || row.metadata.image_content.some((tag) => typeof tag !== 'string' || !tag.trim())) {
        throw new Error('Kết quả thiếu đầu vào chấm MMHal.');
      }
      metadata.image_content = row.metadata.image_content;
    }
    if (spec.protocol === 'mmmu-pro') {
      const { options, image_count: imageCount } = row.metadata ?? {};
      if (!Array.isArray(options) || options.length < 2 || options.length > 10
        || options.some((item) => typeof item !== 'string' || !item.trim())
        || typeof row.reference !== 'string' || row.reference.length !== 1
        || !choiceLabels.slice(0, options.length).includes(row.reference)
        || !Number.isInteger(imageCount) || imageCount < 1 || imageCount > 7) {
        throw new Error('Kết quả MMMU-Pro thiếu lựa chọn, đáp án hoặc thông tin ảnh hợp lệ.');
      }
      metadata.options = options;
      metadata.image_count = imageCount;
      if (done) {
        const prediction = choiceAnswer(row.response, options.length);
        const isCorrect = prediction === row.reference;
        if (isCorrect) choices.correct += 1;
        if (!prediction) choices.invalid += 1;
        evaluation = { protocol: mmmuProtocol, result: {
          reference: row.reference, prediction, is_correct: isCorrect,
          ...(!prediction && { error_type: 'format_violation' }),
        } };
      }
    }
    if (spec.protocol === 'yes-no') {
      const reference = label(row.reference ?? '');
      if (!['yes', 'no'].includes(reference)) throw new Error('Kết quả thiếu nhãn Yes/No hợp lệ.');
      if (done) {
        const prediction = label(row.response).replace(/[.!?]$/, '').trim();
        const valid = ['yes', 'no'].includes(prediction);
        if (!valid) binary.invalid += 1;
        else if (reference === 'yes') binary[prediction === 'yes' ? 'tp' : 'fn'] += 1;
        else binary[prediction === 'yes' ? 'fp' : 'tn'] += 1;
        evaluation = { protocol: binaryProtocol, result: {
          reference, prediction: valid ? prediction : null, is_correct: valid && reference === prediction,
        } };
      }
    }
    return {
      sample_id: sampleId, question: row.question,
      image_ref: metadata.image_sha256 ? `hub-images/${sampleId}.png` : null, reference: row.reference,
      metadata, status: row.status, response: row.response, evaluation, findings: [],
      ...(done ? {} : { error: 'Worker không sinh được câu trả lời cho mẫu này.' }),
    };
  });
  const outputs = samples.filter((sample) => sample.status === 'completed').length;
  const { tp, tn, fp, fn, invalid } = binary;
  const precision = tp / (tp + fp || 1);
  const recall = tp / (tp + fn || 1);
  return validateBundle({
    schema_version: '1.0', run_id: spec.run_id, source: 'worker',
    model: { id: spec.model.id, label: spec.model.id, revision: spec.model.revision },
    dataset: { id: spec.dataset.id, label: spec.dataset.id, revision: spec.dataset.revision },
    status: outputs === samples.length ? 'completed' : 'failed',
    progress: { requested: samples.length, outputs },
    benchmark: spec.protocol === 'yes-no' ? {
      protocol: binaryProtocol, evaluated_samples: outputs,
      metrics: [
        ratio('accuracy', 'Accuracy', (tp + tn) / (outputs || 1)),
        ratio('precision', 'Precision (đầu ra Yes/No hợp lệ)', precision),
        ratio('recall', 'Recall (đầu ra Yes/No hợp lệ)', recall),
        ratio('f1', 'F1 (đầu ra Yes/No hợp lệ)', 2 * precision * recall / (precision + recall || 1)),
        ...Object.entries({ tp, tn, fp, fn }).map(([key, value]) => count(key, key.toUpperCase(), value)),
        count('invalid', 'Đầu ra không đúng định dạng Yes/No', invalid),
      ],
    } : spec.protocol === 'mmmu-pro' ? {
      protocol: mmmuProtocol, evaluated_samples: outputs,
      metrics: [
        ratio('accuracy', 'Accuracy', choices.correct / (outputs || 1)),
        count('correct', 'Số câu đúng', choices.correct),
        count('invalid', 'Đầu ra không đúng định dạng', choices.invalid),
      ],
    } : null,
    samples,
  });
}

const writeJson = (file, value) => writeFile(file, JSON.stringify(value) + '\n', { mode: 0o600 });

export function createHubRunner({ root, python, invoke, env, inferenceTimeout, pollMs = 15_000, fetchImpl }) {
  const owner = env.VLM_KAGGLE_USERNAME;
  const kaggle = env.VLM_KAGGLE_CLI || 'kaggle';
  const kaggleConfigured = typeof owner === 'string' && /^[a-z0-9_-]+$/i.test(owner);
  const command = (args, timeout = 90_000) => invoke(kaggle, ['kernels', ...args], { timeout });

  async function buildHubNotebookObject(job, specBytes) {
    const phi = job.runner_config.model.adapter === 'phi4';
    const dependencies = phi
      ? ['transformers==4.48.2', 'accelerate==1.3.0', 'peft==0.13.2', 'Pillow>=11,<12',
        'backoff', 'soundfile', 'scipy', 'datasets>=4,<5', 'huggingface_hub<1.0']
      : ['transformers==5.23.0', 'accelerate==1.16.0', 'datasets>=4,<5', 'num2words==0.5.14'];
    const loadFiles = await Promise.all((phi ? compatibilityFiles : []).map(async (file) => {
      const source = await readFile(new URL(`../../../${file}`, import.meta.url));
      return `(work / "${file}").write_bytes(base64.b64decode("${source.toString('base64')}"))`;
    }));
    const source = await readFile(workerSource);
    const bootstrap = [
      'import base64, subprocess, sys',
      'from pathlib import Path',
      `subprocess.run([sys.executable, "-m", "pip", "install", "-q", *${JSON.stringify(dependencies)}], check=True)`,
      'work = Path("/kaggle/working")',
      ...(phi ? ['(work / "worker/model_adapters").mkdir(parents=True, exist_ok=True)', ...loadFiles] : []),
      `(work / "hub_benchmark.py").write_bytes(base64.b64decode("${Buffer.from(source).toString('base64')}"))`,
      `(work / "request.json").write_bytes(base64.b64decode("${specBytes.toString('base64')}"))`,
      `subprocess.run([sys.executable, str(work / "hub_benchmark.py"), str(work / "request.json"), str(work / "${outputName}")], check=True)`,
    ].join('\n');
    return {
      cells: [{ cell_type: 'code', execution_count: null, id: 'benchmark', metadata: {}, outputs: [], source: bootstrap }],
      metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' } }, nbformat: 4, nbformat_minor: 5,
    };
  }

  async function remote(job, specBytes, directory, setPhase, setRemote, signal) {
    const slug = `vlm-${job.run_id.slice(4)}`;
    const notebook = job.kaggle_run?.notebook ?? `${owner}/${slug}`;
    let version = job.kaggle_run?.version;
    if (!job.kaggle_run) {
      await setPhase('kaggle_submitting');
      await writeJson(join(directory, 'benchmark.ipynb'), await buildHubNotebookObject(job, specBytes));
      await writeJson(join(directory, 'kernel-metadata.json'), {
        id: notebook, title: slug, code_file: 'benchmark.ipynb', language: 'python',
        kernel_type: 'notebook', is_private: true, enable_gpu: true, enable_internet: true,
      });
      // Persist the unique identity before push so a restart never submits a second version.
      await setRemote({ notebook, version: null });
      let pushed;
      try {
        pushed = await command(['push', '-p', directory, '--accelerator', 'NvidiaTeslaT4']);
      } catch {
        // A timed-out push may already exist on Kaggle. Poll the only expected version.
      }
      version = Number(pushed?.stdout.match(/Kernel version (\d+) successfully pushed/i)?.[1]) || 1;
      await setRemote({ notebook, version });
    }
    const pinned = `${notebook}/${version ?? 1}`;
    let phase = 'kaggle_waiting_status';
    await setPhase(phase);
    const deadline = Date.now() + inferenceTimeout;
    let failures = 0;
    while (Date.now() < deadline) {
      signal?.throwIfAborted();
      let status;
      try {
        const reply = await command(['status', pinned]);
        status = reply.stdout.match(/has status "([^"]+)"/i)?.[1].toUpperCase().split('.').at(-1);
        if (!status) throw new Error('Unrecognized Kaggle status');
        failures = 0;
      } catch {
        failures += 1;
        if (failures >= 5) throw new Error('Không đọc được trạng thái Kaggle. Kiểm tra tài khoản, quyền GPU hoặc kết nối.');
      }
      const nextPhase = ['QUEUED', 'PENDING'].includes(status) ? 'kaggle_queued'
        : ['RUNNING', 'IN_PROGRESS'].includes(status) ? 'kaggle_running' : phase;
      if (nextPhase !== phase) {
        await setPhase(nextPhase);
        phase = nextPhase;
      }
      if (['ERROR', 'FAILED', 'CANCELLED', 'CANCELED'].includes(status)) {
        throw new Error('Notebook Kaggle thất bại. Xem log trên Kaggle để kiểm tra GPU, Internet và dữ liệu.');
      }
      if (['COMPLETE', 'COMPLETED', 'SUCCEEDED'].includes(status)) {
        await setPhase('kaggle_downloading');
        for (let attempt = 1; attempt <= 3; attempt += 1) {
          try {
            await command(
              ['output', pinned, '-p', directory, '--file-pattern', '^(benchmark-result\\.json|hf-[0-9]{4,8}\\.png)$', '-q'],
              Math.max(inferenceTimeout, 90_000),
            );
            await stat(join(directory, outputName));
            return;
          } catch {
            if (attempt === 3) throw new Error('Kaggle đã chạy xong nhưng chưa tải được tệp kết quả.');
            await sleep(pollMs, undefined, { signal });
          }
        }
      }
      await sleep(pollMs, undefined, { signal });
    }
    throw new Error('Hết thời gian đợi Kaggle. Job trên Kaggle có thể vẫn đang chạy.');
  }

  return {
    kaggleConfigured,
    async run(job, setPhase, setRemote, signal, extraEnv = null) {
      const spec = job.runner_config;
      const specBytes = Buffer.from(JSON.stringify(spec));
      const directory = await mkdtemp(join(tmpdir(), 'vlm-hub-'));
      const runDir = join(root, job.run_id);
      try {
        await mkdir(runDir, { recursive: true });
        const specPath = join(runDir, 'hub-request.json');
        const final = join(runDir, 'run-bundle.json');
        try {
          const saved = JSON.parse(await readFile(final, 'utf8'));
          const receipt = JSON.parse(await readFile(join(runDir, 'hub-runtime.json'), 'utf8'));
          if (saved.run_id !== job.run_id || receipt.spec_sha256 !== sha(specBytes)) {
            throw new Error('Kết quả đã lưu không khớp cấu hình của lượt chạy.');
          }
          return validateBundle(saved);
        } catch (error) {
          if (error.code !== 'ENOENT') throw error;
        }
        await writeFile(specPath, specBytes, { mode: 0o600 });
        if (spec.execution === 'kaggle_api') {
          const notebookObj = await buildHubNotebookObject(job, specBytes);
          await runHubNotebookOnKaggleRest({
            job,
            notebookObj,
            directory,
            outputName,
            gpuType: spec.cloud_config?.gpu || 'NvidiaTeslaT4',
            username: extraEnv?.VLM_KAGGLE_USERNAME || spec.cloud_config?.kaggle_username || '',
            key: extraEnv?.VLM_KAGGLE_KEY || '',
            env,
            setPhase,
            setRemote,
            signal,
            fetchImpl,
            pollMs,
            timeoutMs: inferenceTimeout,
          });
        } else if (spec.execution === 'kaggle') await remote(job, specBytes, directory, setPhase, setRemote, signal);
        else {
          const isRemoteExec = ['api', 'cloud', 'colab', 'kaggle_live'].includes(spec.execution);
          const phaseName = spec.execution === 'api'
            ? 'api_inference'
            : ['cloud', 'colab', 'kaggle_live'].includes(spec.execution)
              ? 'cloud_inference'
              : 'inference';
          await setPhase(phaseName);
          const progressFile = join(runDir, 'hub-progress.json');
          const checkpointFile = join(runDir, 'hub-checkpoint.json');
          try {
            const executable = spec.execution === 'local' && spec.model.adapter === 'phi4'
              ? env.VLM_PHI4_PYTHON : python;
            const mergedExtraEnv = {
              ...(extraEnv && Object.keys(extraEnv).length ? extraEnv : {}),
              VLM_HUB_PROGRESS_FILE: progressFile,
              VLM_HUB_CHECKPOINT_FILE: checkpointFile,
            };
            const invokeOpts = {
              timeout: isRemoteExec ? Math.max(inferenceTimeout, 4 * 60 * 60 * 1000) : inferenceTimeout,
              extraEnv: mergedExtraEnv,
              ...(signal ? { signal } : {}),
            };
            await invoke(executable, ['-m', 'worker.hub_benchmark', specPath, join(directory, outputName)], invokeOpts);
          } catch (error) {
            if (signal?.aborted) throw error;
            const detail = String(error?.stderr || '').trim().split(/\r?\n/).filter(Boolean).at(-1) || '';
            console.error('Hub worker failed', job.job_id, error.code, detail.slice(0, 200));
            const authHint = /401|403|Token/i.test(detail) ? ` (${detail.slice(0, 140)})` : '';
            throw new Error(
              spec.execution === 'api'
                ? `Chạy suy luận bằng Mô hình API thất bại. Kiểm tra lại API key, Model ID và Base URL.${authHint}`
                : ['cloud', 'colab', 'kaggle_live'].includes(spec.execution)
                  ? `Chạy suy luận trên GPU Cloud (Colab/Kaggle) thất bại. Kiểm tra lại URL tunnel, Token và Notebook.${authHint}`
                  : 'Worker Local thất bại. Kiểm tra môi trường Python, khả năng nạp model và bộ nhớ.',
            );
          }
        }
        const resultFile = join(directory, outputName);
        if ((await stat(resultFile)).size > 16 * 1024 * 1024) throw new Error('Tệp kết quả vượt quá kích thước cho phép.');
        const result = JSON.parse(await readFile(resultFile, 'utf8'));
        let bundle = buildHubBundle(spec, specBytes, result);
        const images = bundle.samples.filter((sample) => sample.image_ref);
        if (images.length) {
          await mkdir(join(runDir, 'hub-images'), { recursive: true });
          for (const sample of images) {
            const bytes = await readPng(join(directory, `${sample.sample_id}.png`), sample.metadata.image_sha256);
            await writeFile(join(runDir, sample.image_ref), bytes, { mode: 0o600 });
          }
        }
        if (['pope', 'hallusionbench'].includes(spec.protocol)) {
          const scoreInput = join(directory, 'score-input.json');
          const scored = join(directory, 'scored.json');
          await writeJson(scoreInput, bundle);
          await invoke(python, ['-m', 'worker.hub_score', scoreInput, scored, spec.protocol], { timeout: 60_000 });
          bundle = validateBundle(JSON.parse(await readFile(scored, 'utf8')));
        }
        await writeJson(join(runDir, 'hub-runtime.json'), { ...result.runtime, spec_sha256: result.spec_sha256 });
        // Stage next to the destination so rename also works across drive configurations.
        const adjacent = join(runDir, `bundle-${randomUUID()}.tmp`);
        await writeJson(adjacent, bundle);
        try {
          await rename(adjacent, final);
        } finally {
          await rm(adjacent, { force: true });
        }
        await rm(join(runDir, 'hub-progress.json'), { force: true }).catch(() => {});
        await rm(join(runDir, 'hub-checkpoint.json'), { force: true }).catch(() => {});
        return bundle;
      } finally {
        await rm(directory, { recursive: true, force: true });
      }
    },
  };
}
