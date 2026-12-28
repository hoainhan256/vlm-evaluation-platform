import { checkReferences } from './protocol-detect.js';
import { isHallusionBench, isMMHal, runPlan } from '../../../shared/tasks.mjs';
import { createHash, randomUUID } from 'node:crypto';
import { mkdtemp, readFile, rename, rm, stat, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const digest = (data) => createHash('sha256').update(data).digest('hex');
const imageTypes = new Set(['image/jpeg', 'image/png', 'image/webp']);
const MMHAL_SIDECARS = {
  'tri-jury': 'd04-mmhal-tri-jury-v1.json',
  'tri-jury-api': 'd04-mmhal-tri-jury-api-v1.json',
};
export const HALLUSION_SIDECARS = {
  single_sample: 'd04-hallusion-detect-single-v1.json',
  paired_audit: 'd04-hallusion-detect-paired-v1.json',
};
export const normalizeMMHalBackend = (backend) => (Object.hasOwn(MMHAL_SIDECARS, backend) ? backend : 'tri-jury');
export const normalizeHallusionBackend = (backend) => (
  Object.hasOwn(HALLUSION_SIDECARS, backend) ? backend : 'single_sample'
);
export const isHubSample = (sample) => Boolean(sample.metadata?.hub_protocol);
export const eligibleSample = (sample, run) =>
  runPlan(run, sample).mode !== 'visual' || Boolean(sample.image_ref);
export const canDetect = (run) => run?.source === 'worker' && run.samples.some((s) => eligibleSample(s, run));

// A paired finding can depend on a response outside the selected batch.
function contextHash(run) {
  if (isHallusionBench(run)) {
    return digest(JSON.stringify(run.samples.map((s) => [s.sample_id, s.status, s.response, s.metadata])));
  }
  return run.samples.some((sample) => sample.metadata.pair_key)
    ? digest(JSON.stringify(run.samples.map((s) => [s.sample_id, s.status, s.reference, s.response, s.metadata])))
    : null;
}

function sampleSignature(run, sample, context, configKey = null) {
  const fields = isHallusionBench(run)
    ? [
      run.model, run.dataset, sample.sample_id, sample.status,
      sample.question, sample.response, sample.image_ref,
      sample.metadata, context,
    ]
    : [
      run.model, run.dataset, sample.sample_id, sample.status,
      sample.question, sample.response, sample.reference, sample.image_ref,
      sample.metadata, context,
    ];
  if (configKey) fields.push(configKey);
  return digest(JSON.stringify(fields));
}

function apiConfigKey(options = {}) {
  const backend = normalizeMMHalBackend(options.backend);
  if (backend !== 'tri-jury-api') return null;
  return [
    options.api_provider || 'gemini',
    (options.api_base_url || '').trim(),
    (options.api_model || '').trim(),
    options.api_vision_mode || 'api_vision',
  ];
}

export function createPilotDetector({ root, invoke }) {
  const sidecar = (run, backend = 'tri-jury') => join(
    root,
    run.run_id,
    isMMHal(run)
      ? MMHAL_SIDECARS[normalizeMMHalBackend(backend)]
      : isHallusionBench(run)
        ? HALLUSION_SIDECARS[normalizeHallusionBackend(backend)]
        : 'd04-tasks-v1.json',
  );
  function argsFor(runId, bundle = join(root, runId, 'run-bundle.json'), hub = false) {
    return ['-m', 'worker.detect_mmhal', '--bundle', bundle,
      ...(hub ? ['--hub-images', join(root, runId, 'hub-images')] : ['--meta', join(root, runId, 'meta.json')])];
  }
  function hallusionArgsFor(runId, bundle = join(root, runId, 'run-bundle.json')) {
    return ['-m', 'worker.detect_hallusion', '--bundle', bundle, '--run-dir', join(root, runId)];
  }

  async function readSidecar(run, path, configKey = null) {
    try {
      const saved = JSON.parse(await readFile(path, 'utf8'));
      const context = contextHash(run);
      const byId = new Map(run.samples.map((sample) => [sample.sample_id, sample]));
      const sigKey = configKey ?? saved.config_key ?? null;
      const rows = saved.rows.filter((row) => {
        const sample = byId.get(row.sample_id);
        return sample && row.input_signature === sampleSignature(run, sample, context, sigKey);
      });
      return { ...saved, rows };
    } catch (error) {
      if (error.code === 'ENOENT') return null;
      throw error;
    }
  }

  async function read(run, options = {}) {
    if (!canDetect(run)) return null;
    const backend = typeof options === 'string' ? options : options?.backend;
    const cfgKey = typeof options === 'object' && options && isMMHal(run) ? apiConfigKey(options) : null;
    if ((!isMMHal(run) && !isHallusionBench(run)) || backend) {
      return readSidecar(run, sidecar(run, backend), cfgKey);
    }
    const sidecarMap = isMMHal(run) ? MMHAL_SIDECARS : HALLUSION_SIDECARS;
    // When no specific backend is requested (e.g. decorate), pick the most recently updated sidecar.
    let best = null;
    let bestTime = -1;
    for (const id of Object.keys(sidecarMap)) {
      const path = sidecar(run, id);
      try {
        const info = await stat(path);
        if (info.mtimeMs > bestTime) {
          const parsed = await readSidecar(run, path);
          if (parsed) {
            best = parsed;
            bestTime = info.mtimeMs;
          }
        }
      } catch (error) {
        if (error.code !== 'ENOENT') throw error;
      }
    }
    return best;
  }

  async function decorate(run) {
    const saved = await read(run);
    if (!saved) return run;
    const byId = new Map(saved.rows.map((row) => [row.sample_id, row]));
    const auditKey = isHallusionBench(run) ? 'hallusion_audit' : 'mmhal_audit';
    return {
      ...run,
      samples: run.samples.map((sample) => byId.has(sample.sample_id) ? {
        ...sample,
        ...(byId.get(sample.sample_id).audit ? {
          metadata: { ...sample.metadata, [auditKey]: byId.get(sample.sample_id).audit },
        } : {}),
        findings: [
          ...sample.findings.filter((item) => !byId.get(sample.sample_id).findings.some((finding) => finding.detector_id === item.detector_id)),
          ...byId.get(sample.sample_id).findings,
        ],
      } : sample),
    };
  }

  async function execute(raw, sampleIds, options = {}) {
    const run = raw.run;
    const hallusion = isHallusionBench(run);
    const backend = hallusion ? normalizeHallusionBackend(options?.backend) : normalizeMMHalBackend(options?.backend);
    const cfgKey = isMMHal(run) ? apiConfigKey(options) : null;
    const directory = await mkdtemp(join(tmpdir(), 'vlm-detect-'));
    const temporary = join(root, run.run_id, `.d04-detection-${randomUUID()}.tmp`);
    try {
      const wanted = new Set(sampleIds);
      const plans = new Map(run.samples.filter((s) => wanted.has(s.sample_id)).map((s) => [s.sample_id, runPlan(run, s)]));
      let result;
      if (hallusion) {
        const selection = join(directory, 'samples.json');
        const bundle = join(directory, 'bundle.json');
        await writeFile(selection, JSON.stringify(sampleIds));
        await writeFile(bundle, raw.bytes);
        const checked = JSON.parse(await invoke(
          [...hallusionArgsFor(run.run_id, bundle), '--backend', backend, '--selection', selection],
          { maxBuffer: 16 * 1024 * 1024 },
        ));
        result = {
          detector_id: checked.detector_id,
          model_id: checked.model_id ?? null,
          model_revision: checked.model_revision ?? null,
          hallusion_backend: backend,
          run_summary: checked.run_summary ?? null,
          rows: checked.rows ?? [],
          missing_inference_sample_ids: checked.missing_inference_sample_ids ?? [],
        };
      } else {
        const visual = sampleIds.filter((id) => plans.get(id).mode === 'visual');
        result = checkReferences(run, sampleIds.filter((id) => plans.get(id).mode !== 'visual'));
        if (visual.length) {
          const selection = join(directory, 'samples.json');
          const tasks = join(directory, 'tasks.json');
          const bundle = join(directory, 'bundle.json');
          await writeFile(selection, JSON.stringify(visual));
          await writeFile(tasks, JSON.stringify(Object.fromEntries(visual.map((id) => [id, plans.get(id).tasks]))));
          await writeFile(bundle, raw.bytes);
          const extraArgs = [];
          const invokeOpts = { maxBuffer: 4 * 1024 * 1024 };
          if (isMMHal(run)) {
            if (backend !== 'tri-jury') extraArgs.push('--mmhal-backend', backend);
            if (backend === 'tri-jury-api') {
              if (options.api_provider) extraArgs.push('--api-provider', options.api_provider);
              if (options.api_base_url) extraArgs.push('--api-base-url', options.api_base_url);
              if (options.api_model) extraArgs.push('--api-model', options.api_model);
              if (options.api_vision_mode) extraArgs.push('--api-vision-mode', options.api_vision_mode);
              if (options.api_key) invokeOpts.extraEnv = { MMHAL_API_KEY: options.api_key };
            }
          }
          const checked = JSON.parse(await invoke(
            [...argsFor(run.run_id, bundle, run.samples.some(isHubSample)), ...extraArgs, '--tasks', tasks, '--selection', selection],
            invokeOpts,
          ));
          if (isMMHal(run)) result.detector_id = checked.detector_id;
          result.model_id = checked.model_id;
          result.model_revision = checked.model_revision;
          result.rows.push(...checked.rows);
          result.missing_inference_sample_ids.push(...checked.missing_inference_sample_ids);
        }
      }
      const returned = [...result.rows.map((row) => row.sample_id), ...result.missing_inference_sample_ids];
      if (returned.length !== wanted.size || new Set(returned).size !== wanted.size ||
          returned.some((id) => !wanted.has(id))) throw new Error('Detector returned unexpected samples');
      for (const row of result.rows) {
        row.plan = plans.get(row.sample_id);
        if (row.plan.mode === 'visual' || row.plan.mode === 'hallusion') {
          row.model_id = result.model_id;
          row.model_revision = result.model_revision;
        }
      }
      const current = await readFile(join(root, run.run_id, 'run-bundle.json'));
      if (digest(current) !== raw.fingerprint) throw new Error('Inference output changed during detection');
      const context = contextHash(run);
      const byId = new Map(run.samples.map((sample) => [sample.sample_id, sample]));
      const previous = await read(run, (isMMHal(run) || hallusion) ? { ...options, backend } : undefined);
      result.model_id ??= previous?.model_id ?? null;
      result.model_revision ??= previous?.model_revision ?? null;
      const rows = new Map((previous?.rows ?? []).map((row) => [row.sample_id, row]));
      for (const row of result.rows) {
        rows.set(row.sample_id, { ...row, input_signature: sampleSignature(run, byId.get(row.sample_id), context, cfgKey) });
      }
      const { rows: processed, ...meta } = result;
      const payload = {
        ...meta,
        ...(isMMHal(run) ? { mmhal_backend: backend } : {}),
        ...(hallusion ? { hallusion_backend: backend } : {}),
        ...(cfgKey ? { config_key: cfgKey } : {}),
        rows: [...rows.values()],
      };
      await writeFile(temporary, JSON.stringify(payload), { mode: 0o600 });
      await rename(temporary, sidecar(run, backend));
      return {
        processed_sample_ids: processed.filter((row) => !row.error).map((row) => row.sample_id),
        missing_inference_sample_ids: result.missing_inference_sample_ids,
        technical_error_count: processed.filter((row) => row.error).length,
      };
    } finally {
      await rm(temporary, { force: true });
      await rm(directory, { recursive: true, force: true });
    }
  }

  async function image(runId, sampleId, run = null) {
    try {
      const useHallusion = Boolean((run && isHallusionBench(run)) || runId.startsWith('hb-web-'));
      const cmdArgs = useHallusion ? hallusionArgsFor(runId) : argsFor(runId);
      const { content_type, data } = JSON.parse(await invoke(
        [...cmdArgs, `--image=${sampleId}`],
        { timeout: 15000, maxBuffer: 18 * 1024 * 1024 },
      ));
      return imageTypes.has(content_type) ? { content_type, bytes: Buffer.from(data, 'base64') } : null;
    } catch (error) {
      if (error.code === 3) return null;
      throw error;
    }
  }

  return { read, decorate, execute, image };
}
