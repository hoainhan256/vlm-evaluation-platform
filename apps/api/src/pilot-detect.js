import { checkReferences } from './protocol-detect.js';
import {
  deriveBackendFromSlots,
  isHallusionBench,
  isKnownMMHalId,
  isMMHal,
  normalizeCloudPlatform,
  normalizeExecutionMode,
  normalizeKaggleGpu,
  normalizeSlotModes,
  runPlan,
  slotModesUse,
} from '../../../shared/tasks.mjs';
import { createHash, randomUUID } from 'node:crypto';
import { mkdtemp, readFile, rename, rm, stat, writeFile } from 'node:fs/promises';
import { setTimeout as delay } from 'node:timers/promises';

async function renameAtomic(source, target) {
  for (let attempt = 0; attempt < 6; attempt += 1) {
    try {
      await rename(source, target);
      return;
    } catch (error) {
      if ((error.code === 'EPERM' || error.code === 'EBUSY') && attempt < 5) {
        await delay(15 * (attempt + 1));
        continue;
      }
      throw error;
    }
  }
}
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const digest = (data) => createHash('sha256').update(data).digest('hex');
const imageTypes = new Set(['image/jpeg', 'image/png', 'image/webp']);
const MMHAL_SIDECARS = {
  'tri-jury': 'd04-mmhal-tri-jury-v1.json',
  'tri-jury-api': 'd04-mmhal-tri-jury-api-v1.json',
  'tri-jury-cloud': 'd04-mmhal-tri-jury-cloud-v1.json',
};
export const normalizeMMHalBackend = (backend, slotModes = null) => {
  if (slotModes && typeof slotModes === 'object') {
    return deriveBackendFromSlots(slotModes);
  }
  return Object.hasOwn(MMHAL_SIDECARS, backend) ? backend : 'tri-jury';
};
export const HALLUSION_SIDECARS = {
  single_sample: 'd04-hallusion-detect-single-v1.json',
  paired_audit: 'd04-hallusion-detect-paired-v1.json',
};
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

function detectConfigKey(options = {}, isMmhalRun = true) {
  if (!isMmhalRun) {
    const vmode = normalizeExecutionMode(options.visual_mode, 'local');
    if (vmode === 'local') return null;
    if (vmode === 'cloud') {
      const plat = normalizeCloudPlatform(options.cloud_platform, 'kaggle_api');
      return [
        'visual', 'cloud', plat,
        plat === 'kaggle_api' ? normalizeKaggleGpu(options.cloud_gpu) : (options.cloud_url || '').trim(),
      ];
    }
    return [
      'visual',
      'api',
      options.api_provider || 'gemini',
      (options.api_base_url || '').trim(),
      (options.api_model || '').trim(),
      options.api_vision_mode || 'api_vision',
    ];
  }
  const hasExplicitSlots = Boolean(options.slot_modes && typeof options.slot_modes === 'object');
  const slots = normalizeSlotModes(options.slot_modes, options.backend || 'tri-jury');
  const backend = normalizeMMHalBackend(options.backend, hasExplicitSlots ? slots : null);
  const usesApi = slotModesUse(slots, 'api');
  const usesCloud = slotModesUse(slots, 'cloud');
  const isDefaultLocalApi = slots.v10 === 'local' && slots.internvl === 'local' && slots.gemma4 === 'api';
  const hasSlotApiOverrides = Boolean(
    options.slot_api_models && Object.values(options.slot_api_models).some((v) => String(v || '').trim()),
  );

  // Preserve exact legacy config_key format for standard local/local/api so existing sidecars stay 100% compatible!
  if (backend === 'tri-jury-api' && isDefaultLocalApi && !hasSlotApiOverrides) {
    if (!options.api_provider && !options.api_base_url && !options.api_model && !options.api_vision_mode) {
      return null;
    }
    return [
      options.api_provider || 'gemini',
      (options.api_base_url || '').trim(),
      (options.api_model || '').trim(),
      options.api_vision_mode || 'api_vision',
    ];
  }
  if (!usesApi && !usesCloud) return null;
  const cloudPlat = usesCloud ? normalizeCloudPlatform(options.cloud_platform, 'kaggle_api') : null;
  return [
    slots.v10,
    slots.internvl,
    slots.gemma4,
    ...(usesCloud ? [
      cloudPlat,
      cloudPlat === 'kaggle_api' ? normalizeKaggleGpu(options.cloud_gpu) : (options.cloud_url || '').trim(),
    ] : []),
    ...(usesApi ? [
      options.api_provider || 'gemini',
      (options.api_base_url || '').trim(),
      (options.api_model || '').trim(),
      options.api_vision_mode || 'api_vision',
      ...(hasSlotApiOverrides ? [
        (options.slot_api_models?.v10 || '').trim(),
        (options.slot_api_models?.internvl || '').trim(),
        (options.slot_api_models?.gemma4 || '').trim(),
      ] : []),
    ] : []),
  ];
}

function detectRowError(row) {
  if (row?.error) return row.error;
  const audit = row?.audit;
  const jury = audit?.jury;
  if (!jury) return null;
  if (jury.route === 'tie_break_error' || jury.route === 'stage1_error' || audit.outcome === 'error') {
    return audit.errors?.[0] || 'Giám khảo phân xử gặp lỗi kỹ thuật.';
  }
  if (
    jury.tiebreaker_invoked
    && !jury.final_flag
    && Array.isArray(audit.errors)
    && audit.errors.some((msg) => /^gemma4:/i.test(String(msg)))
  ) {
    return audit.errors.find((msg) => /^gemma4:/i.test(String(msg))) || audit.errors[0];
  }
  return null;
}

function isStage1AgreedRow(row) {
  const jury = row?.audit?.jury;
  return Boolean(jury && jury.tiebreaker_invoked === false && !detectRowError(row));
}

function isReusableStage1Disagreement(row) {
  const audit = row?.audit;
  const votes = audit?.jury?.votes;
  if (!votes || typeof votes.v10 !== 'boolean' || typeof votes.internvl !== 'boolean') return false;
  if (votes.v10 === votes.internvl) return false;
  const errs = audit.errors ?? [];
  return !errs.some((msg) => /^(v10|internvl):/i.test(String(msg)));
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
      const savedKey = saved.config_key ?? null;
      const rows = [];
      for (const row of saved.rows) {
        const sample = byId.get(row.sample_id);
        if (!sample) continue;
        const exactMatch = row.input_signature === sampleSignature(run, sample, context, sigKey);
        const stage1AgreedMatch = !exactMatch
          && Boolean(savedKey)
          && row.input_signature === sampleSignature(run, sample, context, savedKey)
          && isStage1AgreedRow(row);
        const stage1DisagreeMatch = !exactMatch
          && !stage1AgreedMatch
          && Boolean(savedKey)
          && row.input_signature === sampleSignature(run, sample, context, savedKey)
          && isReusableStage1Disagreement(row);
        if (!exactMatch && !stage1AgreedMatch && !stage1DisagreeMatch) continue;
        const effectiveError = detectRowError(row)
          || (stage1DisagreeMatch
            ? 'Model API đã đổi — cần chạy lại giám khảo phân xử Slot 3 (tái sử dụng vòng 1).'
            : null);
        rows.push(effectiveError && !row.error ? { ...row, error: effectiveError } : row);
      }
      return { ...saved, rows };
    } catch (error) {
      if (error.code === 'ENOENT') return null;
      throw error;
    }
  }

  async function listSidecars(run) {
    if (!canDetect(run)) return [];
    const mmhal = isMMHal(run);
    const hallusion = isHallusionBench(run);
    if (!mmhal && !hallusion) return [];
    const sidecarMap = mmhal ? MMHAL_SIDECARS : HALLUSION_SIDECARS;
    const labelsByBackend = mmhal
      ? {
        'tri-jury-api': 'Tri-Jury v1 · Mô hình API',
        'tri-jury-cloud': 'Tri-Jury v1 · GPU Cloud',
        'tri-jury': 'Tri-Jury v1 · GPU cục bộ',
      }
      : {
        single_sample: 'HallusionBench · Xác suất đơn lẻ',
        paired_audit: 'HallusionBench · Kiểm toán cặp ảnh',
      };
    const totalOutputs = run.samples.filter((s) => s.status === 'completed' && s.response?.trim() && eligibleSample(s, run)).length;
    const found = [];
    for (const id of Object.keys(sidecarMap)) {
      const path = sidecar(run, id);
      try {
        const info = await stat(path);
        const parsed = await readSidecar(run, path);
        if (!parsed) continue;
        const validCount = (parsed.rows ?? []).filter((r) => !r.error).length;
        found.push({
          backend: id,
          detector_id: parsed.detector_id ?? null,
          label: labelsByBackend[id] ?? id,
          model_id: parsed.model_id ?? null,
          detected_count: validCount,
          total_count: totalOutputs,
          updated_at: new Date(info.mtimeMs).toISOString(),
          mtime_ms: info.mtimeMs,
        });
      } catch (error) {
        if (error.code !== 'ENOENT') throw error;
      }
    }
    return found.sort((a, b) => (b.detected_count - a.detected_count) || (b.mtime_ms - a.mtime_ms));
  }

  async function read(run, options = {}) {
    if (!canDetect(run)) return null;
    const mmhal = isMMHal(run);
    const hallusion = isHallusionBench(run);
    const isObj = typeof options === 'object' && options !== null;
    const slotModes = mmhal && isObj && options.slot_modes ? options.slot_modes : null;
    const rawBackend = typeof options === 'string' ? options : (isObj ? options.backend : null);
    const backend = mmhal
      ? (rawBackend || slotModes ? normalizeMMHalBackend(rawBackend, slotModes) : null)
      : hallusion
        ? (rawBackend ? normalizeHallusionBackend(rawBackend) : null)
        : null;
    const cfgKey = isObj && !hallusion ? detectConfigKey(options, mmhal) : null;
    if ((!mmhal && !hallusion) || backend) {
      return readSidecar(run, sidecar(run, backend ?? (hallusion ? 'single_sample' : 'tri-jury')), cfgKey);
    }
    const sidecarMap = mmhal ? MMHAL_SIDECARS : HALLUSION_SIDECARS;
    // Pick the sidecar with the highest valid sample count (breaking ties by most recently updated)
    // so a small test batch on another backend never hides a full completed detection run.
    let best = null;
    let bestCount = -1;
    let bestTime = -1;
    for (const id of Object.keys(sidecarMap)) {
      const path = sidecar(run, id);
      try {
        const info = await stat(path);
        const parsed = await readSidecar(run, path);
        if (parsed) {
          const validCount = (parsed.rows ?? []).filter((row) => !row.error).length;
          if (validCount > bestCount || (validCount === bestCount && info.mtimeMs > bestTime)) {
            best = parsed;
            bestCount = validCount;
            bestTime = info.mtimeMs;
          }
        }
      } catch (error) {
        if (error.code !== 'ENOENT') throw error;
      }
    }
    return best;
  }

  async function decorate(run, preferredBackend = null) {
    const saved = await read(run, preferredBackend || undefined);
    if (!saved) return run;
    const byId = new Map(saved.rows.map((row) => [row.sample_id, row]));
    const auditKey = isHallusionBench(run) ? 'hallusion_audit' : 'mmhal_audit';
    return {
      ...run,
      samples: run.samples.map((sample) => {
        if (!byId.has(sample.sample_id)) return sample;
        const row = byId.get(sample.sample_id);
        const rowFindings = row.error
          ? []
          : (row.findings ?? []).map(({ detector_id, claim, verdict, evidence }) => ({
            detector_id, claim, verdict, evidence,
          }));
        return {
          ...sample,
          ...(row.audit ? {
            metadata: { ...sample.metadata, [auditKey]: row.audit },
          } : {}),
          findings: [
            ...sample.findings.filter((item) => !rowFindings.some((finding) => finding.detector_id === item.detector_id)),
            ...rowFindings,
          ],
        };
      }),
    };
  }

  async function execute(raw, sampleIds, options = {}) {
    const run = raw.run;
    const mmhalRun = isMMHal(run);
    const hallusion = isHallusionBench(run);
    const hasSlots = Boolean(mmhalRun && options?.slot_modes && typeof options.slot_modes === 'object');
    const slotModes = mmhalRun ? normalizeSlotModes(options?.slot_modes, options?.backend || 'tri-jury') : null;
    const backend = hallusion
      ? normalizeHallusionBackend(options?.backend)
      : mmhalRun
        ? normalizeMMHalBackend(options?.backend, hasSlots ? slotModes : null)
        : 'tasks';
    const visualMode = (mmhalRun || hallusion) ? 'local' : normalizeExecutionMode(options?.visual_mode, 'local');
    const cfgKey = hallusion ? null : detectConfigKey(options, mmhalRun);
    const signal = options?.signal;
    if (signal?.aborted) {
      const err = new Error('Operation aborted');
      err.name = 'AbortError';
      throw err;
    }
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
          { maxBuffer: 16 * 1024 * 1024, ...(signal ? { signal } : {}) },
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
          const extraEnv = {};
          const invokeOpts = { maxBuffer: 4 * 1024 * 1024, ...(signal ? { signal } : {}) };
          if (mmhalRun) {
            if (!isKnownMMHalId(run)) extraArgs.push('--tri-jury');
            if (backend !== 'tri-jury') extraArgs.push('--mmhal-backend', backend);
            if (hasSlots) {
              extraArgs.push('--slot1-mode', slotModes.v10, '--slot2-mode', slotModes.internvl, '--slot3-mode', slotModes.gemma4);
            }
            const usesApi = slotModesUse(slotModes, 'api');
            const usesCloud = slotModesUse(slotModes, 'cloud');
            if (usesApi) {
              if (options.api_provider) extraArgs.push('--api-provider', options.api_provider);
              if (options.api_base_url) extraArgs.push('--api-base-url', options.api_base_url);
              if (options.api_model) extraArgs.push('--api-model', options.api_model);
              if (options.api_vision_mode) extraArgs.push('--api-vision-mode', options.api_vision_mode);
              if (options.slot_api_models?.v10) extraArgs.push('--slot1-api-model', options.slot_api_models.v10);
              if (options.slot_api_models?.internvl) extraArgs.push('--slot2-api-model', options.slot_api_models.internvl);
              if (options.slot_api_models?.gemma4) extraArgs.push('--slot3-api-model', options.slot_api_models.gemma4);
              if (options.api_key) extraEnv.MMHAL_API_KEY = options.api_key;
            }
            if (usesCloud) {
              const plat = normalizeCloudPlatform(options.cloud_platform, 'kaggle_api');
              extraArgs.push('--cloud-platform', plat);
              if (options.cloud_gpu) extraArgs.push('--cloud-gpu', normalizeKaggleGpu(options.cloud_gpu));
              if (options.cloud_url) extraArgs.push('--cloud-url', options.cloud_url);
              if (options.cloud_token) extraEnv.VLM_CLOUD_GPU_TOKEN = options.cloud_token;
              if (options.kaggle_username) extraEnv.VLM_KAGGLE_USERNAME = options.kaggle_username;
              if (options.kaggle_key) extraEnv.VLM_KAGGLE_KEY = options.kaggle_key;
              if (options.cloud_status_file) extraEnv.VLM_KAGGLE_STATUS_FILE = options.cloud_status_file;
              if (plat === 'kaggle_api') invokeOpts.timeout = 3 * 60 * 60 * 1000;
            }
            if (slotModes.v10 === 'local' && slotModes.internvl === 'local' && slotModes.gemma4 !== 'local') {
              const existingPath = sidecar(run, backend);
              try {
                const existingRaw = JSON.parse(await readFile(existingPath, 'utf8'));
                const visualSet = new Set(visual);
                const hasReusable = (existingRaw.rows ?? []).some(
                  (row) => visualSet.has(row.sample_id) && isReusableStage1Disagreement(row),
                );
                if (hasReusable) extraArgs.push('--prior-sidecar', existingPath);
              } catch (error) {
                if (error.code !== 'ENOENT') throw error;
              }
            }
          } else if (visualMode !== 'local') {
            extraArgs.push('--visual-mode', visualMode);
            if (visualMode === 'cloud') {
              const plat = normalizeCloudPlatform(options.cloud_platform, 'kaggle_api');
              extraArgs.push('--cloud-platform', plat);
              if (options.cloud_gpu) extraArgs.push('--cloud-gpu', normalizeKaggleGpu(options.cloud_gpu));
              if (options.cloud_url) extraArgs.push('--cloud-url', options.cloud_url);
              if (options.cloud_token) extraEnv.VLM_CLOUD_GPU_TOKEN = options.cloud_token;
              if (options.kaggle_username) extraEnv.VLM_KAGGLE_USERNAME = options.kaggle_username;
              if (options.kaggle_key) extraEnv.VLM_KAGGLE_KEY = options.kaggle_key;
              if (options.cloud_status_file) extraEnv.VLM_KAGGLE_STATUS_FILE = options.cloud_status_file;
              if (plat === 'kaggle_api') invokeOpts.timeout = 3 * 60 * 60 * 1000;
            } else if (visualMode === 'api') {
              if (options.api_provider) extraArgs.push('--api-provider', options.api_provider);
              if (options.api_base_url) extraArgs.push('--api-base-url', options.api_base_url);
              if (options.api_model) extraArgs.push('--api-model', options.api_model);
              if (options.api_vision_mode) extraArgs.push('--api-vision-mode', options.api_vision_mode);
              if (options.api_key) extraEnv.MMHAL_API_KEY = options.api_key;
            }
          }
          if (Object.keys(extraEnv).length) invokeOpts.extraEnv = extraEnv;
          const checked = JSON.parse(await invoke(
            [...argsFor(run.run_id, bundle, run.samples.some(isHubSample)), ...extraArgs, '--tasks', tasks, '--selection', selection],
            invokeOpts,
          ));
          if (mmhalRun) result.detector_id = checked.detector_id;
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
      const previous = await read(
        run,
        mmhalRun
          ? { ...options, backend, ...(hasSlots ? { slot_modes: slotModes } : {}) }
          : hallusion
            ? { backend }
            : { ...options, visual_mode: visualMode },
      );
      result.model_id ??= previous?.model_id ?? null;
      result.model_revision ??= previous?.model_revision ?? null;
      const rows = new Map((previous?.rows ?? []).map((row) => [
        row.sample_id,
        (isStage1AgreedRow(row) || isReusableStage1Disagreement(row)) && byId.has(row.sample_id)
          ? { ...row, input_signature: sampleSignature(run, byId.get(row.sample_id), context, cfgKey) }
          : row,
      ]));
      for (const row of result.rows) {
        rows.set(row.sample_id, { ...row, input_signature: sampleSignature(run, byId.get(row.sample_id), context, cfgKey) });
      }
      const { rows: processed, ...meta } = result;
      const payload = {
        ...meta,
        ...(mmhalRun ? { mmhal_backend: backend, slot_modes: slotModes } : {}),
        ...(hallusion ? { hallusion_backend: backend } : {}),
        ...(cfgKey ? { config_key: cfgKey } : {}),
        rows: [...rows.values()],
      };
      await writeFile(temporary, JSON.stringify(payload), { mode: 0o600 });
      await renameAtomic(temporary, sidecar(run, backend));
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

  return { read, listSidecars, decorate, execute, image };
}
