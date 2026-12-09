import { createHash, randomUUID } from 'node:crypto';
import { mkdtemp, readFile, rename, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const digest = (data) => createHash('sha256').update(data).digest('hex');
const imageTypes = new Set(['image/jpeg', 'image/png', 'image/webp']);
export const isHubSample = (sample) => Boolean(sample.metadata?.hub_protocol);
export const canDetect = (run) => run?.source === 'worker' && (
  run.dataset.id === 'mmhal' || run.samples.some((sample) =>
    isHubSample(sample) && sample.metadata.hub_protocol !== 'mmmu-pro' && sample.image_ref)
);

function sampleSignature(run, sample) {
  return digest(JSON.stringify([
    run.model, run.dataset, sample.sample_id, sample.status,
    sample.question, sample.response, sample.reference, sample.image_ref,
    ...(isHubSample(sample) ? [sample.metadata.image_sha256] : []),
  ]));
}

export function createPilotDetector({ root, invoke }) {
  const sidecar = (runId) => join(root, runId, 'd04-detection.json');
  function argsFor(runId, bundle = join(root, runId, 'run-bundle.json'), hub = false) {
    return ['-m', 'worker.detect_mmhal', '--bundle', bundle,
      ...(hub ? ['--hub-images', join(root, runId, 'hub-images')] : ['--meta', join(root, runId, 'meta.json')])];
  }

  async function read(run) {
    if (!canDetect(run)) return null;
    try {
      const saved = JSON.parse(await readFile(sidecar(run.run_id), 'utf8'));
      const byId = new Map(run.samples.map((sample) => [sample.sample_id, sample]));
      const rows = saved.rows.filter((row) => {
        const sample = byId.get(row.sample_id);
        return sample && row.input_signature === sampleSignature(run, sample);
      });
      return { ...saved, rows };
    } catch (error) {
      if (error.code === 'ENOENT') return null;
      throw error;
    }
  }

  async function decorate(run) {
    const saved = await read(run);
    if (!saved) return run;
    const byId = new Map(saved.rows.map((row) => [row.sample_id, row.findings]));
    return {
      ...run,
      samples: run.samples.map((sample) => byId.has(sample.sample_id) ? {
        ...sample, findings: [
          ...sample.findings.filter((item) => !byId.get(sample.sample_id).some((finding) => finding.detector_id === item.detector_id)),
          ...byId.get(sample.sample_id),
        ],
      } : sample),
    };
  }

  async function execute(raw, sampleIds) {
    const run = raw.run;
    const directory = await mkdtemp(join(tmpdir(), 'vlm-detect-'));
    const temporary = join(root, run.run_id, `.d04-detection-${randomUUID()}.tmp`);
    try {
      const selection = join(directory, 'samples.json');
      const bundle = join(directory, 'bundle.json');
      await writeFile(selection, JSON.stringify(sampleIds));
      await writeFile(bundle, raw.bytes);
      const result = JSON.parse(await invoke(
        [...argsFor(run.run_id, bundle, run.samples.some(isHubSample)), '--selection', selection],
        { maxBuffer: 4 * 1024 * 1024 },
      ));
      const current = await readFile(join(root, run.run_id, 'run-bundle.json'));
      if (digest(current) !== raw.fingerprint) throw new Error('Inference output changed during detection');
      const byId = new Map(run.samples.map((sample) => [sample.sample_id, sample]));
      const previous = await read(run);
      const rows = new Map((previous?.rows ?? []).map((row) => [row.sample_id, row]));
      for (const row of result.rows) {
        rows.set(row.sample_id, { ...row, input_signature: sampleSignature(run, byId.get(row.sample_id)) });
      }
      const { rows: processed, ...meta } = result;
      await writeFile(temporary, JSON.stringify({ ...meta, rows: [...rows.values()] }), { mode: 0o600 });
      await rename(temporary, sidecar(run.run_id));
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

  async function image(runId, sampleId) {
    try {
      const { content_type, data } = JSON.parse(await invoke(
        [...argsFor(runId), `--image=${sampleId}`],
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
