import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { createApp } from '../src/app.js';
import { buildCloudNotebook } from '../src/cloud-gpu.js';
import { createPilotDetector } from '../src/pilot-detect.js';
import { fixtureStore } from '../src/store.js';

const sample = (sample_id, question, response) => ({
  sample_id,
  question,
  reference: null,
  image_ref: `img-${sample_id}`,
  metadata: {},
  status: 'completed',
  response,
  evaluation: null,
  findings: [],
});

test('cloud-gpu endpoints serve valid Colab/Kaggle notebooks, status, and live ping', async (t) => {
  const hubFetch = async (url, init) => {
    assert.equal(String(url), 'https://demo-colab.trycloudflare.com/health');
    assert.equal(init.headers.Authorization, 'Bearer secret-cloud-token-99');
    return Response.json({
      ok: true,
      platform: 'colab',
      cuda: true,
      gpu: 'Tesla T4',
      vram_gb: 15.0,
      capabilities: ['detect_slot', 'judge_mmhal', 'infer_batch'],
    });
  };
  const app = createApp(fixtureStore(), null, { hubFetch });
  const server = app.listen(0, '127.0.0.1');
  t.after(() => new Promise((resolve) => server.close(resolve)));
  await once(server, 'listening');
  const base = `http://127.0.0.1:${server.address().port}`;

  const statusRes = await fetch(`${base}/api/cloud-gpu/status`);
  assert.equal(statusRes.status, 200);
  const statusJson = await statusRes.json();
  assert.equal(typeof statusJson.cloud_url_configured, 'boolean');
  assert.equal(typeof statusJson.kaggle_cli_configured, 'boolean');

  const pingRes = await fetch(`${base}/api/cloud-gpu/ping`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ url: 'https://demo-colab.trycloudflare.com/', token: 'secret-cloud-token-99' }),
  });
  assert.equal(pingRes.status, 200);
  const pingJson = await pingRes.json();
  assert.equal(pingJson.ok, true);
  assert.equal(pingJson.gpu, 'Tesla T4');
  assert.equal(pingJson.vram_gb, 15.0);

  for (const plat of ['colab', 'kaggle']) {
    const nbRes = await fetch(`${base}/api/cloud-gpu/notebook?platform=${plat}`);
    assert.equal(nbRes.status, 200);
    assert.match(nbRes.headers.get('content-disposition') || '', new RegExp(`vlm-cloud-gpu-${plat}\\.ipynb`));
    const nb = await nbRes.json();
    assert.equal(nb.nbformat, 4);
    assert.ok(nb.cells.some((c) => c.source.includes('worker.cloud_gpu_worker')));
  }
  const built = buildCloudNotebook('kaggle');
  assert.equal(built.cells.length, 4);
});

test('pilot-detect passes per-slot Local/Cloud/API modes cleanly without leaking cloud_token or api_key', async () => {
  const root = await mkdtemp(join(tmpdir(), 'cloud-detect-'));
  try {
    const run = {
      run_id: 'r-cloud',
      source: 'worker',
      dataset: { id: 'mmhal' },
      model: { id: 'smolvlm2' },
      samples: [sample('mmhal-000', 'What color?', 'Blue.')],
    };
    const bytes = Buffer.from(JSON.stringify(run));
    await mkdir(join(root, 'r-cloud'));
    await writeFile(join(root, 'r-cloud', 'run-bundle.json'), bytes);

    const calls = [];
    const detector = createPilotDetector({
      root,
      invoke: async (args, opts) => {
        calls.push({ args, extraEnv: opts?.extraEnv });
        return JSON.stringify({
          detector_id: 'mmhal-tri-jury-cloud-v1',
          model_id: 'v10:cloud-colab + internvl:cloud-colab + gemma4:gemini:gemini-flash-latest',
          model_revision: 'cloud-colab+cloud-colab+api',
          missing_inference_sample_ids: [],
          rows: [{
            sample_id: 'mmhal-000',
            audit: {
              main: 'wrong',
              direct: 'Blue.',
              observation: 'Yellow.',
              reason: 'Wrong color',
              jury: {
                route: 'tie_break_flag',
                final_flag: true,
                tiebreaker_invoked: true,
                slot_modes: { v10: 'cloud', internvl: 'cloud', gemma4: 'api' },
                votes: { v10: true, internvl: false, tiebreaker: true },
              },
            },
            findings: [{
              detector_id: 'mmhal-tri-jury-cloud-v1',
              claim: '[color] Blue.',
              verdict: 'contradicted',
              evidence: 'Cap is yellow.',
            }],
          }],
        });
      },
    });

    const cloudToken = 'vlm-cloud-top-secret-token-xyz';
    const apiKey = 'AIzaSy-top-secret-api-key-xyz';
    const fp = createHash('sha256').update(bytes).digest('hex');

    await detector.execute({ run, bytes, fingerprint: fp }, ['mmhal-000'], {
      backend: 'tri-jury-cloud',
      slot_modes: { v10: 'cloud', internvl: 'cloud', gemma4: 'api' },
      cloud_platform: 'colab',
      cloud_url: 'https://abc123.trycloudflare.com',
      cloud_token: cloudToken,
      api_provider: 'gemini',
      api_base_url: 'https://generativelanguage.googleapis.com/v1beta/openai',
      api_model: 'gemini-flash-latest',
      api_vision_mode: 'api_vision',
      api_key: apiKey,
    });

    assert.equal(calls.length, 1);
    const argStr = calls[0].args.join(' ');
    assert.ok(argStr.includes('--slot1-mode cloud'), 'Must pass slot1 cloud mode');
    assert.ok(argStr.includes('--slot2-mode cloud'), 'Must pass slot2 cloud mode');
    assert.ok(argStr.includes('--slot3-mode api'), 'Must pass slot3 api mode');
    assert.ok(argStr.includes('--cloud-url https://abc123.trycloudflare.com'));
    assert.ok(!argStr.includes(cloudToken), 'Cloud token must NEVER appear in CLI args');
    assert.ok(!argStr.includes(apiKey), 'API key must NEVER appear in CLI args');
    assert.equal(calls[0].extraEnv.VLM_CLOUD_GPU_TOKEN, cloudToken);
    assert.equal(calls[0].extraEnv.MMHAL_API_KEY, apiKey);

    const sidecarRaw = await readFile(join(root, 'r-cloud', 'd04-mmhal-tri-jury-cloud-v1.json'), 'utf8');
    assert.ok(!sidecarRaw.includes(cloudToken), 'Cloud token must NEVER be persisted in sidecar');
    assert.ok(!sidecarRaw.includes(apiKey), 'API key must NEVER be persisted in sidecar');
    const saved = JSON.parse(sidecarRaw);
    assert.equal(saved.detector_id, 'mmhal-tri-jury-cloud-v1');
    assert.deepEqual(saved.slot_modes, { v10: 'cloud', internvl: 'cloud', gemma4: 'api' });
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
