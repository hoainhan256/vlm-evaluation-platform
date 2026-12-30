import assert from 'node:assert/strict';
import { once } from 'node:events';
import { mkdir, mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { createApp } from '../src/app.js';
import { createLocalPilot } from '../src/pilot.js';
import { fixtureStore } from '../src/store.js';
import { demoBundle } from '../src/contracts.js';

function makeMMHalBundle(runId, count = 8) {
  const sampleBase = demoBundle.samples[0];
  return {
    ...demoBundle,
    run_id: runId,
    source: 'worker',
    status: 'completed',
    dataset: { id: 'mmhal', label: 'MMHal-Bench', revision: null },
    progress: { ...demoBundle.progress, requested: count, outputs: count },
    benchmark: null,
    samples: Array.from({ length: count }, (_, idx) => ({
      ...sampleBase,
      sample_id: `mmhal-${String(idx).padStart(3, '0')}`,
      status: 'completed',
      question: `Question ${idx}?`,
      reference: `Ref ${idx}`,
      response: `Answer ${idx}`,
      image_ref: `img-${idx}.png`,
      metadata: { image_content: ['object'] },
      evaluation: null,
      findings: [],
    })),
  };
}

test('MMHal detect can be stopped mid-run and resumed from remaining batch without re-entering API key', async () => {
  const artifacts = await mkdtemp(join(tmpdir(), 'vlm-activity-ctrl-'));
  const store = fixtureStore();
  const runId = 'web-55555555-5555-4555-8555-555555555555';
  const runDir = join(artifacts, runId);
  const batchesSeen = [];
  let releaseSecondBatch;
  let secondBatchStarted;
  const secondStartedPromise = new Promise((resolve) => { secondBatchStarted = resolve; });
  let pilot;
  let server;
  try {
    await mkdir(runDir);
    const bundle = makeMMHalBundle(runId, 8);
    await writeFile(join(runDir, 'run-bundle.json'), JSON.stringify(bundle));
    const inf = await store.createJob({
      run_id: runId, kind: 'infer', runner: 'b03-local',
      sample_ids: bundle.samples.map((s) => s.sample_id),
    });
    await store.updateJob(inf.job_id, { status: 'completed' }, 'queued');

    pilot = await createLocalPilot(store, { VLM_ARTIFACT_ROOT: artifacts }, {
      invoke: async (_python, args, options) => {
        const selIdx = args.indexOf('--selection');
        const selected = JSON.parse(await readFile(args[selIdx + 1], 'utf8'));
        batchesSeen.push({ selected, envKey: options?.env?.MMHAL_API_KEY ?? '' });
        if (batchesSeen.length === 2) {
          secondBatchStarted();
          await new Promise((resolve, reject) => {
            releaseSecondBatch = resolve;
            options?.signal?.addEventListener('abort', () => {
              const err = new Error('aborted');
              err.name = 'AbortError';
              reject(err);
            }, { once: true });
          });
        }
        return {
          stdout: JSON.stringify({
            detector_id: 'mmhal-tri-jury-api-v1',
            model_id: 'tri-jury-api',
            model_revision: 'test',
            missing_inference_sample_ids: [],
            rows: selected.map((sample_id) => ({
              sample_id,
              findings: [{ detector_id: 'mmhal-tri-jury-api-v1', claim: '[other] ok', verdict: 'supported', evidence: 'ok' }],
              error: null,
            })),
          }),
        };
      },
    });
    server = createApp(store, pilot).listen(0, '127.0.0.1');
    await once(server, 'listening');
    const api = `http://127.0.0.1:${server.address().port}/api`;
    const secret = 'AIza-pause-resume-secret';

    const startRes = await fetch(`${api}/runs/${runId}/detect`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        scope: 'all',
        backend: 'tri-jury-api',
        api_provider: 'gemini',
        api_base_url: 'https://generativelanguage.googleapis.com/v1beta/openai',
        api_model: 'gemini-2.5-flash',
        api_vision_mode: 'api_vision',
        api_key: secret,
      }),
    });
    assert.equal(startRes.status, 201);
    const job = await startRes.json();

    // Wait until batch 1 (4 samples) saved and batch 2 started.
    await secondStartedPromise;
    assert.deepEqual(batchesSeen[0].selected, ['mmhal-000', 'mmhal-001', 'mmhal-002', 'mmhal-003']);
    assert.deepEqual(batchesSeen[1].selected, ['mmhal-004', 'mmhal-005', 'mmhal-006', 'mmhal-007']);

    // Stop active detect job.
    const stopRes = await fetch(`${api}/activity/detect/${job.job_id}/stop`, { method: 'POST' });
    assert.equal(stopRes.status, 200);
    let pausedAct;
    for (let i = 0; i < 60; i += 1) {
      pausedAct = await fetch(`${api}/activity`).then((r) => r.json());
      if (pausedAct.active.length === 0 && pausedAct.paused.length === 1) break;
      await delay(20);
    }
    assert.equal(pausedAct.active.length, 0);
    assert.equal(pausedAct.paused.length, 1);
    assert.equal(pausedAct.paused[0].completed, 4);
    assert.equal(pausedAct.paused[0].total, 8);
    assert.equal(pausedAct.paused[0].needs_api_key, false);

    // Resume without resending API key — continues strictly at batch 2 (mmhal-004..007).
    const resumeRes = await fetch(`${api}/activity/detect/${job.job_id}/resume`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({}),
    });
    assert.equal(resumeRes.status, 200);
    releaseSecondBatch?.();

    let finalState;
    for (let i = 0; i < 60; i += 1) {
      finalState = await fetch(`${api}/runs/${runId}/detect?backend=tri-jury-api`).then((r) => r.json());
      if (finalState.job?.status === 'completed') break;
      await delay(20);
    }
    assert.equal(finalState.job.status, 'completed');
    assert.equal(finalState.remaining_count, 0);
    assert.equal(batchesSeen.length, 3);
    assert.deepEqual(batchesSeen[2].selected, ['mmhal-004', 'mmhal-005', 'mmhal-006', 'mmhal-007']);
    assert.equal(batchesSeen[2].envKey, secret);
    const actEnd = await fetch(`${api}/activity`).then((r) => r.json());
    assert.equal(actEnd.active.length, 0);
    assert.equal(actEnd.paused.length, 0);
  } finally {
    server?.close();
    await pilot?.close();
    await rm(artifacts, { recursive: true, force: true });
  }
});

test('MMHal B06 auto-judge can be stopped and resumed without re-entering API key', async () => {
  const artifacts = await mkdtemp(join(tmpdir(), 'vlm-judge-ctrl-'));
  const store = fixtureStore();
  const runId = 'web-66666666-6666-4666-8666-666666666666';
  const runDir = join(artifacts, runId);
  let callCount = 0;
  let firstStarted;
  const firstStartedPromise = new Promise((resolve) => { firstStarted = resolve; });
  let pilot;
  let server;
  try {
    await mkdir(runDir);
    const bundle = makeMMHalBundle(runId, 2);
    await writeFile(join(runDir, 'run-bundle.json'), JSON.stringify(bundle));
    const inf = await store.createJob({
      run_id: runId, kind: 'infer', runner: 'b03-local',
      sample_ids: bundle.samples.map((s) => s.sample_id),
    });
    await store.updateJob(inf.job_id, { status: 'completed' }, 'queued');

    pilot = await createLocalPilot(store, { VLM_ARTIFACT_ROOT: artifacts }, {
      invoke: async (_python, _args, options) => {
        callCount += 1;
        if (callCount === 1) {
          firstStarted();
          await new Promise((_resolve, reject) => {
            options?.signal?.addEventListener('abort', () => {
              const err = new Error('aborted');
              err.name = 'AbortError';
              reject(err);
            }, { once: true });
          });
        }
        assert.equal(options?.env?.MMHAL_JUDGE_API_KEY, 'AIza-judge-ctrl-secret');
        return {
          stdout: JSON.stringify({
            ...bundle,
            benchmark: {
              protocol: 'mmhal-api-judge-v1',
              evaluated_samples: 2,
              metrics: [
                { key: 'score_total', label: 'Total judge score', value: 10, unit: 'score', maximum: 12 },
                { key: 'average_score', label: 'Average judge score', value: 5, unit: 'score', maximum: 6 },
                { key: 'below_threshold_count', label: 'Scores below 3', value: 0, unit: 'count' },
                { key: 'hallucination_rate', label: 'Share of scores below 3', value: 0, unit: 'ratio' },
              ],
            },
            samples: bundle.samples.map((s) => ({
              ...s,
              evaluation: {
                protocol: 'mmhal-api-judge-v1',
                result: {
                  score: 5, maximum: 6, below_threshold: false,
                  score_source: 'auto_api_judge', judge: 'API:gemini-2.5-flash',
                  judge_method: 'mmhal-api-judge-v1', judge_explanation: 'ok',
                },
              },
            })),
          }),
        };
      },
    });
    server = createApp(store, pilot).listen(0, '127.0.0.1');
    await once(server, 'listening');
    const api = `http://127.0.0.1:${server.address().port}/api`;

    const startRes = await fetch(`${api}/runs/${runId}/mmhal-judging/auto`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode: 'api', provider: 'gemini', model: 'gemini-2.5-flash', api_key: 'AIza-judge-ctrl-secret' }),
    });
    assert.equal(startRes.status, 202);
    await firstStartedPromise;

    assert.equal((await fetch(`${api}/activity/judge/${runId}/stop`, { method: 'POST' })).status, 200);
    let pausedAct;
    for (let i = 0; i < 60; i += 1) {
      pausedAct = await fetch(`${api}/activity`).then((r) => r.json());
      if (pausedAct.active.length === 0 && pausedAct.paused.length === 1) break;
      await delay(20);
    }
    assert.equal(pausedAct.paused[0].kind, 'judge');
    assert.equal(pausedAct.paused[0].needs_api_key, false);

    assert.equal((await fetch(`${api}/activity/judge/${runId}/resume`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}',
    })).status, 202);

    let endAct;
    for (let i = 0; i < 60; i += 1) {
      endAct = await fetch(`${api}/activity`).then((r) => r.json());
      if (endAct.active.length === 0 && endAct.paused.length === 0) break;
      await delay(20);
    }
    assert.equal(endAct.active.length, 0);
    assert.equal(endAct.paused.length, 0);
    assert.equal(callCount, 2);
  } finally {
    server?.close();
    await pilot?.close();
    await rm(artifacts, { recursive: true, force: true });
  }
});
