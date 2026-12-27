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
import { createHttpBackend } from '../../web/src/benchmark/httpBackend.js';
import { demoBundle } from '../src/contracts.js';

function buildMMHalWorkerBundle(runId) {
  const sampleBase = demoBundle.samples[0];
  return {
    ...demoBundle,
    run_id: runId,
    source: 'worker',
    status: 'completed',
    dataset: { id: 'mmhal', label: 'MMHal-Bench', revision: null },
    progress: { ...demoBundle.progress, requested: 2, outputs: 2 },
    benchmark: null,
    samples: ['mmhal-000', 'mmhal-001'].map((sample_id, idx) => ({
      ...sampleBase,
      sample_id,
      status: 'completed',
      question: `Question ${idx}?`,
      reference: `Reference ${idx}`,
      response: `Response ${idx}`,
      metadata: { image_content: ['object'] },
      evaluation: null,
      findings: [],
    })),
  };
}

function makeEvaluatedBundle(bundle, protocol, judge, scores) {
  const total = scores.reduce((a, b) => a + b, 0);
  const below = scores.filter((s) => s < 3).length;
  return {
    ...bundle,
    benchmark: {
      protocol,
      evaluated_samples: scores.length,
      metrics: [
        { key: 'score_total', label: 'Total judge score', value: total, unit: 'score', maximum: scores.length * 6 },
        { key: 'average_score', label: 'Average judge score', value: total / scores.length, unit: 'score', maximum: 6 },
        { key: 'below_threshold_count', label: 'Scores below 3', value: below, unit: 'count' },
        { key: 'hallucination_rate', label: 'Share of scores below 3', value: below / scores.length, unit: 'ratio' },
      ],
    },
    samples: bundle.samples.map((sample, idx) => ({
      ...sample,
      evaluation: {
        protocol,
        result: {
          score: scores[idx],
          maximum: 6,
          below_threshold: scores[idx] < 3,
          score_source: protocol === 'mmhal-api-judge-v1' ? 'auto_api_judge' : 'auto_local_judge',
          judge,
          judge_method: protocol,
          judge_explanation: `Reason ${idx}`,
        },
      },
    })),
  };
}

test('MMHal B06 auto-judging supports API and Local judge modes without leaking API keys', async () => {
  const artifacts = await mkdtemp(join(tmpdir(), 'vlm-mmhal-autojudge-'));
  const store = fixtureStore();
  const runId = 'web-77777777-7777-4777-8777-777777777777';
  const runDir = join(artifacts, runId);
  const invocations = [];
  let pilot;
  let server;
  try {
    await mkdir(runDir);
    const bundle = buildMMHalWorkerBundle(runId);
    await writeFile(join(runDir, 'run-bundle.json'), JSON.stringify(bundle));
    const infJob = await store.createJob({
      run_id: runId, kind: 'infer', runner: 'b03-local', sample_ids: ['mmhal-000', 'mmhal-001'],
    });
    await store.updateJob(infJob.job_id, { status: 'completed' }, 'queued');

    pilot = await createLocalPilot(store, { VLM_ARTIFACT_ROOT: artifacts }, {
      invoke: async (_python, args, options) => {
        invocations.push({ args: [...args], envKey: options?.env?.MMHAL_JUDGE_API_KEY ?? '' });
        const modeIdx = args.indexOf('--mode');
        const mode = args[modeIdx + 1];
        const progressIdx = args.indexOf('--progress-file');
        if (progressIdx >= 0) {
          await writeFile(args[progressIdx + 1], JSON.stringify({
            completed_count: 1, total_count: 2, current_sample_id: 'mmhal-000',
          }));
        }
        const evaluated = mode === 'api'
          ? makeEvaluatedBundle(bundle, 'mmhal-api-judge-v1', 'API:gemini-2.5-flash', [5, 2])
          : makeEvaluatedBundle(bundle, 'mmhal-local-judge-v1', 'Local:Qwen3-VL-4B-Instruct', [6, 4]);
        return { stdout: JSON.stringify(evaluated) };
      },
    });
    server = createApp(store, pilot).listen(0, '127.0.0.1');
    await once(server, 'listening');
    const backend = createHttpBackend({ baseUrl: `http://127.0.0.1:${server.address().port}/api` });

    // Validation: missing API key & invalid mode/local model
    await assert.rejects(backend.startMMHalAutoJudging(runId, { mode: 'api', provider: 'gemini' }), { status: 400 });
    await assert.rejects(backend.startMMHalAutoJudging(runId, { mode: 'local', local_model: 'nope' }), { status: 400 });
    await assert.rejects(backend.startMMHalAutoJudging(runId, { mode: 'unknown' }), { status: 400 });

    // 1. Run API judge mode with transient api_key
    const secret = 'AIza-secret-test-key-never-persist';
    const apiJob = await backend.startMMHalAutoJudging(runId, {
      mode: 'api',
      provider: 'gemini',
      base_url: 'https://generativelanguage.googleapis.com/v1beta/openai',
      model: 'gemini-2.5-flash',
      api_key: secret,
    });
    assert.equal(apiJob.mode, 'api');
    let finalApiState = null;
    for (let i = 0; i < 80; i += 1) {
      const state = await backend.getMMHalJudgingInput(runId);
      if (state.auto_job && state.auto_job.status !== 'running') {
        finalApiState = state.auto_job;
        break;
      }
      await delay(20);
    }
    assert.equal(finalApiState?.status, 'completed', finalApiState?.error || 'API auto-judge did not finish');
    assert.equal(invocations.length, 1);
    assert.equal(invocations[0].envKey, secret);
    assert.ok(!invocations[0].args.some((arg) => arg.includes(secret)), 'API key must never appear in CLI args');
    const savedApiRaw = await readFile(join(runDir, 'mmhal-evaluation.json'), 'utf8');
    assert.ok(!savedApiRaw.includes(secret), 'API key must never be saved to evaluation sidecar');
    const runAfterApi = await backend.getRun(runId);
    assert.equal(runAfterApi.benchmark.protocol, 'mmhal-api-judge-v1');
    assert.equal(runAfterApi.samples[0].evaluation.result.judge, 'API:gemini-2.5-flash');

    // 2. Run Local judge mode
    const localJob = await backend.startMMHalAutoJudging(runId, {
      mode: 'local',
      local_model: 'qwen3-4b',
    });
    assert.equal(localJob.mode, 'local');
    let finalLocalState = null;
    for (let i = 0; i < 80; i += 1) {
      const state = await backend.getMMHalJudgingInput(runId);
      if (state.auto_job?.job_id === localJob.job_id && state.auto_job?.status !== 'running') {
        finalLocalState = state.auto_job;
        break;
      }
      await delay(20);
    }
    assert.equal(finalLocalState?.status, 'completed', finalLocalState?.error || 'Local auto-judge did not finish');
    const runAfterLocal = await backend.getRun(runId);
    assert.equal(runAfterLocal.benchmark.protocol, 'mmhal-local-judge-v1');
    assert.equal(runAfterLocal.samples[0].evaluation.result.judge, 'Local:Qwen3-VL-4B-Instruct');
    assert.equal(runAfterLocal.samples[1].evaluation.result.score, 4);

    // 3. Verify /api/activity reports active detect jobs and clears once done
    const activityEmpty = await fetch(`http://127.0.0.1:${server.address().port}/api/activity`).then((r) => r.json());
    assert.deepEqual(activityEmpty.active, []);
    const activeDetect = await store.createJob({
      run_id: runId,
      kind: 'detect',
      runner: 'd04-local',
      sample_ids: ['mmhal-000', 'mmhal-001'],
      detect_config: { backend: 'tri-jury-api', api_model: 'gemini-2.5-flash' },
    });
    await store.updateJob(activeDetect.job_id, {
      status: 'running',
      phase: 'detecting',
      result: { processed_sample_ids: ['mmhal-000'], missing_inference_sample_ids: [], technical_error_count: 0, attempted_count: 1 },
    }, 'queued');
    const activityLive = await fetch(`http://127.0.0.1:${server.address().port}/api/activity`).then((r) => r.json());
    assert.equal(activityLive.active.length, 1);
    assert.equal(activityLive.active[0].kind, 'detect');
    assert.equal(activityLive.active[0].run_id, runId);
    assert.equal(activityLive.active[0].completed, 1);
    assert.equal(activityLive.active[0].total, 2);
    assert.equal(activityLive.active[0].route, 'detect');
  } finally {
    server?.close();
    await pilot?.close();
    await rm(artifacts, { recursive: true, force: true });
  }
});
