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
import { buildJobPayload, buildRetryPayload } from '../../web/src/benchmark/jobs.js';
import { createHttpBackend } from '../../web/src/benchmark/httpBackend.js';
import { demoBundle } from '../src/contracts.js';

test('Detect saves all 900 visual results across batches and skips them on a second bulk request', async () => {
  const artifacts = await mkdtemp(join(tmpdir(), 'vlm-detect-bulk-test-'));
  const store = fixtureStore();
  const runId = 'web-88888888-e888-4888-8888-888888888888';
  const sampleIds = Array.from({ length: 900 }, (_, index) => `hf-${String(index).padStart(4, '0')}`);
  const runDir = join(artifacts, runId);
  const batches = [];
  let pilot;
  let server;
  try {
    await mkdir(runDir);
    const example = demoBundle.samples.find((sample) => sample.status === 'completed' && sample.findings.length);
    await writeFile(join(runDir, 'run-bundle.json'), JSON.stringify({
      ...demoBundle, run_id: runId, status: 'completed', source: 'worker',
      benchmark: null, progress: { ...demoBundle.progress, requested: 900, outputs: 900 },
      samples: sampleIds.map((id) => ({
        ...example, status: 'completed', sample_id: id, findings: [],
        image_ref: `hub-images/${id}.png`, metadata: { hub_protocol: 'inference' },
      })),
    }));
    const inference = await store.createJob({ run_id: runId, kind: 'infer', runner: 'hf-benchmark', sample_ids: sampleIds });
    await store.updateJob(inference.job_id, { status: 'completed' }, 'queued');
    pilot = await createLocalPilot(store, { VLM_ARTIFACT_ROOT: artifacts }, {
      invoke: async (_python, args) => {
        const selected = JSON.parse(await readFile(args.at(-1), 'utf8'));
        batches.push(selected);
        const finding = example.findings[0];
        return { stdout: JSON.stringify({
          detector_id: finding.detector_id, missing_inference_sample_ids: [],
          rows: selected.map((id) => ({ sample_id: id, findings: [finding], error: null })),
        }) };
      },
    });
    server = createApp(store, pilot).listen(0, '127.0.0.1');
    await once(server, 'listening');
    const url = `http://127.0.0.1:${server.address().port}/api/runs/${runId}/detect`;
    const submit = (body) => fetch(url, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    assert.equal((await submit({ scope: 'next', count: 901 })).status, 400);
    const submission = await submit({ scope: 'all' });
    assert.equal(submission.status, 201);
    assert.equal((await submission.json()).sample_ids.length, 900);
    for (let attempt = 0; attempt < 100; attempt++) {
      const state = await fetch(url).then((response) => response.json());
      if (['completed', 'failed'].includes(state.job.status)) {
        assert.equal(state.job.status, 'completed');
        assert.deepEqual(state.job.result.processed_sample_ids, sampleIds);
        assert.equal(state.remaining_count, 0);
        assert.deepEqual(batches.map((batch) => batch.length), Array(9).fill(100));
        assert.equal((await submit({ scope: 'all' })).status, 400);
        return;
      }
      await delay(25);
    }
    assert.fail('Detect did not finish');
  } finally {
    server?.close();
    await pilot?.close();
    await rm(artifacts, { recursive: true, force: true });
  }
});

test('the web HTTP client creates, reads and retries a Python job by canonical MMHal IDs', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'vlm-pilot-test-'));
  let server;
  let pilot;
  try {
    const source = join(dir, 'response_template.json');
    const config = join(dir, 'worker.json');
    const artifacts = join(dir, 'runs');
    const image = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO/j3ioAAAAASUVORK5CYII=', 'base64');
    await Promise.all([0, 1, 2].map((i) => writeFile(join(dir, `sample-${i}.png`), image)));
    await writeFile(source, JSON.stringify(['First', 'Second', 'Third'].map((question, i) => ({
      question, gt_answer: 'Reference text', image_filename: `sample-${i}.png`, image_content: ['object'],
    }))));
    await writeFile(config, JSON.stringify({ datasets: { mmhal: { source, image_dir: dir } } }));
    const store = fixtureStore();
    pilot = await createLocalPilot(store, {
      ...process.env, VLM_WORKER_CONFIG: config, VLM_ARTIFACT_ROOT: artifacts,
      VLM_ENABLE_FAKE_MODELS: '1',
    });
    server = createApp(store, pilot).listen(0, '127.0.0.1');
    await once(server, 'listening');
    const baseUrl = `http://127.0.0.1:${server.address().port}/api`;
    const backend = createHttpBackend({ baseUrl });
    const { datasets, models } = await backend.getCatalog();
    const [dataset] = datasets;
    assert.deepEqual(dataset.sample_ids, ['mmhal-000', 'mmhal-001', 'mmhal-002']);
    const model = models.find((item) => item.id === 'fake-flaky');
    const payload = buildJobPayload({ dataset, model, positions: [1, 2, 3], selection: { mode: 'list', positions: [1, 2, 3] } });
    await assert.rejects(backend.createJob({ ...payload, sample_ids: ['mmhal-003'] }), { status: 400 });
    await assert.rejects(backend.createJob({
      ...payload, config: { ...payload.config, dataset_path: 'ignored' },
    }), { status: 400 });

    async function waitForJob(id) {
      const expires = Date.now() + 25000;
      let status;
      while (Date.now() < expires) {
        const job = await backend.getJob(id);
        status = job.status;
        if (job.status === 'completed' || job.status === 'failed') return job;
        await delay(75);
      }
      throw new Error(`Timed out waiting for Python job in status ${status}`);
    }

    const job = await backend.createJob(payload);
    assert.equal(job.status, 'queued');
    assert.deepEqual(job.selection.positions, [1, 2, 3]);
    assert.match(job.run_id, /^web-/);
    const finished = await waitForJob(job.job_id);
    assert.equal(finished.status, 'failed');
    assert.deepEqual(finished.progress, { requested: 3, outputs: 2, failed: 1, running: 0 });
    const partial = await backend.getRun(job.run_id);
    assert.deepEqual(partial.samples.map((sample) => sample.status), ['completed', 'failed', 'completed']);
    assert.ok(!partial.samples[0].response.includes('Reference text'));
    const imageApi = `${baseUrl}/runs/${job.run_id}/samples/mmhal-000/image`;
    const preview = await fetch(imageApi);
    assert.equal(preview.headers.get('content-type'), 'image/png');
    assert.deepEqual(Buffer.from(await preview.arrayBuffer()), image);
    const rawPathForDetect = join(artifacts, job.run_id, 'run-bundle.json');
    const rawPartial = await readFile(rawPathForDetect, 'utf8');
    const detectApi = `${baseUrl}/runs/${job.run_id}/detect`;
    const submitDetect = (body = {}) => fetch(detectApi, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
    async function waitForDetection(id) {
      const expires = Date.now() + 25000;
      while (Date.now() < expires) {
        const state = await fetch(detectApi).then((response) => response.json());
        if (state.job?.job_id === id && ['completed', 'failed'].includes(state.job.status)) return state;
        await delay(75);
      }
      throw new Error('Timed out waiting for D04');
    }
    const reused = await submitDetect().then((response) => response.json());
    assert.equal(reused.depends_on, null);
    const firstDetection = await waitForDetection(reused.job_id);
    assert.deepEqual(firstDetection.job.result.processed_sample_ids, ['mmhal-000', 'mmhal-002']);
    assert.equal((await backend.listJobs()).jobs.length, 1);
    assert.equal(await readFile(rawPathForDetect, 'utf8'), rawPartial);
    assert.equal((await backend.getRun(job.run_id)).samples[0].findings[0].verdict, 'uncertain');
    await assert.rejects(
      backend.createJob(buildRetryPayload({ runId: job.run_id, sampleIds: ['mmhal-000'] })),
      { status: 409 },
    );
    const submissions = await Promise.all([
      submitDetect({ sample_ids: ['mmhal-001'] }),
      submitDetect({ sample_ids: ['mmhal-001'] }),
    ]);
    assert.deepEqual(submissions.map((item) => item.status).sort(), [201, 409]);
    const followup = await submissions.find((item) => item.status === 201).json();
    const recovered = await waitForJob(followup.depends_on);
    assert.equal(recovered.status, 'completed');
    assert.deepEqual(recovered.sample_ids, ['mmhal-001']);
    assert.deepEqual(recovered.progress, { requested: 1, outputs: 1, failed: 0, running: 0 });
    const afterDependency = await waitForDetection(followup.job_id);
    assert.deepEqual(afterDependency.job.result.processed_sample_ids, ['mmhal-001']);
    const run = await backend.getRun(job.run_id);
    assert.equal(run.progress.outputs, 3);
    assert.ok(run.samples.every((sample) => sample.findings.length === 1));
    assert.equal(run.samples[0].response, partial.samples[0].response);
    const meta = JSON.parse(await readFile(join(artifacts, job.run_id, 'meta.json'), 'utf8'));
    assert.deepEqual(meta.attempts, { 'mmhal-000': 1, 'mmhal-001': 2, 'mmhal-002': 1 });
    assert.equal((await backend.listJobs()).jobs.length, 2);
    const runs = await fetch(`${baseUrl}/runs`).then((response) => response.json());
    assert.ok(runs.runs.some((item) => item.run_id === job.run_id));

    const rawPath = join(artifacts, job.run_id, 'run-bundle.json');
    const sourceBefore = await readFile(rawPath, 'utf8');
    const packet = await backend.getMMHalJudgingInput(job.run_id);
    assert.deepEqual(packet.samples.map((sample) => sample.image_content), [['object'], ['object'], ['object']]);
    assert.equal(packet.samples[0].reference, 'Reference text');
    const submission = {
      run_id: packet.run_id,
      run_fingerprint: packet.run_fingerprint,
      judge: packet.judge,
      scores: [6, 2, 3].map((score, index) => ({
        sample_id: packet.samples[index].sample_id, score, explanation: `Lý do ${index}`,
      })),
    };
    await assert.rejects(backend.importMMHalScores(job.run_id, { ...submission, run_fingerprint: 'previous' }), { status: 409 });
    await assert.rejects(backend.importMMHalScores(job.run_id, { ...submission, scores: submission.scores.slice(1) }), { status: 422 });
    await assert.rejects(backend.importMMHalScores(job.run_id, { ...submission, scores: [
      { ...submission.scores[0], score: '6' }, ...submission.scores.slice(1),
    ] }), { status: 422 });
    const evaluated = await backend.importMMHalScores(job.run_id, submission);
    assert.equal(evaluated.benchmark.protocol, 'mmhal-gpt6-chat-import-v1');
    assert.equal(evaluated.benchmark.evaluated_samples, 3);
    const metrics = Object.fromEntries(evaluated.benchmark.metrics.map((metric) => [metric.key, metric.value]));
    assert.equal(metrics.score_total, 11);
    assert.equal(metrics.hallucination_rate, 1 / 3);
    assert.equal(evaluated.samples[1].evaluation.result.score, 2);
    assert.equal(evaluated.samples[1].evaluation.result.judge_explanation, 'Lý do 1');
    assert.equal(evaluated.samples[2].evaluation.result.below_threshold, false);
    assert.deepEqual(evaluated.samples.map((sample) => sample.response), run.samples.map((sample) => sample.response));
    const mergedResults = await backend.getRun(job.run_id);
    assert.deepEqual(mergedResults.benchmark, evaluated.benchmark);
    assert.ok(mergedResults.samples.every((sample) => sample.findings.length === 1 && sample.evaluation));
    assert.equal(await readFile(rawPath, 'utf8'), sourceBefore);
    await writeFile(rawPath, sourceBefore + '\n');
    assert.equal((await backend.getRun(job.run_id)).benchmark, null);
    await writeFile(join(dir, 'sample-0.png'), Buffer.concat([image, Buffer.from('changed')]));
    assert.equal((await fetch(imageApi)).status, 404);
    const badImage = await submitDetect({ sample_ids: ['mmhal-000'] }).then((response) => response.json());
    const technical = await waitForDetection(badImage.job_id);
    assert.equal(technical.job.status, 'failed');
    assert.equal(technical.errors[0].sample_id, 'mmhal-000');
    assert.deepEqual((await backend.getRun(job.run_id)).samples[0].findings, []);
  } finally {
    server?.close();
    await pilot?.close();
    await rm(dir, { recursive: true, force: true });
  }
});
