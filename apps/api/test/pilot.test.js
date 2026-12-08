import assert from 'node:assert/strict';
import { once } from 'node:events';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { setTimeout as delay } from 'node:timers/promises';
import { createApp } from '../src/app.js';
import { createLocalPilot } from '../src/pilot.js';
import { fixtureStore } from '../src/store.js';
import { buildJobPayload, buildRetryPayload } from '../../web/src/benchmark/jobs.js';
import { createHttpBackend } from '../../web/src/benchmark/httpBackend.js';

test('the web HTTP client creates, reads and retries a Python job by canonical MMHal IDs', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'vlm-pilot-test-'));
  let server;
  let pilot;
  try {
    const source = join(dir, 'response_template.json');
    const config = join(dir, 'worker.json');
    const artifacts = join(dir, 'runs');
    await writeFile(source, JSON.stringify(['First', 'Second', 'Third'].map((question, i) => ({
      question, gt_answer: 'Reference text', image_filename: `sample-${i}.jpg`, image_content: ['object'],
    }))));
    await writeFile(config, JSON.stringify({ datasets: { mmhal: { source } } }));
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
    await assert.rejects(
      backend.createJob(buildRetryPayload({ runId: job.run_id, sampleIds: ['mmhal-000'] })),
      { status: 409 },
    );
    const [retry, duplicate] = await Promise.allSettled([
      backend.createJob(buildRetryPayload({ runId: job.run_id, sampleIds: ['mmhal-001'] })),
      backend.createJob(buildRetryPayload({ runId: job.run_id, sampleIds: ['mmhal-001'] })),
    ]);
    assert.equal(retry.status, 'fulfilled');
    assert.equal(duplicate.status, 'rejected');
    assert.equal(duplicate.reason.status, 409);
    const recovered = await waitForJob(retry.value.job_id);
    assert.equal(recovered.status, 'completed');
    assert.deepEqual(recovered.progress, { requested: 1, outputs: 1, failed: 0, running: 0 });
    const run = await backend.getRun(job.run_id);
    assert.equal(run.progress.outputs, 3);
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
    assert.deepEqual(await backend.getRun(job.run_id), evaluated);
    assert.equal(await readFile(rawPath, 'utf8'), sourceBefore);
    await writeFile(rawPath, sourceBefore + '\n');
    assert.equal((await backend.getRun(job.run_id)).benchmark, null);
  } finally {
    server?.close();
    await pilot?.close();
    await rm(dir, { recursive: true, force: true });
  }
});
