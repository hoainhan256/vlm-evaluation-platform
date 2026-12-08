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
      question, gt_answer: 'Reference text', image_filename: `sample-${i}.jpg`,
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
      const expires = Date.now() + 12000;
      while (Date.now() < expires) {
        const job = await backend.getJob(id);
        if (job.status === 'completed' || job.status === 'failed') return job;
        await delay(75);
      }
      throw new Error('Timed out waiting for the Python runner');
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
  } finally {
    server?.close();
    await pilot?.close();
    await rm(dir, { recursive: true, force: true });
  }
});
