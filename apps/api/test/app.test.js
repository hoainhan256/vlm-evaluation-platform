
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { test } from 'node:test';
import { createApp } from '../src/app.js';
import { demoBundle, validateBundle } from '../src/contracts.js';
import { fixtureStore } from '../src/store.js';

// ==========================================
// RUN BUNDLE TESTS
// ==========================================

test('fixture validates and rejects duplicate IDs', () => {
  assert.equal(validateBundle(demoBundle).samples.length, 3);

  const duplicate = structuredClone(demoBundle);
  duplicate.samples[1].sample_id = duplicate.samples[0].sample_id;

  assert.throws(() => validateBundle(duplicate), /Duplicate sample_id/);
});

test('fixture API exposes a run summary and evidence for one sample', async (t) => {
  const server = createApp(fixtureStore()).listen(0, '127.0.0.1');

  t.after(() => server.close());
  await once(server, 'listening');

  const api = `http://127.0.0.1:${server.address().port}/api`;

  const health = await fetch(`${api}/health`).then((res) => res.json());

  assert.deepEqual(health, {
    status: 'ok',
    storage: 'fixture',
  });

  const { runs } = await fetch(`${api}/runs`).then((res) => res.json());

  const [run] = runs;

  assert.equal(run.source, 'synthetic_demo');
  assert.equal(run.samples, undefined);

  const runPath = `${api}/runs/${run.run_id}`;

  const detail = await fetch(runPath).then((res) => res.json());

  assert.equal(detail.samples.length, 3);

  const sample = await fetch(`${runPath}/samples/demo-001`).then(
    (res) => res.json(),
  );

  assert.equal(sample.response, 'The label says HONEY.');
  assert.equal(sample.findings[0].verdict, 'contradicted');

  assert.equal(
    (await fetch(`${runPath}/samples/nonexistent`)).status,
    404,
  );
});

// ==========================================
// JOB API TESTS
// ==========================================

test('Job API creates, retrieves, and updates a job', async (t) => {
  const server = createApp(fixtureStore()).listen(0, '127.0.0.1');

  t.after(() => server.close());
  await once(server, 'listening');

  const api = `http://127.0.0.1:${server.address().port}/api`;

  // 1. Create a new Job.
  const createResponse = await fetch(`${api}/jobs`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      kind: 'infer',
      run_id: 'demo-premise-001',
      sample_ids: ['demo-001', 'demo-002'],
      options: {},
    }),
  });

  assert.equal(createResponse.status, 201);

  const created = await createResponse.json();
  const job = created.job;

  assert.equal(job.kind, 'infer');
  assert.equal(job.run_id, 'demo-premise-001');
  assert.deepEqual(job.sample_ids, ['demo-001', 'demo-002']);
  assert.equal(job.status, 'queued');
  assert.ok(job.job_id);

  // 2. Get Job detail.
  const detailResponse = await fetch(`${api}/jobs/${job.job_id}`);

  assert.equal(detailResponse.status, 200);

  const detail = await detailResponse.json();

  assert.equal(detail.job_id, job.job_id);
  assert.equal(detail.status, 'queued');

  // 3. Get Job list.
  const listResponse = await fetch(`${api}/jobs`);
  const list = await listResponse.json();

  assert.equal(listResponse.status, 200);
  assert.equal(list.jobs.length, 1);
  assert.equal(list.jobs[0].job_id, job.job_id);

  // 4. Move Job from queued to running.
  const runningResponse = await fetch(
    `${api}/jobs/${job.job_id}/status`,
    {
      method: 'PATCH',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        status: 'running',
      }),
    },
  );

  assert.equal(runningResponse.status, 200);

  const running = await runningResponse.json();

  assert.equal(running.job.status, 'running');

  // 5. Move Job from running to completed.
  const completedResponse = await fetch(
    `${api}/jobs/${job.job_id}/status`,
    {
      method: 'PATCH',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        status: 'completed',
        result: {
          processed_samples: 2,
          message: 'Mock inference completed',
        },
      }),
    },
  );

  assert.equal(completedResponse.status, 200);

  const completed = await completedResponse.json();

  assert.equal(completed.job.status, 'completed');
  assert.equal(completed.job.result.processed_samples, 2);

  // 6. Completed Job cannot return to running.
  const invalidTransition = await fetch(
    `${api}/jobs/${job.job_id}/status`,
    {
      method: 'PATCH',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        status: 'running',
      }),
    },
  );

  assert.equal(invalidTransition.status, 409);
});

test('Job API rejects invalid job requests', async (t) => {
  const server = createApp(fixtureStore()).listen(0, '127.0.0.1');

  t.after(() => server.close());
  await once(server, 'listening');

  const api = `http://127.0.0.1:${server.address().port}/api`;

  // Invalid Job kind.
  const invalidKind = await fetch(`${api}/jobs`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      kind: 'training',
      run_id: 'demo-premise-001',
      sample_ids: ['demo-001'],
    }),
  });

  assert.equal(invalidKind.status, 400);

  // Run does not exist.
  const invalidRun = await fetch(`${api}/jobs`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      kind: 'infer',
      run_id: 'unknown-run',
      sample_ids: ['demo-001'],
    }),
  });

  assert.equal(invalidRun.status, 404);

  // Sample does not belong to Run.
  const invalidSample = await fetch(`${api}/jobs`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      kind: 'infer',
      run_id: 'demo-premise-001',
      sample_ids: ['unknown-sample'],
    }),
  });

  assert.equal(invalidSample.status, 400);

  // Duplicate sample IDs.
  const duplicateSamples = await fetch(`${api}/jobs`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      kind: 'infer',
      run_id: 'demo-premise-001',
      sample_ids: ['demo-001', 'demo-001'],
    }),
  });

  assert.equal(duplicateSamples.status, 400);
});

test('Job API supports the failed status', async (t) => {
  const server = createApp(fixtureStore()).listen(0, '127.0.0.1');

  t.after(() => server.close());
  await once(server, 'listening');

  const api = `http://127.0.0.1:${server.address().port}/api`;

  const createResponse = await fetch(`${api}/jobs`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      kind: 'detect',
      run_id: 'demo-premise-001',
      sample_ids: ['demo-003'],
    }),
  });

  assert.equal(createResponse.status, 201);

  const { job } = await createResponse.json();

  // queued -> running.
  const runningResponse = await fetch(
    `${api}/jobs/${job.job_id}/status`,
    {
      method: 'PATCH',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        status: 'running',
      }),
    },
  );

  assert.equal(runningResponse.status, 200);

  // running -> failed.
  const failedResponse = await fetch(
    `${api}/jobs/${job.job_id}/status`,
    {
      method: 'PATCH',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        status: 'failed',
        error: 'Mock worker failed',
      }),
    },
  );

  assert.equal(failedResponse.status, 200);

  const failed = await failedResponse.json();

  assert.equal(failed.job.status, 'failed');
  assert.equal(failed.job.error, 'Mock worker failed');
});
