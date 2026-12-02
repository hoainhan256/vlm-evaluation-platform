import assert from 'node:assert/strict';
import { once } from 'node:events';
import { test } from 'node:test';
import { createApp } from '../src/app.js';
import { demoBundle, validateBundle } from '../src/contracts.js';
import { fixtureStore } from '../src/store.js';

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
  assert.deepEqual(health, { status: 'ok', storage: 'fixture' });
  const { runs } = await fetch(`${api}/runs`).then((res) => res.json());
  const [run] = runs;
  assert.equal(run.source, 'synthetic_demo');
  assert.equal(run.samples, undefined);
  const runPath = `${api}/runs/${run.run_id}`;
  const detail = await fetch(runPath).then((res) => res.json());
  assert.equal(detail.samples.length, 3);
  const sample = await fetch(`${runPath}/samples/demo-001`).then((res) => res.json());
  assert.equal(sample.response, 'The label says HONEY.');
  assert.equal(sample.findings[0].verdict, 'contradicted');
  assert.equal((await fetch(`${runPath}/samples/nonexistent`)).status, 404);
});
