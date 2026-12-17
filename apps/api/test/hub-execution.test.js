import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { once } from 'node:events';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { setTimeout as sleep } from 'node:timers/promises';
import { createApp } from '../src/app.js';
import { buildHubBundle } from '../src/hub-runner.js';
import { createLocalPilot } from '../src/pilot.js';
import { fixtureStore } from '../src/store.js';

const image = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a+uoAAAAASUVORK5CYII=', 'base64');
const imageHash = createHash('sha256').update(image).digest('hex');

function resultFor(bytes, patch = {}) {
  const spec = JSON.parse(bytes);
  return {
    run_id: spec.run_id,
    spec_sha256: createHash('sha256').update(bytes).digest('hex'),
    model: spec.model, dataset: spec.dataset, runtime: { device: 'fixture' },
    samples: spec.sample_ids.map((sample_id) => ({
      sample_id, question: 'Is there a cat?', reference: 'yes', metadata: {}, status: 'completed', response: 'Yes.',
    })),
    ...patch,
  };
}

test('foreign or incomplete remote results cannot be imported as a valid benchmark', () => {
  const spec = { run_id: 'web-1', model: { id: 'org/model' }, dataset: { id: 'org/data' }, sample_ids: ['a', 'b'], protocol: 'yes-no' };
  const bytes = Buffer.from(JSON.stringify(spec));
  const artifact = resultFor(bytes);
  assert.throws(() => buildHubBundle(spec, bytes, { ...artifact, spec_sha256: 'stale' }), /không khớp/);
  assert.throws(() => buildHubBundle(spec, bytes, { ...artifact, samples: [artifact.samples[0]] }), /số mẫu/);
  assert.throws(() => buildHubBundle(spec, bytes, { ...artifact, samples: [artifact.samples[0], artifact.samples[0]] }), /mã mẫu/);
  artifact.samples[1].response = 'An ambiguous answer';
  const bundle = buildHubBundle(spec, bytes, artifact);
  assert.equal(bundle.benchmark.metrics.find((metric) => metric.key === 'accuracy').value, 0.5);
  assert.equal(bundle.benchmark.metrics.find((metric) => metric.key === 'invalid').value, 1);
});

test('MMMU-Pro scores option letters and counts invalid outputs in the denominator', () => {
  const spec = { run_id: 'web-mmmu', model: { id: 'org/model' }, dataset: { id: 'MMMU/MMMU_Pro' },
    sample_ids: ['a', 'b', 'c'], protocol: 'mmmu-pro' };
  const bytes = Buffer.from(JSON.stringify(spec));
  const artifact = resultFor(bytes);
  for (const [index, response] of ['Answer: (b).', 'J', 'A'].entries()) {
    Object.assign(artifact.samples[index], { reference: 'B', response, metadata: { options: ['first', 'second'], image_count: 2 } });
  }
  const run = buildHubBundle(spec, bytes, artifact);
  assert.equal(run.benchmark.protocol, 'mmmu-pro-direct-v1');
  assert.equal(run.benchmark.evaluated_samples, 3);
  assert.equal(run.benchmark.metrics.find(({ key }) => key === 'accuracy').value, 1 / 3);
  assert.equal(run.benchmark.metrics.find(({ key }) => key === 'invalid').value, 1);
  assert.equal(run.samples[0].response, 'Answer: (b).');
  assert.equal(run.samples[1].evaluation.result.error_type, 'format_violation');
  assert.equal(run.samples[2].evaluation.result.is_correct, false);
});

test('Hub jobs produce Run Bundles through Local and the pinned Kaggle transport', async (t) => {
  const root = await mkdtemp(join(tmpdir(), 'vlm-hub-test-'));
  const store = { ...fixtureStore(), mode: 'mongo' };
  const model_revision = 'a'.repeat(40);
  const dataset_revision = 'b'.repeat(40);
  const hubFetch = async (url) => {
    if (url.pathname.startsWith('/api/models/')) {
      return Response.json({ sha: model_revision, pipeline_tag: 'image-text-to-text', library_name: 'transformers' });
    }
    if (url.pathname.startsWith('/api/datasets/')) return Response.json({ sha: dataset_revision });
    return Response.json({
      features: [
        { name: 'photo', type: { _type: 'Image' } },
        { name: 'prompt', type: { dtype: 'string' } },
        { name: 'answer', type: { dtype: 'string' } },
      ],
      rows: [{ row_idx: 0, row: { photo: { src: 'example' }, prompt: 'Is there a cat?', answer: 'yes' } }],
      num_rows_total: 1,
    });
  };
  let remoteSpec;
  let remoteName;
  let kaggleCanRun = false;
  const commands = [];
  const invoke = async (program, args) => {
    if (program === 'python-fixture') {
      assert.deepEqual(args.slice(0, 2), ['-m', 'worker.hub_benchmark']);
      const artifact = resultFor(await readFile(args[2]));
      artifact.samples[0].image_sha256 = imageHash;
      await writeFile(join(args[3], '..', 'hf-0000.png'), image);
      await writeFile(args[3], JSON.stringify(artifact));
      return { stdout: '' };
    }
    commands.push(args.slice(1, 3));
    if (args[1] === 'push') {
      const directory = args[3];
      const metadata = JSON.parse(await readFile(join(directory, 'kernel-metadata.json'), 'utf8'));
      remoteName = metadata.id;
      assert.equal(metadata.is_private, true);
      assert.equal(metadata.enable_gpu, true);
      const payload = JSON.parse(await readFile(join(directory, metadata.code_file), 'utf8'));
      const encoded = payload.cells[0].source.match(/"request\.json"\)\.write_bytes\(base64\.b64decode\("([^"]+)"/)[1];
      remoteSpec = Buffer.from(encoded, 'base64');
      return { stdout: 'Kernel version 2 successfully pushed.' };
    }
    assert.equal(args[2], `${remoteName}/2`);
    if (args[1] === 'status') {
      const status = kaggleCanRun ? 'COMPLETE' : 'QUEUED';
      return { stdout: `${remoteName}/2 has status "KernelWorkerStatus.${status}"` };
    }
    assert.equal(args[1], 'output');
    assert.match(args[6], /hf-/);
    const artifact = resultFor(remoteSpec);
    artifact.samples[0].image_sha256 = imageHash;
    await writeFile(join(args[4], 'hf-0000.png'), image);
    await writeFile(join(args[4], 'benchmark-result.json'), JSON.stringify(artifact));
    return { stdout: '' };
  };
  const pilot = await createLocalPilot(store, {
    VLM_HF_BENCHMARK: '1', VLM_ARTIFACT_ROOT: root, VLM_PYTHON: 'python-fixture',
    VLM_KAGGLE_USERNAME: 'tester', VLM_KAGGLE_CLI: 'kaggle-fixture', VLM_INFERENCE_TIMEOUT_MS: '10000',
    VLM_HUB_MAX_SAMPLES: '1',
  }, { invoke, hubFetch, pollMs: 5 });
  const server = createApp(store, pilot).listen(0, '127.0.0.1');
  t.after(async () => { await pilot.close(); await new Promise((done) => server.close(done)); await rm(root, { recursive: true, force: true }); });
  await once(server, 'listening');
  const api = `http://127.0.0.1:${server.address().port}/api`;
  const available = await fetch(api + '/hugging-face/execution').then((response) => response.json());
  assert.equal(available.max_samples, 1);
  const submit = (execution, override) => fetch(api + '/hugging-face/jobs', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      execution, count: 1, model: 'org/model', dataset: 'org/data', config: 'default', split: 'test',
      protocol: 'yes-no', columns: { image: 'photo', question: 'prompt', reference: 'answer' },
      model_revision, dataset_revision, ...override,
    }),
  });
  assert.equal((await submit('local', { model_revision: 'stale' })).status, 409);
  const overLimit = await submit('local', { count: 2 });
  assert.equal(overLimit.status, 400);
  assert.match((await overLimit.json()).error, /Giới hạn hệ thống/);
  const pastSplit = await submit('local', { offset: 1 });
  assert.equal(pastSplit.status, 422);
  assert.match((await pastSplit.json()).error, /Split chỉ còn 0 mẫu/);
  const getJob = (id) => fetch(api + '/jobs/' + id).then((r) => r.json());
  const remote = await submit('kaggle');
  assert.equal(remote.status, 201);
  const remoteJob = await remote.json();
  for (let i = 0; i < 80 && (await getJob(remoteJob.job_id)).phase !== 'kaggle_queued'; i += 1) await sleep(20);
  assert.equal((await getJob(remoteJob.job_id)).phase, 'kaggle_queued');
  for (const backend of ['local', 'kaggle']) {
    const response = backend === 'local' ? await submit('local') : null;
    if (response) assert.equal(response.status, 201);
    const created = response ? await response.json() : remoteJob;
    let job;
    for (let i = 0; i < 80; i += 1) {
      job = await getJob(created.job_id);
      if (job.status === 'completed' || job.status === 'failed') break;
      await sleep(20);
    }
    assert.equal(job.status, 'completed', job.error);
    assert.equal(job.progress.outputs, 1);
    const run = await fetch(api + '/runs/' + job.run_id).then((r) => r.json());
    assert.equal(run.benchmark.protocol, 'hub-yes-no-v1');
    assert.equal(run.samples[0].response, 'Yes.');
    assert.equal(run.samples[0].image_ref, 'hub-images/hf-0000.png');
    const preview = await fetch(api + '/runs/' + job.run_id + '/samples/hf-0000/image');
    assert.equal(preview.status, 200);
    assert.equal(preview.headers.get('Content-Type'), 'image/png');
    assert.deepEqual(Buffer.from(await preview.arrayBuffer()), image);
    const detect = await fetch(api + '/runs/' + job.run_id + '/detect');
    assert.equal(detect.status, 200);
    await writeFile(join(root, job.run_id, 'hub-images', 'hf-0000.png'), 'tampered');
    assert.equal((await fetch(api + '/runs/' + job.run_id + '/samples/hf-0000/image')).status, 404);
    if (backend === 'kaggle') assert.equal(job.kaggle_run.version, 2);
    if (backend === 'local') {
      assert.equal((await getJob(remoteJob.job_id)).phase, 'kaggle_queued');
      kaggleCanRun = true;
    }
  }
  assert.equal(commands.filter(([command]) => command === 'push').length, 1);
  assert.equal(commands.at(-1)[0], 'output');
});

test('custom Hub mappings preserve pairing and choice evidence', () => {
  for (const protocol of ['yes-no', 'inference']) {
    const paired = protocol === 'yes-no';
    const spec = { run_id: 'web-custom', model: { id: 'org/model' }, dataset: { id: 'org/custom' },
      sample_ids: ['a'], protocol, columns: paired ? { pairKey: 'group', figureId: 'view' } : { options: 'items' } };
    const bytes = Buffer.from(JSON.stringify(spec));
    const artifact = resultFor(bytes);
    const metadata = paired ? { pair_key: 'p', figure_id: '0' } : { options: ['first', 'second'] };
    Object.assign(artifact.samples[0], paired ? { metadata } : { metadata, reference: 'A', response: 'B' });
    const row = buildHubBundle(spec, bytes, artifact).samples[0];
    for (const [key, value] of Object.entries(metadata)) assert.deepEqual(row.metadata[key], value);
    artifact.samples[0].metadata = {};
    assert.throws(() => buildHubBundle(spec, bytes, artifact));
  }
});
