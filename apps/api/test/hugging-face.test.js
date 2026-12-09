import assert from 'node:assert/strict';
import { once } from 'node:events';
import { test } from 'node:test';
import { createApp } from '../src/app.js';
import { fixtureStore } from '../src/store.js';

test('Hub preflight checks real column types, labels and model capabilities before a job is created', async (t) => {
  const revision = 'a'.repeat(40);
  const calls = [];
  const fixtureImage = { src: 'https://example.test/preview.jpg' };
  const features = [
    { name: 'photo', type: { _type: 'Image' } },
    { name: 'prompt', type: { dtype: 'string', _type: 'Value' } },
    { name: 'answer', type: { _type: 'ClassLabel', names: ['no', 'yes'] } },
    { name: 'tags', type: { _type: 'List', feature: { dtype: 'string', _type: 'Value' } } },
  ];
  let label = 1;
  let image = fixtureImage;
  const hubFetch = async (url) => {
    calls.push(url);
    if (url.pathname === '/api/models') return Response.json([{ id: 'org/vlm' }]);
    if (url.pathname === '/api/models/org/vlm') {
      assert.deepEqual(url.searchParams.getAll('expand[]'), ['sha', 'pipeline_tag', 'library_name', 'gated', 'private', 'siblings']);
      return Response.json({ sha: revision, pipeline_tag: 'image-text-to-text', library_name: 'transformers',
        siblings: [{ rfilename: 'model.safetensors' }] });
    }
    if (url.pathname === '/api/models/org/text') return Response.json({ sha: revision, pipeline_tag: 'text-generation', library_name: 'transformers' });
    if (url.pathname === '/api/models/org/closed') return Response.json({ sha: revision, gated: 'manual' });
    if (url.pathname === '/api/datasets/org/visual') return Response.json({ sha: revision });
    if (url.pathname === '/splits') {
      if (url.searchParams.get('dataset') === 'org/script') return new Response(null, { status: 501 });
      return Response.json({ splits: [{ config: 'default', split: 'test' }] });
    }
    if (url.pathname === '/rows') {
      assert.equal(url.searchParams.get('length'), '5');
      return Response.json({ features, rows: [{ row_idx: 0, row: { photo: image, prompt: 'Is there a cat?', answer: label, tags: ['cat'] } }] });
    }
    throw new Error(`Unexpected URL ${url}`);
  };
  const server = createApp(fixtureStore(), null, { hubFetch }).listen(0, '127.0.0.1');
  t.after(() => server.close());
  await once(server, 'listening');
  const api = `http://127.0.0.1:${server.address().port}/api/hugging-face`;
  const get = (path) => fetch(api + path).then((response) => response.json());
  const body = {
    model: 'https://huggingface.co/org/vlm', dataset: 'org/visual', config: 'default', split: 'test',
    protocol: 'yes-no', columns: { image: 'photo', question: 'prompt', reference: 'answer' },
  };
  const check = (overrides) => fetch(api + '/check', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...body, ...overrides }),
  });

  assert.deepEqual(await get('/search?kind=model&q=vlm'), { repos: ['org/vlm'] });
  assert.deepEqual(await get('/splits?dataset=org%2Fvisual'), { dataset: 'org/visual', splits: [{ config: 'default', split: 'test' }] });
  const preview = await get('/preview?dataset=org%2Fvisual&config=default&split=test');
  assert.deepEqual(preview.columns.map(({ kind }) => kind), ['image', 'text', 'label', 'text-list']);
  const valid = await (await check()).json();
  assert.equal(valid.compatible, true);
  assert.equal(valid.model.revision, revision);
  assert.equal(valid.dataset.revision, revision);
  assert.equal((await check({ model: 'org/closed' })).status, 422);

  const wrong = await (await check({ model: 'org/text', columns: { ...body.columns, image: 'prompt' } })).json();
  assert.equal(wrong.compatible, false);
  assert.ok(wrong.errors.some((error) => error.includes('tác vụ')));
  assert.ok(wrong.errors.some((error) => error.includes('kiểu dữ liệu')));
  label = 2;
  image = null;
  const badRows = await (await check()).json();
  assert.equal(badRows.compatible, false);
  assert.equal(badRows.errors.filter((error) => error.startsWith('Dòng xem trước')).length, 2);
  const mmhal = await (await check({ protocol: 'mmhal', columns: { image: 'photo', question: 'prompt', reference: 'answer' } })).json();
  assert.ok(mmhal.errors.some((error) => error.includes('nhãn nội dung ảnh')));

  const previousCalls = calls.length;
  assert.equal((await check({ model: 'https://example.test/org/vlm' })).status, 400);
  assert.equal(calls.length, previousCalls);
  const noViewer = await fetch(api + '/splits?dataset=org%2Fscript');
  assert.equal(noViewer.status, 422);
  assert.match((await noViewer.json()).error, /cấu hình có sẵn/);
});
