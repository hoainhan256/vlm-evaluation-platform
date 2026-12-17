import assert from 'node:assert/strict';
import { test } from 'node:test';
import { planFor } from '../../../shared/tasks.mjs';
import { checkReferences } from '../src/protocol-detect.js';
import { createPilotDetector } from '../src/pilot-detect.js';
import { createHash } from 'node:crypto';
import { readFile, mkdtemp, rm, mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { tmpdir } from 'node:os';

const sample = (question, reference = null, metadata = {}) => ({
  sample_id: 's', question, reference, response: 'Yes', metadata, status: 'completed',
});

test('classify by question semantics across languages, not by dataset', () => {
  for (const [q, tasks] of [
    ['How many cats?', ['count']], ['Có bao nhiêu xe?', ['count']],
    ['What color is the car?', ['attribute']], ['Where is the bird?', ['spatial']],
    ['What is written on the sign?', ['ocr']], ['Describe the image.', ['claims']],
    ['How many apples and what color are they?', ['count', 'attribute']],
    ['Trong ảnh có con mèo không?', ['existence']],
  ]) assert.deepEqual(planFor(sample(q)).tasks, tasks);
  for (const hub_protocol of ['inference', 'yes-no', 'unseen']) {
    const row = sample('Please answer yes or no. Is there a bus in the image?', 'no', { hub_protocol });
    assert.equal(checkReferences({ samples: [row] }, ['s']).rows[0].findings[0].verdict, 'contradicted');
  }
  for (const q of ['Is the cat sleeping?', 'Is there no bus?', 'Are there two buses?', 'Is there a bus behind a car?']) {
    assert.ok(!planFor(sample(q, 'no')).tasks.includes('existence'));
  }
});

test('one batch routes only open responses to vision and persists both outcomes', async () => {
  const root = await mkdtemp(join(tmpdir(), 'task-test-'));
  try {
    const metadata = { hub_protocol: 'inference' };
    const run = { run_id: 'r', source: 'worker', dataset: { id: 'unseen' }, samples: [
      sample('Is there a bus?', 'no', metadata),
      { ...sample('How many cats?', '2', metadata), sample_id: 'v', image_ref: 'img', response: '3' },
    ] };
    const bytes = Buffer.from(JSON.stringify(run));
    await mkdir(join(root, 'r'));
    await writeFile(join(root, 'r', 'run-bundle.json'), bytes);
    const detector = createPilotDetector({ root, invoke: async (args) => {
      assert.deepEqual(JSON.parse(await readFile(args.at(-1))), ['v']);
      assert.deepEqual(JSON.parse(await readFile(args[args.indexOf('--tasks') + 1])), { v: ['count'] });
      return JSON.stringify({ rows: [{ sample_id: 'v', findings: [] }], missing_inference_sample_ids: [] });
    } });
    await detector.execute({ run, bytes, fingerprint: createHash('sha256').update(bytes).digest('hex') }, ['v', 's']);
    const state = await detector.read(run);
    assert.equal(state.rows.length, 2);
    assert.equal(state.rows.find((r) => r.sample_id === 's').findings[0].verdict, 'contradicted');
    run.samples[0].question = 'Is the bus red?';
    assert.equal((await detector.read(run)).rows.length, 1);
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});
