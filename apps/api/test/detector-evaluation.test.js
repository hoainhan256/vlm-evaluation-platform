import assert from 'node:assert/strict';
import { once } from 'node:events';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { createApp } from '../src/app.js';
import { fixtureStore } from '../src/store.js';

test('D05 endpoint returns the local evaluation and explains when it is absent', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'vlm-d05-test-'));
  const detectorReportPath = join(dir, 'web-result.json');
  const detectorComparisonPath = join(dir, 'web-comparison.json');
  const server = createApp(fixtureStore(), null, { detectorReportPath, detectorComparisonPath }).listen(0, '127.0.0.1');
  try {
    await once(server, 'listening');
    const url = `http://127.0.0.1:${server.address().port}/api/detector-evaluation`;
    const missing = await fetch(url);
    assert.equal(missing.status, 404);
    assert.match((await missing.json()).error, /Chưa có kết quả D05/);
    const report = {
      d05_schema_version: '1.0',
      experiment: { experiment_id: 'test', ground_truth_sha256: 'review' },
      overall: { counts: { total_ground_truth: 1 } },
      per_sample_rows: [{ record_uid: 'a::b', sample_id: 'b', outcome: 'uncertain_on_false_premise' }],
    };
    await writeFile(detectorReportPath, JSON.stringify(report));
    const response = await fetch(url);
    assert.equal(response.status, 200);
    assert.equal(response.headers.get('cache-control'), 'no-store');
    assert.deepEqual(await response.json(), report);
    const after = { ...report, experiment: { ...report.experiment, experiment_id: 'after' } };
    await writeFile(detectorComparisonPath, JSON.stringify({
      baseline_experiment_id: 'test', ground_truth_sha256: 'stale-review', after,
    }));
    assert.deepEqual(await fetch(url).then((result) => result.json()), report);
    await writeFile(detectorComparisonPath, JSON.stringify({
      baseline_experiment_id: 'test', ground_truth_sha256: 'review', after,
    }));
    assert.deepEqual((await fetch(url).then((result) => result.json())).after, after);
  } finally {
    server.close();
    await rm(dir, { recursive: true, force: true });
  }
});
