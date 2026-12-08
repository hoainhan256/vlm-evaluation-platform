import assert from 'node:assert/strict';
import { test } from 'node:test';
import { DATASETS, MODELS, findDataset, positionOfSampleId, sampleIdFor } from '../src/benchmark/catalog.js';
import { formatDateTime, formatDuration, formatMetric, toMs } from '../src/benchmark/format.js';
import { bucketStatuses, buildJobPayload, buildRetryPayload, isActive, summarizeProgress } from '../src/benchmark/jobs.js';

test('mã mẫu fixture khớp hai chiều và từ chối mã sai', () => {
  const mmhal = findDataset('mmhal');
  assert.equal(sampleIdFor(mmhal, 1), 'mmhal-000');
  assert.equal(sampleIdFor(mmhal, 7), 'mmhal-006');
  assert.equal(positionOfSampleId(mmhal, 'mmhal-006'), 7);
  assert.equal(positionOfSampleId(mmhal, 'mmhal-095'), 96);
  for (const bad of ['mmhal-096', 'mmhal-097', 'mmhal-7', 'pope-0007', 'mmhal-007 ', '', null]) {
    assert.equal(positionOfSampleId(mmhal, bad), null, String(bad));
  }
  const configured = { ...mmhal, total: 2, sample_ids: ['mmhal-official-a', 'mmhal-009'] };
  assert.equal(sampleIdFor(configured, 1), 'mmhal-official-a');
  assert.equal(positionOfSampleId(configured, 'mmhal-009'), 2);
  assert.equal(positionOfSampleId(configured, 'mmhal-000'), null);
  assert.equal(sampleIdFor(findDataset('pope'), 12), 'pope-0012');
});

test('danh mục fixture nhất quán', () => {
  assert.equal(new Set(MODELS.map((m) => m.id)).size, MODELS.length);
  assert.equal(new Set(DATASETS.map((d) => d.id)).size, DATASETS.length);
  assert.equal(findDataset('mmhal').total, 96);
  assert.ok(MODELS.some((m) => m.kind === 'local' && m.availability === 'ready'));
  assert.ok(MODELS.some((m) => m.availability === 'not_installed'));
});

test('buildJobPayload và buildRetryPayload', () => {
  const model = MODELS[0];
  const dataset = findDataset('mmhal');
  const payload = buildJobPayload({ model, dataset, selection: { mode: 'first', count: 2 }, positions: [1, 2] });
  assert.deepEqual(payload, {
    kind: 'infer',
    config: { model_id: model.id, dataset_id: 'mmhal' },
    selection: { mode: 'first', count: 2 },
    sample_ids: ['mmhal-000', 'mmhal-001'],
  });
  assert.deepEqual(buildRetryPayload({ runId: 'run-0001', sampleIds: ['a'] }), { kind: 'infer', run_id: 'run-0001', sample_ids: ['a'] });
});

test('summarizeProgress và isActive', () => {
  assert.deepEqual(summarizeProgress({ requested: 10, outputs: 4, failed: 2, running: 1 }), {
    requested: 10, outputs: 4, failed: 2, running: 1, queued: 3, finished: 6, percent: 60,
  });
  assert.equal(summarizeProgress(undefined).percent, 0);
  assert.equal(summarizeProgress({ requested: 0, outputs: 0 }).percent, 0);
  assert.equal(isActive('queued'), true);
  assert.equal(isActive('running'), true);
  assert.equal(isActive('completed'), false);
  assert.equal(isActive('failed'), false);
});

test('bucketStatuses: một ô mỗi mẫu khi ít, gom nhóm khi nhiều, giữ ô lỗi', () => {
  const few = bucketStatuses(['completed', 'running', 'queued', 'failed']);
  assert.deepEqual(few.map((c) => c.status), ['completed', 'running', 'queued', 'failed']);
  assert.deepEqual(bucketStatuses([]), []);

  const many = Array.from({ length: 1000 }, () => 'completed');
  many[503] = 'failed';
  const cells = bucketStatuses(many, 100);
  assert.ok(cells.length <= 100);
  assert.equal(cells.reduce((sum, c) => sum + c.count, 0), 1000);
  assert.equal(cells.filter((c) => c.status === 'failed').length, 1);
  const failedCell = cells.find((c) => c.status === 'failed');
  assert.ok(failedCell.from <= 504 && failedCell.to >= 504);

  assert.equal(bucketStatuses(['completed', 'queued'], 1)[0].status, 'running');
  assert.equal(bucketStatuses(['queued', 'queued'], 1)[0].status, 'queued');
});

test('formatDuration và formatMetric', () => {
  assert.equal(formatDuration(400), '< 1 giây');
  assert.equal(formatDuration(65_000), '1 phút 5 giây');
  assert.equal(formatDuration(3_600_000 + 120_000), '1 giờ 2 phút');
  assert.equal(formatDuration(null), '—');
  assert.match(formatMetric({ unit: 'ratio', value: 0.3333333 }), /33,33\s?%/);
  assert.equal(formatMetric({ unit: 'score', value: 3, maximum: 6 }), '3 / 6');
  assert.equal(formatMetric({ unit: 'count', value: 315 }), '315');
});

test('formatDateTime theo dạng ngày/tháng giờ:phút:giây', () => {
  const ms = new Date(2026, 11, 4, 7, 5, 9).getTime();
  assert.equal(formatDateTime(ms), '04/12 07:05:09');
  assert.equal(formatDateTime(null), '—');
});

test('toMs nhận số, chuỗi ISO 8601 và từ chối giá trị không đọc được', () => {
  assert.equal(toMs(1000), 1000);
  assert.equal(toMs('2026-12-04T07:05:09.000Z'), Date.UTC(2026, 11, 4, 7, 5, 9));
  for (const bad of [null, undefined, '', 'không phải ngày', NaN]) assert.equal(toMs(bad), null);
  assert.equal(formatDateTime('không phải ngày'), '—');
  assert.equal(formatDateTime(new Date(2026, 11, 4, 7, 5, 9).toISOString()), '04/12 07:05:09');
});
