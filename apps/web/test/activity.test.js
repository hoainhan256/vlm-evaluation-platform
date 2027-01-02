import assert from 'node:assert/strict';
import test from 'node:test';
import {
  estimateTaskEta,
  formatElapsed,
  formatEta,
  formatSpeed,
  getActivityControlTargetId,
  getActivityPhaseLabel,
  getActivityProgress,
  getActivityResumeUrl,
  getActivityStopUrl,
  getActivityTargetHref,
  isViewingActivityTask,
  resetEtaHistory,
} from '../src/lib/activity.js';

test('formatElapsed formats seconds, minutes, and hours in Vietnamese', () => {
  const base = Date.parse('2026-12-30T07:00:00Z');
  assert.equal(formatElapsed('2026-12-30T06:59:15Z', base), '45 giây');
  assert.equal(formatElapsed('2026-12-30T06:57:52Z', base), '2 phút 08 giây');
  assert.equal(formatElapsed('2026-12-30T05:54:10Z', base), '1 giờ 05 phút');
  assert.equal(formatElapsed('invalid', base), '');
  assert.equal(formatElapsed(null, base), '');
});

test('getActivityProgress switches to indeterminate when 0 completed', () => {
  assert.deepEqual(getActivityProgress({ completed: 0, total: 80 }), {
    total: 80, completed: 0, percent: 0, indeterminate: true,
  });
  assert.deepEqual(getActivityProgress({ completed: 16, total: 80 }), {
    total: 80, completed: 16, percent: 20, indeterminate: false,
  });
});

test('getActivityTargetHref and isViewingActivityTask point to exact run/job page', () => {
  const detectTask = {
    kind: 'detect',
    route: 'detect',
    run_id: 'web-0451499f-46cc-489f-a9c7-b3462a285307',
    completed: 0,
    total: 80,
  };
  assert.equal(
    getActivityTargetHref(detectTask),
    '?run=web-0451499f-46cc-489f-a9c7-b3462a285307#/detect',
  );
  assert.equal(
    isViewingActivityTask(detectTask, {
      currentView: 'detect',
      currentRunId: 'web-0451499f-46cc-489f-a9c7-b3462a285307',
    }),
    true,
  );
  assert.equal(
    isViewingActivityTask(detectTask, { currentView: 'results', currentRunId: detectTask.run_id }),
    false,
  );

  const judgeTask = {
    kind: 'judge',
    route: 'monitor',
    run_id: 'web-aaa',
    job_id: 'judge-1',
    monitor_job_id: 'infer-99',
  };
  assert.equal(getActivityTargetHref(judgeTask), '#/monitor/infer-99');
  assert.equal(
    isViewingActivityTask(judgeTask, { currentView: 'monitor', currentParam: 'infer-99' }),
    true,
  );
  assert.equal(
    isViewingActivityTask(judgeTask, { currentView: 'monitor', currentParam: 'other' }),
    false,
  );
});

test('getActivityPhaseLabel explains loading state clearly', () => {
  assert.match(getActivityPhaseLabel({ kind: 'detect', status: 'running', completed: 0, total: 80 }), /nạp mô hình/);
  assert.match(getActivityPhaseLabel({ kind: 'detect', status: 'running', completed: 8, total: 80 }), /còn lại/);
  assert.match(getActivityPhaseLabel({ kind: 'infer', status: 'queued', completed: 0, total: 5 }), /xếp hàng/);
  assert.match(getActivityPhaseLabel({ kind: 'judge', status: 'running', completed: 0, total: 10 }), /rubric/);
  assert.match(getActivityPhaseLabel({ kind: 'detect', status: 'paused', completed: 4, total: 80 }), /tạm ngưng/);
  assert.equal(getActivityProgress({ status: 'paused', completed: 0, total: 80 }).indeterminate, false);
});

test('stop/resume URL helpers map judge to run_id and detect/infer to job_id', () => {
  const detect = { kind: 'detect', job_id: 'j-1', run_id: 'r-1' };
  const judge = { kind: 'judge', job_id: 'jg-2', run_id: 'r-2' };
  assert.equal(getActivityControlTargetId(detect), 'j-1');
  assert.equal(getActivityControlTargetId(judge), 'r-2');
  assert.equal(getActivityStopUrl('detect', getActivityControlTargetId(detect)), '/api/activity/detect/j-1/stop');
  assert.equal(getActivityResumeUrl('judge', getActivityControlTargetId(judge)), '/api/activity/judge/r-2/resume');
});

test('estimateTaskEta predicts full-run completion time without model-load warmup bias', () => {
  resetEtaHistory();
  assert.equal(formatEta(5000), '< 10 giây');
  assert.equal(formatEta(45_000), '~45 giây');
  assert.equal(formatEta(18 * 60_000), '~18 phút');
  assert.equal(formatEta(75 * 60_000), '~1 giờ 15 phút');
  assert.equal(formatSpeed(2000), '~2,0 giây/mẫu');

  const t0 = Date.parse('2027-01-02T10:00:00Z');
  // Waiting on Kaggle GPU queue
  const queued = estimateTaskEta({
    taskKey: 'job-kaggle', completed: 0, total: 951, startedAt: t0, nowMs: t0 + 600_000, phase: 'kaggle_queued', status: 'running',
  });
  assert.equal(queued.state, 'waiting');

  // Calibrating before first sample completes
  const calib = estimateTaskEta({
    taskKey: 'job-colab', completed: 0, total: 951, startedAt: t0, nowMs: t0 + 60_000, phase: 'cloud_inference', status: 'running',
  });
  assert.equal(calib.state, 'calibrating');

  // Batch 1 completes after 120s model load + 16s for 8 samples (preliminary fallback)
  const firstBatch = estimateTaskEta({
    taskKey: 'job-colab', completed: 8, total: 951, startedAt: t0, nowMs: t0 + 136_000, phase: 'cloud_inference', status: 'running',
  });
  assert.equal(firstBatch.state, 'ready');
  assert.equal(firstBatch.preliminary, true);

  // Batch 2 completes 16s later (16 samples total -> true speed = 2.0s/sample, ignoring the 120s model-load warmup!)
  const steady = estimateTaskEta({
    taskKey: 'job-colab', completed: 16, total: 951, startedAt: t0, nowMs: t0 + 152_000, phase: 'cloud_inference', status: 'running',
  });
  assert.equal(steady.state, 'ready');
  assert.equal(steady.preliminary, false);
  // 935 remaining * 2s = 1870s (~31 phút), NOT ~4.5 hours!
  assert.ok(steady.remainingMs >= 1_800_000 && steady.remainingMs <= 1_900_000, `Unexpected ETA ms: ${steady.remainingMs}`);
  assert.equal(steady.short, 'Còn ~31 phút');
  assert.match(steady.finishAtText, /^\d{2}:\d{2}$/);
  assert.equal(steady.speedText, '~2,0 giây/mẫu');
  resetEtaHistory();
});
