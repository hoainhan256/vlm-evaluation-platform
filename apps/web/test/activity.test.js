import assert from 'node:assert/strict';
import test from 'node:test';
import {
  formatElapsed,
  getActivityControlTargetId,
  getActivityPhaseLabel,
  getActivityProgress,
  getActivityResumeUrl,
  getActivityStopUrl,
  getActivityTargetHref,
  isViewingActivityTask,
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
