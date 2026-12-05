import assert from 'node:assert/strict';
import { test } from 'node:test';
import { describeSelection, formatPositions, parsePositionList, validateScope } from '../src/benchmark/selection.js';

test('parsePositionList đọc số, khoảng, loại trùng và sắp xếp', () => {
  assert.deepEqual(parsePositionList('9, 1-3, 2, 12-13', 20), { positions: [1, 2, 3, 9, 12, 13], error: null });
  assert.deepEqual(parsePositionList(' 5 ', 5).positions, [5]);
});

test('parsePositionList báo lỗi rõ ràng', () => {
  assert.match(parsePositionList('', 10).error, /ít nhất một/);
  assert.match(parsePositionList('1,,2', 10).error, /thừa/);
  assert.match(parsePositionList('abc', 10).error, /"abc" không hợp lệ/);
  assert.match(parsePositionList('7-3', 10).error, /bị ngược/);
  assert.match(parsePositionList('0', 10).error, /ngoài phạm vi/);
  assert.match(parsePositionList('5-11', 10).error, /ngoài phạm vi/);
  assert.match(parsePositionList('-3', 10).error, /không hợp lệ/);
});

test('validateScope: N mẫu đầu tiên và biên', () => {
  const ok = validateScope({ mode: 'first', count: '5' }, 96);
  assert.equal(ok.ok, true);
  assert.deepEqual(ok.positions, [1, 2, 3, 4, 5]);
  assert.deepEqual(ok.selection, { mode: 'first', count: 5 });
  assert.equal(validateScope({ mode: 'first', count: '96' }, 96).ok, true);
  for (const bad of ['0', '97', '', '2.5', 'abc', '-1']) {
    const result = validateScope({ mode: 'first', count: bad }, 96);
    assert.equal(result.ok, false, `count=${bad}`);
    assert.ok(result.errors.count);
    assert.deepEqual(result.positions, []);
  }
});

test('validateScope: ngẫu nhiên có seed lặp lại được, không trùng, trong phạm vi', () => {
  const a = validateScope({ mode: 'random', count: '10', seed: '7' }, 96);
  const b = validateScope({ mode: 'random', count: '10', seed: '7' }, 96);
  const c = validateScope({ mode: 'random', count: '10', seed: '8' }, 96);
  assert.deepEqual(a.positions, b.positions);
  assert.notDeepEqual(a.positions, c.positions);
  assert.equal(new Set(a.positions).size, 10);
  assert.ok(a.positions.every((p) => p >= 1 && p <= 96));
  assert.deepEqual(a.positions, [...a.positions].sort((x, y) => x - y));
  assert.deepEqual(a.selection, { mode: 'random', count: 10, seed: 7 });
  assert.equal(validateScope({ mode: 'random', count: '96', seed: '1' }, 96).positions.length, 96);
  assert.ok(validateScope({ mode: 'random', count: '5', seed: '-1' }, 96).errors.seed);
  assert.ok(validateScope({ mode: 'random', count: '5', seed: '' }, 96).errors.seed);
});

test('validateScope: khoảng vị trí', () => {
  assert.deepEqual(validateScope({ mode: 'range', start: '3', end: '6' }, 10).positions, [3, 4, 5, 6]);
  assert.equal(validateScope({ mode: 'range', start: '4', end: '4' }, 10).positions.length, 1);
  assert.ok(validateScope({ mode: 'range', start: '6', end: '3' }, 10).errors.end);
  assert.ok(validateScope({ mode: 'range', start: '0', end: '3' }, 10).errors.start);
  assert.ok(validateScope({ mode: 'range', start: '1', end: '11' }, 10).errors.end);
});

test('validateScope: danh sách và toàn bộ', () => {
  const list = validateScope({ mode: 'list', text: '1-3, 8' }, 10);
  assert.deepEqual(list.positions, [1, 2, 3, 8]);
  assert.deepEqual(list.selection, { mode: 'list', positions: [1, 2, 3, 8] });
  assert.ok(validateScope({ mode: 'list', text: '11' }, 10).errors.text);
  const all = validateScope({ mode: 'all' }, 4);
  assert.deepEqual(all.positions, [1, 2, 3, 4]);
});

test('validateScope: chưa có dataset hoặc chế độ lạ thì không hợp lệ', () => {
  assert.equal(validateScope({ mode: 'first', count: '1' }, 0).ok, false);
  assert.ok(validateScope({ mode: 'xyz' }, 10).errors.mode);
});

test('formatPositions và describeSelection', () => {
  assert.equal(formatPositions([1, 2, 3, 5, 7, 8]), '1–3, 5, 7–8');
  assert.equal(formatPositions([]), '');
  assert.match(formatPositions([1, 3, 5, 7, 9, 11, 13, 15, 17, 19], 3), /… \(\+7 nhóm\)/);
  assert.equal(describeSelection({ mode: 'first', count: 5 }, 96), '5 mẫu đầu tiên');
  assert.equal(describeSelection({ mode: 'random', count: 5, seed: 3 }, 96), '5 mẫu ngẫu nhiên (seed 3)');
  assert.equal(describeSelection({ mode: 'range', start: 2, end: 9 }, 96), 'Vị trí 2–9');
  assert.equal(describeSelection({ mode: 'all' }, 96), 'Toàn bộ 96 mẫu');
  assert.equal(describeSelection(null, 96), '');
});
