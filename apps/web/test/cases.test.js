import assert from 'node:assert/strict';
import { test } from 'node:test';
import {
  caseState,
  filterCases,
  pickDefaultCase,
  summarizeCases,
  toCase,
} from '../src/lib/cases.js';

const base = {
  sample_id: 's1',
  question: 'q',
  image_ref: null,
  reference: null,
  metadata: {},
  status: 'completed',
  response: 'a',
  evaluation: null,
  findings: [],
};

test('ưu tiên contradicted khi có nhiều finding', () => {
  const item = toCase({
    ...base,
    findings: [
      { detector_id: 'd', claim: 'c', verdict: 'supported', evidence: 'e' },
      { detector_id: 'd', claim: 'c', verdict: 'contradicted', evidence: 'e' },
    ],
  });
  assert.equal(item.verdict, 'contradicted');
});

test('phân biệt chưa kiểm tra với lỗi kỹ thuật', () => {
  assert.equal(caseState(toCase(base)), 'no-findings');
  assert.equal(
    caseState(toCase({ ...base, status: 'failed', response: null })),
    'failed',
  );
  assert.equal(
    caseState(toCase({ ...base, status: 'running', response: null })),
    'pending',
  );
});

test('phân biệt chưa có câu trả lời và finding uncertain', () => {
  assert.equal(
    caseState(toCase({ ...base, response: null })),
    'no-response',
  );

  const item = toCase({
    ...base,
    findings: [
      { detector_id: 'd', claim: 'c', verdict: 'uncertain', evidence: 'e' },
    ],
  });
  assert.equal(item.verdict, 'uncertain');
  assert.equal(caseState(item), 'decided');
});

test('failed không lẫn với unchecked khi lọc và đếm', () => {
  const failed = toCase({
    ...base,
    sample_id: 'f',
    status: 'failed',
    response: null,
    error: 'boom',
  });
  const unchecked = toCase({ ...base, sample_id: 'u' });

  assert.deepEqual(
    filterCases([failed, unchecked], 'failed').map((item) => item.sample_id),
    ['f'],
  );
  assert.deepEqual(
    filterCases([failed, unchecked], 'unchecked').map((item) => item.sample_id),
    ['u'],
  );
  assert.deepEqual(summarizeCases([failed, unchecked]), {
    total: 2,
    contradicted: 0,
    uncertain: 0,
    supported: 0,
    unchecked: 1,
    failed: 1,
  });
});

test('lọc và đếm theo verdict', () => {
  const cases = [
    toCase({
      ...base,
      sample_id: 'a',
      findings: [
        { detector_id: 'd', claim: 'c', verdict: 'contradicted', evidence: 'e' },
      ],
    }),
    toCase({ ...base, sample_id: 'b' }),
  ];
  assert.equal(filterCases(cases, 'contradicted').length, 1);
  assert.equal(summarizeCases(cases).unchecked, 1);
  assert.equal(pickDefaultCase(cases), 'a');
});

test('Tri-Jury v1 phân loại nhị phân dứt khoát và tách lỗi API khỏi chưa kết luận', () => {
  const cleanTieBreak = toCase({
    ...base,
    sample_id: 'c1',
    metadata: {
      mmhal_audit: {
        outcome: 'supported',
        errors: [],
        jury: { route: 'tie_break_clean', final_flag: false, tiebreaker_invoked: true },
      },
    },
    findings: [
      { detector_id: 'mmhal-tri-jury-api-v1', claim: 'c', verdict: 'uncertain', evidence: 'dissent' },
    ],
  });
  const hall = toCase({
    ...base,
    sample_id: 'h1',
    metadata: {
      mmhal_audit: {
        outcome: 'regional',
        errors: [],
        jury: { route: 'agree_flag', final_flag: true, tiebreaker_invoked: false },
      },
    },
    findings: [
      { detector_id: 'mmhal-tri-jury-api-v1', claim: 'c', verdict: 'contradicted', evidence: 'bad' },
    ],
  });
  const api404 = toCase({
    ...base,
    sample_id: 'e1',
    metadata: {
      mmhal_audit: {
        outcome: 'limited',
        errors: ['gemma4: APIRequestError: API lỗi HTTP 404 (gemini-2.5-flash)'],
        jury: { route: 'tie_break_clean', final_flag: false, tiebreaker_invoked: true },
      },
    },
    findings: [
      { detector_id: 'mmhal-tri-jury-api-v1', claim: 'c', verdict: 'uncertain', evidence: 'stale' },
    ],
  });

  assert.equal(cleanTieBreak.verdict, 'supported');
  assert.equal(hall.verdict, 'contradicted');
  assert.equal(api404.verdict, null);
  assert.match(api404.detection_error, /HTTP 404/);
  assert.equal(caseState(api404), 'failed');
  assert.deepEqual(summarizeCases([cleanTieBreak, hall, api404]), {
    total: 3,
    contradicted: 1,
    uncertain: 0,
    supported: 1,
    unchecked: 0,
    failed: 1,
  });
});
