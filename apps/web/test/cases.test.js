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
