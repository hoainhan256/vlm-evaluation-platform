import { test } from 'node:test';
import assert from 'node:assert/strict';
import { checkReferences } from '../src/protocol-detect.js';
import { canDetect } from '../src/pilot-detect.js';

const sample = (protocol, response, reference, metadata = {}) => ({
  sample_id: 'a', question: protocol === 'pope' ? 'Is there a bus in the image?' : 'Is it correct?', status: 'completed', response, reference, metadata: { hub_protocol: protocol, ...metadata },
});
const check = (...samples) => checkReferences({ samples }, ['a']).rows[0].findings[0];

test('POPE separates false positives, omissions, invalid and matches', () => {
  assert.equal(check(sample('pope', 'Yes.', 'no')).verdict, 'contradicted');
  assert.match(check(sample('pope', 'NO', 'yes')).detector_id, /omission$/);
  assert.equal(check(sample('pope', 'yes', 'yes')).verdict, 'supported');
  assert.match(check(sample('pope', 'yes or no', 'no')).detector_id, /invalid$/);
  assert.equal(check(sample('yes-no', 'Yes!', 'no')).verdict, 'uncertain');
});

test('HallusionBench checks an unselected paired modified image and excludes text or unrelated groups', () => {
  const a = sample('hallusionbench', 'Yes.', '0', { pair_key: 'group', figure_id: '1', visual_input: '2' });
  const b = { ...sample('hallusionbench', 'Yes, it is.', '1',
    { pair_key: 'group', figure_id: '0', visual_input: '1' }), sample_id: 'peer' };
  assert.equal(check(a, b).verdict, 'contradicted');
  assert.match(check(a, b).evidence, /peer/);
  for (const changes of [{ visual_input: '0' }, { figure_id: '1' }, { pair_key: 'other' }]) {
    assert.equal(check(a, { ...b, metadata: { ...b.metadata, ...changes } }).verdict, 'uncertain');
  }
  assert.equal(check(a).verdict, 'uncertain');
  assert.equal(check(a, { ...b, response: 'yes or no' }).verdict, 'uncertain');
});

test('MMMU-Pro unknown cause for wrong choice and no image required', () => {
  const a = sample('mmmu-pro', 'Answer: (B)', 'A', { options: ['first', 'second'] });
  assert.equal(canDetect({ source: 'worker', dataset: {}, samples: [a] }), true);
  assert.equal(check(a).verdict, 'uncertain');
  assert.match(check(a).evidence, /second/);
  assert.match(check({ ...a, response: 'C' }).detector_id, /invalid$/);
  assert.equal(check({ ...a, response: 'A.' }).verdict, 'supported');
});
