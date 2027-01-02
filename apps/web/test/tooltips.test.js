import assert from 'node:assert/strict';
import test from 'node:test';
import { classifyRunArchitecture } from '../../../shared/tasks.mjs';
import { TOOLTIPS } from '../src/lib/tooltips.js';

test('mọi mục tooltip hướng dẫn chọn đều có tiêu đề và tối thiểu 2 lựa chọn kèm hoàn cảnh sử dụng', () => {
  const entries = Object.entries(TOOLTIPS);
  assert.ok(entries.length >= 10);
  for (const [key, item] of entries) {
    assert.ok(item.label && item.label.trim().length > 0, `${key} thiếu label`);
    assert.ok(item.title && item.title.trim().length > 0, `${key} thiếu title`);
    assert.ok(Array.isArray(item.options) && item.options.length >= 2, `${key} cần >= 2 phương án so sánh`);
    for (const option of item.options) {
      assert.ok(option.name && option.name.trim().length > 0, `${key} có option thiếu name`);
      assert.ok(option.when && option.when.trim().length >= 20, `${key}.${option.name} thiếu mô tả khi nào nên chọn`);
    }
  }
});

test('classifyRunArchitecture phân tách đúng kiến trúc Tri-Jury v1, HallusionBench và Hệ thống cũ', () => {
  const triApi = classifyRunArchitecture({
    source: 'worker',
    dataset: { id: 'mmhal' },
    progress: { outputs: 96 },
    detector_ids: ['mmhal-tri-jury-api-v1'],
    detected_count: 16,
  });
  assert.equal(triApi.group, 'tri-jury');
  assert.equal(triApi.tone, 'tri-jury');
  assert.match(triApi.badge, /Tri-Jury v1 · API/);

  const triReady = classifyRunArchitecture({
    source: 'worker',
    dataset: { id: 'mmhal' },
    progress: { outputs: 3 },
    detector_ids: [],
    detected_count: 0,
  });
  assert.equal(triReady.group, 'tri-jury');
  assert.equal(triReady.tone, 'tri-jury-ready');

  const hbPaired = classifyRunArchitecture({
    source: 'worker',
    dataset: { id: 'hallusionbench' },
    progress: { outputs: 1129 },
    detector_ids: ['hallusion-detect-paired-v1'],
    detected_count: 1129,
  });
  assert.equal(hbPaired.group, 'hallusion');
  assert.equal(hbPaired.tone, 'hallusion');
  assert.match(hbPaired.badge, /HallusionBench · Cặp ảnh/);

  const hbReady = classifyRunArchitecture({
    source: 'worker',
    dataset: { id: 'lmms-lab-encoder/HallusionBench' },
    progress: { outputs: 10 },
    detector_ids: [],
    detected_count: 0,
  });
  assert.equal(hbReady.group, 'hallusion');
  assert.equal(hbReady.tone, 'hallusion-ready');

  const legacyTasks = classifyRunArchitecture({
    source: 'worker',
    dataset: { id: 'lmms-lab-encoder/POPE' },
    progress: { outputs: 100 },
    detector_ids: ['tasks-v1/existence/match'],
    detected_count: 100,
  });
  assert.equal(legacyTasks.group, 'legacy');
  assert.match(legacyTasks.badge, /Hệ thống cũ/);

  const legacyDemo = classifyRunArchitecture({
    source: 'synthetic_demo',
    dataset: { id: 'mmhal' },
    detector_ids: [],
    detected_count: 0,
  });
  assert.equal(legacyDemo.group, 'legacy');

  const unseenOpen = classifyRunArchitecture({
    source: 'worker',
    dataset: { id: 'openbmb/AMBER-generative' },
    progress: { outputs: 2 },
    samples: [
      { question: 'Describe this scene in detail.', image_ref: 'hub-images/hf-0000.png', reference: null, response: 'A red bus drives past a bakery.', metadata: { hub_protocol: 'inference' }, findings: [] },
      { question: 'What is next to the table?', image_ref: 'hub-images/hf-0001.png', reference: 'A wooden chair.', response: 'There is a wooden chair beside the table.', metadata: { hub_protocol: 'inference' }, findings: [] },
    ],
  });
  assert.equal(unseenOpen.group, 'tri-jury');
  assert.equal(unseenOpen.profile.auto_detected, true);
  assert.match(unseenOpen.badge, /Tự nhận diện/);

  const unseenPaired = classifyRunArchitecture({
    source: 'worker',
    dataset: { id: 'customorg/MMVP-Pairs' },
    progress: { outputs: 2 },
    samples: [
      { question: 'Is the clock showing 3:00?', image_ref: 'hub-images/hf-0000.png', reference: 'yes', response: 'Yes.', metadata: { pair_key: 'p1', hub_protocol: 'yes-no' }, findings: [] },
      { question: 'Is the clock showing 3:00?', image_ref: 'hub-images/hf-0001.png', reference: 'no', response: 'Yes.', metadata: { pair_key: 'p1', hub_protocol: 'yes-no' }, findings: [] },
    ],
  });
  assert.equal(unseenPaired.group, 'hallusion');
  assert.equal(unseenPaired.profile.auto_detected, true);
  assert.match(unseenPaired.badge, /Tự nhận diện/);
});
