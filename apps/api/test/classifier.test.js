import assert from 'node:assert/strict';
import { performance } from 'node:perf_hooks';
import { test } from 'node:test';
import {
  classifyDataset,
  classifyRun,
  classifySample,
  classifyDatasetType,
  datasetClassificationLabel,
  DATASET_LABELS,
} from '../../../shared/dataset-classifier.mjs';

function hallusionSamples(count = 6) {
  return Array.from({ length: count }, (_, index) => ({
    sample_id: `hb-VD-ocr-s${index}-f${index}-q1-v${index % 3 === 0 ? 0 : 1}`,
    question: index % 2 === 0 ? 'Is there a red label on the image?' : 'What is written on the sign?',
    image_ref: index % 3 === 0 ? null : `datasets/hallusionbench/images/VD/ocr/${index}.png`,
    metadata: {
      pair_key: `VD-ocr-s${index}-q1`,
      set_id: `s${index}`,
      category: index % 2 === 0 ? 'VD' : 'VS',
      visual_input: index % 3 === 0 ? 0 : 1,
      figure_id: `f${index}`,
    },
  }));
}

function mmhalSamples(count = 4) {
  return Array.from({ length: count }, (_, index) => ({
    sample_id: `mmhal-${index}`,
    question: 'How many dogs are on the beach?',
    image_ref: `datasets/mmhal/images/${index}.png`,
    metadata: {
      question_type: 'count',
      question_topic: 'animal',
      image_id: `img-${index}`,
      image_content: ['dog', 'beach'],
    },
  }));
}

function popeSamples(count = 5) {
  return Array.from({ length: count }, (_, index) => ({
    sample_id: `pope-${index}`,
    question: 'Is there a cat in the image?',
    image_ref: `datasets/pope/images/${index}.jpg`,
    metadata: { strategy: 'adversarial', question_id: index, image_name: `${index}.jpg` },
  }));
}

test('classifies HallusionBench from structural metadata without GT', () => {
  const result = classifyDataset({ dataset: { id: 'lmms-lab-encoder/hallusionbench' }, samples: hallusionSamples() });
  assert.equal(result.id, 'hallusionbench');
  assert.equal(result.benchmark, 'hallusionbench');
  assert.equal(result.type, 'hallusionbench');
  assert.equal(result.label, DATASET_LABELS.hallusionbench);
  assert.equal(result.response_mode, 'binary');
  assert.ok(result.confidence > 0.5);
  assert.ok(result.reasons.includes('paired_metadata_category_set_id_pair_key'));
  assert.equal(result.inspected_samples, 6);
});

test('classifies MMHal and POPE runs and exposes aliases', () => {
  const mmhal = classifyRun({ dataset: { id: 'mmhal' }, samples: mmhalSamples() });
  assert.equal(mmhal.id, 'mmhal');
  assert.equal(mmhal.response_mode, 'open_ended');

  const pope = classifyDataset({ dataset: { id: 'pope' }, samples: popeSamples() });
  assert.equal(pope.id, 'pope');
  assert.equal(pope.response_mode, 'binary');

  assert.equal(classifyDatasetType({ dataset: { id: 'mmhal' }, samples: mmhalSamples() }), 'mmhal');
  assert.ok(datasetClassificationLabel(mmhal).includes('MMHal'));
  assert.equal(classifySample(hallusionSamples(1)[0]).benchmark, 'hallusionbench');
});

test('classifies generic runs by observable answer format only', () => {
  const choice = classifyDataset([
    { question: 'Which animal is shown?\nA. cat\nB. dog', metadata: { options: ['cat', 'dog'] } },
    { question: 'Choose one:\nA. red\nB. blue', metadata: { options: ['red', 'blue'] } },
  ]);
  assert.equal(choice.id, 'generic');
  assert.equal(choice.response_mode, 'choice');

  const binary = classifyDataset([
    { question: 'Is the sky blue?', image_ref: 'x.png' },
    { question: 'Are there two cups?', image_ref: 'y.png' },
  ]);
  assert.equal(binary.response_mode, 'binary');

  const open = classifyDataset([
    { question: 'Describe what happens in the picture.', image_ref: 'x.png' },
    { question: 'Explain the mood of the scene.', image_ref: 'y.png' },
  ]);
  assert.equal(open.response_mode, 'open_ended');
  assert.equal(classifyDataset([]).sample_count, 0);
});

test('classification is independent of ground-truth fields', () => {
  const base = hallusionSamples();
  const withGt = base.map((sample, index) => ({
    ...sample,
    reference: index % 2 ? 'yes' : 'no',
    metadata: { ...sample.metadata, gt_answer: index % 2 ? '1' : '0', label: 'changed' },
  }));
  assert.deepEqual(classifyDataset(base), classifyDataset(withGt));

  // A run whose ground-truth getters would throw proves GT is never read.
  const forbidden = new Set(['reference', 'gt_answer', 'ground_truth', 'label', 'answer']);
  const guarded = base.map((sample) => new Proxy({ ...sample, metadata: { ...sample.metadata } }, {
    get(target, property, receiver) {
      if (typeof property === 'string' && forbidden.has(property)) {
        throw new Error(`ground truth field read: ${property}`);
      }
      return Reflect.get(target, property, receiver);
    },
  }));
  assert.doesNotThrow(() => classifyDataset(guarded));
});

test('classification is fully offline (0 API calls)', () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = () => {
    throw new Error('network access is forbidden in dataset classifier');
  };
  try {
    const result = classifyDataset({ dataset: { id: 'pope' }, samples: popeSamples() });
    assert.equal(result.id, 'pope');
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('classifies a full HallusionBench-sized run in under 5 ms per call', () => {
  const samples = [];
  for (let index = 0; index < 1129; index += 1) {
    samples.push({
      sample_id: `hb-${index}`,
      question: index % 3 === 0 ? 'Is there a cat in the image?' : 'What is written in the image?',
      image_ref: index % 6 === 0 ? null : `images/${index % 346}.png`,
      metadata: {
        pair_key: `pair-${index % 170}`,
        set_id: `set-${index % 40}`,
        category: index % 2 === 0 ? 'VD' : 'VS',
        visual_input: index % 6 === 0 ? 0 : 1,
        figure_id: `figure-${index % 346}`,
      },
    });
  }
  const run = { dataset: { id: 'hallusionbench' }, samples };
  const first = classifyDataset(run);
  assert.equal(first.id, 'hallusionbench');
  assert.equal(first.sample_count, 1129);

  const iterations = 40;
  const started = performance.now();
  for (let index = 0; index < iterations; index += 1) classifyDataset(run);
  const averageMs = (performance.now() - started) / iterations;
  assert.ok(averageMs < 5, `expected <5ms per classification, got ${averageMs.toFixed(3)}ms`);
});
