// Offline dataset classifier used by the DatasetClassificationBadge UI.
//
// Design constraints (Stage 3B):
// - 0 API calls: pure synchronous JavaScript, no network access.
// - 0 answer-key usage: only structural/display fields are inspected.
// - < 5 ms: inspects a bounded deterministic sample of the run and uses only
//   cheap structural checks plus a few coarse question regexes.

export const DATASET_LABELS = {
  hallusionbench: 'HallusionBench',
  mmhal: 'MMHal-Bench',
  pope: 'POPE',
  generic: 'Bộ dữ liệu tổng quát',
};

export const RESPONSE_MODE_LABELS = {
  binary: 'Yes/No',
  choice: 'Trắc nghiệm',
  open_ended: 'Trả lời mở',
};

export const DATASET_KINDS = {
  hallusionbench: 'paired_yes_no_hallucination',
  mmhal: 'open_ended_hallucination',
  pope: 'binary_object_presence',
  generic: 'general_vqa',
};

export const CLASSIFICATION_SAMPLE_CAP = 256;

const HALLUSION_IDS = new Set([
  'hallusionbench',
  'lmms-lab-encoder/hallusionbench',
  'rayguan/hallusionbench',
]);
const MMHAL_IDS = new Set(['mmhal', 'shengcao1006/mmhal-bench']);
const POPE_IDS = new Set(['pope', 'lmms-lab/pope', 'pope-adversarial']);

const BINARY_QUESTION = /^(?:is|are|was|were|do|does|did|can|could|will|would|has|have|should|am)\b/i;
const YES_NO_INSTRUCTION = /answer\s+(?:with\s+)?(?:yes|no)(?:\s+or\s+(?:no|yes))?/i;
const POPE_QUESTION = /^(?:is|are) there\s+(?:an?|any|one|two|three|\d+)?\s*.+\s+(?:in|on) the (?:image|photo|picture)\b/i;
const CHOICE_OPTIONS_INLINE = /(?:^|\n)\s*(?:\(?[A-D][).:]\s+|\n?\s*[A-D]\s*[.)]\s+)/;
const COUNT_QUESTION = /\b(?:how many|number of|count the)\b/i;
const OCR_QUESTION = /\b(?:read|written|transcribe|spell|text on|words? on|sign says?|label says?|license plate)\b/i;
const SPATIAL_QUESTION = /\b(?:where|which side|left of|right of|on the left|on the right|above|below|behind|under|in front of|between|relative to)\b/i;

function inputToRun(input) {
  if (Array.isArray(input)) return { dataset: null, samples: input };
  if (!input || typeof input !== 'object') return { dataset: null, samples: [] };
  if (Array.isArray(input.samples)) return input;
  if (typeof input.question === 'string' || input.metadata || input.sample_id) {
    return { dataset: null, samples: [input] };
  }
  return { dataset: input.dataset ?? null, samples: [] };
}

function normalizedDatasetId(run) {
  const raw = run?.dataset?.id ?? run?.datasetId ?? run?.id;
  return typeof raw === 'string' ? raw.trim().toLowerCase() : '';
}

function sampleMetadata(sample) {
  const metadata = sample?.metadata;
  return metadata && typeof metadata === 'object' ? metadata : {};
}

// Reads only structural/display fields; answer-key fields are never touched.
function field(sample, key) {
  const metadata = sampleMetadata(sample);
  const value = metadata[key];
  if (value !== undefined && value !== null) return value;
  return sample?.[key];
}

function sampleQuestion(sample) {
  const value = sample?.question;
  return typeof value === 'string' ? value : '';
}

function sampleHasImage(sample) {
  const imageRef = field(sample, 'image_ref');
  if (typeof imageRef === 'string' && imageRef.trim()) return true;
  const imagePath = field(sample, 'image_path');
  return typeof imagePath === 'string' && imagePath.trim() !== '';
}

function sampleVisualInput(sample) {
  const value = field(sample, 'visual_input');
  if (value === 0 || value === '0') return 0;
  if (value === 1 || value === '1') return 1;
  if (value === 2 || value === '2') return 2;
  return sampleHasImage(sample) ? 1 : 0;
}

function sampleHasChoiceOptions(sample) {
  const options = field(sample, 'options');
  if (Array.isArray(options) && options.length >= 2) return true;
  const question = sampleQuestion(sample);
  return Boolean(CHOICE_OPTIONS_INLINE.test(question) || /\boptions?\s*:/i.test(question));
}

function chooseIndices(total, cap) {
  if (total <= cap) return { start: 0, step: 1, count: total };
  const step = Math.max(1, Math.floor(total / cap));
  return { start: 0, step, count: Math.min(cap, Math.ceil(total / step)) };
}

function appendReason(reasons, condition, text) {
  if (condition && reasons.length < 8 && !reasons.includes(text)) reasons.push(text);
}

/**
 * Classify one sample using only non-GT fields. Useful for per-row badges.
 */
export function classifySample(sample) {
  const question = sampleQuestion(sample);
  const categoryValue = field(sample, 'category');
  const category = typeof categoryValue === 'string' ? categoryValue.trim().toUpperCase() : '';
  const pairKey = field(sample, 'pair_key');
  const setId = field(sample, 'set_id');
  const visualInput = field(sample, 'visual_input');
  const figureId = field(sample, 'figure_id');
  const hallusionMetadata = (
    (category === 'VD' || category === 'VS')
    || (pairKey != null && setId != null)
    || (visualInput != null && figureId != null)
  );
  const mmhalMetadata = Boolean(
    field(sample, 'question_type') || field(sample, 'question_topic') || field(sample, 'image_id')
    || field(sample, 'image_content') || field(sample, 'image_src'),
  );
  const popeMetadata = Boolean(
    field(sample, 'strategy') && field(sample, 'image_name') && pairKey == null,
  );

  let benchmark = 'generic';
  if (hallusionMetadata) benchmark = 'hallusionbench';
  else if (mmhalMetadata) benchmark = 'mmhal';
  else if (popeMetadata) benchmark = 'pope';
  else if (POPE_QUESTION.test(question) && sampleHasImage(sample)) benchmark = 'pope';

  let responseMode = 'open_ended';
  if (sampleHasChoiceOptions(sample)) responseMode = 'choice';
  else if (
    BINARY_QUESTION.test(question.trim())
    || YES_NO_INSTRUCTION.test(question)
    || hallusionMetadata
    || popeMetadata
    || benchmark === 'pope'
  ) responseMode = 'binary';

  return {
    benchmark,
    id: benchmark,
    type: benchmark,
    response_mode: responseMode,
    format: responseMode,
    has_image: sampleHasImage(sample),
    visual_input: sampleVisualInput(sample),
  };
}

/**
 * Classify a run/dataset batch offline and without ground truth.
 *
 * @param {object|Array} input Run object ({dataset, samples}) or sample array.
 * @param {{maxSamples?: number}} [options]
 * @returns {{
 *   id: string, benchmark: string, type: string, label: string, kind: string,
 *   response_mode: string, format: string, confidence: number,
 *   badge: string, scores: Record<string, number>,
 *   sample_count: number, inspected_samples: number,
 *   text_only_ratio: number, image_ratio: number,
 *   task_mix: {binary:number,choice:number,open_ended:number},
 *   reasons: string[]
 * }}
 */
export function classifyDataset(input, options = {}) {
  const run = inputToRun(input);
  const samples = run.samples;
  const total = samples.length;
  const cap = Number.isInteger(options.maxSamples) && options.maxSamples > 0
    ? Math.min(options.maxSamples, CLASSIFICATION_SAMPLE_CAP)
    : CLASSIFICATION_SAMPLE_CAP;
  const datasetId = normalizedDatasetId(run);

  let hallusionMetadataHits = 0;
  let hallusionPairHits = 0;
  let mmhalMetadataHits = 0;
  let popeMetadataHits = 0;
  let popeQuestionHits = 0;
  let binaryHits = 0;
  let choiceHits = 0;
  let imageHits = 0;
  let textOnlyHits = 0;
  let countTaskHits = 0;
  let ocrTaskHits = 0;
  let spatialTaskHits = 0;

  let inspected = 0;
  if (total > 0) {
    const { start, step } = chooseIndices(total, cap);
    for (let index = start; index < total && inspected < cap; index += step) {
      const sample = samples[index];
      if (!sample || typeof sample !== 'object') continue;
      inspected += 1;
      const categoryValue = field(sample, 'category');
      const category = typeof categoryValue === 'string' ? categoryValue.trim().toUpperCase() : '';
      const hasHallusionCategory = category === 'VD' || category === 'VS';
      const pairKey = field(sample, 'pair_key');
      const setId = field(sample, 'set_id');
      const hasPair = pairKey != null && setId != null;
      if (
        hasHallusionCategory
        || hasPair
        || (field(sample, 'visual_input') != null && field(sample, 'figure_id') != null)
      ) hallusionMetadataHits += 1;
      if (hasPair) hallusionPairHits += 1;
      if (
        field(sample, 'question_type') || field(sample, 'question_topic') || field(sample, 'image_id')
        || field(sample, 'image_content') || field(sample, 'image_src')
      ) mmhalMetadataHits += 1;
      if (field(sample, 'strategy') && field(sample, 'image_name')) popeMetadataHits += 1;

      const question = sampleQuestion(sample);
      if (POPE_QUESTION.test(question)) popeQuestionHits += 1;
      if (sampleHasChoiceOptions(sample)) choiceHits += 1;
      else if (BINARY_QUESTION.test(question.trim()) || YES_NO_INSTRUCTION.test(question)) binaryHits += 1;
      if (sampleHasImage(sample)) imageHits += 1;
      if (sampleVisualInput(sample) === 0) textOnlyHits += 1;
      if (COUNT_QUESTION.test(question)) countTaskHits += 1;
      if (OCR_QUESTION.test(question)) ocrTaskHits += 1;
      if (SPATIAL_QUESTION.test(question)) spatialTaskHits += 1;
    }
  }
  const denom = Math.max(1, inspected);

  const scores = {
    hallusionbench: 0,
    mmhal: 0,
    pope: 0,
    generic: 0.2,
  };
  if (HALLUSION_IDS.has(datasetId)) scores.hallusionbench += 6;
  else if (MMHAL_IDS.has(datasetId)) scores.mmhal += 6;
  else if (POPE_IDS.has(datasetId)) scores.pope += 6;

  scores.hallusionbench += 4 * (hallusionMetadataHits / denom) + 1.5 * (hallusionPairHits / denom);
  scores.mmhal += 3.5 * (mmhalMetadataHits / denom);
  scores.pope += 3.5 * (popeMetadataHits / denom) + 2.5 * (popeQuestionHits / denom);
  // HallusionBench also contains yes/no presence questions; metadata wins.
  if (hallusionMetadataHits / denom >= 0.5) scores.pope *= 0.25;

  let benchmark = 'generic';
  let bestScore = scores.generic;
  for (const candidate of ['hallusionbench', 'mmhal', 'pope']) {
    if (scores[candidate] > bestScore) {
      bestScore = scores[candidate];
      benchmark = candidate;
    }
  }
  if (bestScore < 0.75) benchmark = 'generic';

  const choiceRatio = choiceHits / denom;
  const binaryRatio = binaryHits / denom;
  let responseMode = 'open_ended';
  if (choiceRatio >= 0.5) responseMode = 'choice';
  else if (binaryRatio >= 0.5 || benchmark === 'hallusionbench' || benchmark === 'pope') responseMode = 'binary';

  const confidence = benchmark === 'generic'
    ? Math.max(0.2, Math.min(0.9, 1 - bestScore / 4))
    : Math.max(0.5, Math.min(0.99, bestScore / (bestScore + 1.5)));

  const reasons = [];
  appendReason(reasons, HALLUSION_IDS.has(datasetId), 'dataset_id_hallusionbench');
  appendReason(reasons, MMHAL_IDS.has(datasetId), 'dataset_id_mmhal');
  appendReason(reasons, POPE_IDS.has(datasetId), 'dataset_id_pope');
  appendReason(reasons, hallusionMetadataHits / denom >= 0.5, 'paired_metadata_category_set_id_pair_key');
  appendReason(reasons, mmhalMetadataHits / denom >= 0.5, 'mmhal_question_type_topic_image_metadata');
  appendReason(reasons, popeQuestionHits / denom >= 0.5, 'pope_object_presence_question_pattern');
  appendReason(reasons, popeMetadataHits / denom >= 0.5, 'pope_strategy_metadata');
  appendReason(reasons, choiceRatio >= 0.5, 'multiple_choice_options');
  appendReason(reasons, binaryRatio >= 0.5, 'yes_no_question_pattern');
  appendReason(reasons, textOnlyHits / denom >= 0.5, 'majority_text_only');
  appendReason(reasons, total === 0, 'empty_samples');

  const label = DATASET_LABELS[benchmark];
  const modeLabel = RESPONSE_MODE_LABELS[responseMode];
  return {
    id: benchmark,
    benchmark,
    type: benchmark,
    key: benchmark,
    label,
    kind: DATASET_KINDS[benchmark],
    response_mode: responseMode,
    format: responseMode,
    confidence: Number(confidence.toFixed(4)),
    badge: `${label} · ${modeLabel}`,
    scores: {
      hallusionbench: Number(scores.hallusionbench.toFixed(3)),
      mmhal: Number(scores.mmhal.toFixed(3)),
      pope: Number(scores.pope.toFixed(3)),
      generic: Number(scores.generic.toFixed(3)),
    },
    sample_count: total,
    inspected_samples: inspected,
    image_ratio: Number((imageHits / denom).toFixed(4)),
    text_only_ratio: Number((textOnlyHits / denom).toFixed(4)),
    task_mix: {
      binary: Number(binaryRatio.toFixed(4)),
      choice: Number(choiceRatio.toFixed(4)),
      open_ended: Number((1 - binaryRatio - choiceRatio > 0 ? 1 - binaryRatio - choiceRatio : 0).toFixed(4)),
      count: Number((countTaskHits / denom).toFixed(4)),
      ocr: Number((ocrTaskHits / denom).toFixed(4)),
      spatial: Number((spatialTaskHits / denom).toFixed(4)),
    },
    reasons,
  };
}

export const classifyRun = classifyDataset;
export const classifyDatasetType = (input, options) => classifyDataset(input, options).benchmark;
export const classifyDatasetId = (input, options) => classifyDataset(input, options).id;
export const datasetClassificationLabel = (result) => result?.badge ?? DATASET_LABELS.generic;

export const datasetClassifier = {
  classify: classifyDataset,
  classifyRun,
  classifySample,
  labels: DATASET_LABELS,
  responseModeLabels: RESPONSE_MODE_LABELS,
};

export default classifyDataset;
