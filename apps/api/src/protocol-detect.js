/** Reference checks on saved answers. No generation, scores or judge prompts. */
import { planFor, binaryLabel } from '../../../shared/tasks.mjs';

export function choiceAnswer(response, size) {
  const match = response.trim().match(/^(?:(?:final )?answer\s*:\s*)?(?:\(([a-j])\)|([a-j])[.)]?)\.?$/i);
  const letter = (match?.[1] ?? match?.[2])?.toUpperCase();
  return letter && 'ABCDEFGHIJ'.slice(0, size).includes(letter) ? letter : null;
}

function binary(sample) {
  const answer = sample.response?.trim().toLowerCase() ?? '';
  const prediction = sample.metadata.pair_key
    ? (/^yes\b/.test(answer) && !/\bno\b/.test(answer) ? 'yes'
      : /^no\b/.test(answer) && !/\byes\b/.test(answer) ? 'no' : null)
    : answer.replace(/[.!?]$/, '').trim();
  const reference = binaryLabel(sample);
  if (!reference || !['yes', 'no', 'có', 'không'].includes(prediction)) return null;
  return { prediction: ['yes', 'có'].includes(prediction) ? 'yes' : 'no', reference };
}

function diagnose(sample, peers) {
  const { metadata, reference, response } = sample;
  const { mode, tasks } = planFor(sample);
  const finding = (type, claim, evidence, verdict = 'uncertain') => ({
    detector_id: ['tasks-v1', type === 'invariant' ? 'consistency' : mode === 'choice' ? 'choice' : tasks[0], type].join('/'), claim, evidence, verdict,
  });
  const invalid = () => finding('invalid', 'Chưa đọc được lựa chọn hoặc nhãn.',
    'Cần kiểm tra định dạng đầu ra và đáp án. Không quy thành ảo giác.');
  if (mode === 'choice') {
    const options = metadata.options ?? [];
    const choice = choiceAnswer(response, options.length);
    if (!choice || !reference || choiceAnswer(reference, options.length) !== reference || options.some((item) => typeof item !== 'string')) return invalid();
    const describe = (letter) => letter + '. ' + options[letter.charCodeAt(0) - 65].slice(0, 300);
    const evidence = 'Đã chọn «' + describe(choice) + '», đáp án «' + describe(reference) + '».';
    return choice === reference
      ? finding('match', 'Chọn đúng đáp án', evidence, 'supported')
      : finding('choice', 'Sai lựa chọn', evidence + ' Chưa phân biệt được lỗi đọc ảnh, kiến thức hay suy luận.');
  }
  const pair = binary(sample);
  if (!pair) return invalid();
  const evidence = 'Mô hình trả lời ' + pair.prediction + ', nhãn là ' + pair.reference + '.';
  if (pair.prediction === pair.reference) return finding('match', 'Khớp nhãn', evidence, 'supported');
  if (tasks.includes('existence') && !tasks.includes('consistency')) {
    const detail = evidence + (metadata.strategy ? ' Nhóm ' + metadata.strategy + '.' : '');
    return pair.prediction === 'yes'
      ? finding('object', 'Khẳng định có vật vắng mặt theo nhãn (FP)', detail, 'contradicted')
      : finding('omission', 'Bỏ sót vật có trong ảnh theo nhãn (FN)', detail + ' Không tính vào ảo giác thêm vật.');
  }
  if (tasks.includes('consistency')) {
    const peer = peers.find((other) => {
      if (other.status !== 'completed' || metadata.figure_id == null || other.metadata.figure_id == null
          || other.metadata.figure_id === metadata.figure_id || String(other.metadata.visual_input) === '0') return false;
      const compared = binary(other);
      return compared?.reference !== pair.reference && compared?.prediction === pair.prediction;
    });
    if (String(metadata.visual_input) !== '0' && peer) {
      return finding('invariant', 'Giữ nguyên câu trả lời khi nhãn đổi giữa hai hình',
        evidence + ' Cùng nhóm ' + metadata.pair_key + ', mẫu ' + peer.sample_id +
        ' trả lời ' + pair.prediction + ' và khớp nhãn đối lập. Cần xem cả hai hình để xác minh.', 'contradicted');
    }
    return finding('mismatch', 'Sai nhãn trong nhóm đối ứng', evidence + ' Thiếu bằng chứng từ cặp hình đối lập.');
  }
  return finding('mismatch', 'Sai nhãn Yes/No', evidence + ' Chưa xác định nguyên nhân từ câu trả lời nhị phân.');
}

export function checkReferences(run, sampleIds) {

  const selected = new Set(sampleIds);
  const groups = new Map();
  for (const sample of run.samples) {
    const key = sample.metadata.pair_key;
    if (key) {
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(sample);
    }
  }
  const rows = [];
  const missing = [];
  for (const sample of run.samples) {
    if (!selected.has(sample.sample_id)) continue;
    if (sample.status !== 'completed' || !sample.response?.trim()) {
      missing.push(sample.sample_id);
      continue;
    }
    const finding = diagnose(sample, groups.get(sample.metadata.pair_key) ?? []);
    rows.push({ sample_id: sample.sample_id, findings: [finding], error: null });
  }
  return { detector_id: 'tasks-v1', model_id: null, model_revision: null,
    rows, missing_inference_sample_ids: missing };
}
