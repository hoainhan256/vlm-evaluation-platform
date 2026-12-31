export const isMMHal = (run) => ['mmhal', 'shengcao1006/mmhal-bench'].includes(run?.dataset?.id?.toLowerCase());
export const isHallusionBench = (run) => [
  'hallusionbench',
  'lmms-lab-encoder/hallusionbench',
  'rayguan/hallusionbench',
].includes(run?.dataset?.id?.toLowerCase());
export const HALLUSION_BACKENDS = [
  {
    id: 'single_sample',
    detector_id: 'hallusion-detect-single-v1',
    label: 'HallusionBench · Xác suất đơn lẻ (single_sample)',
    description: 'Chấm xác suất ảo giác p_hallucination trên từng câu trả lời đơn lẻ (D2 + OCR v2, 0% dùng GT).',
  },
  {
    id: 'paired_audit',
    detector_id: 'hallusion-detect-paired-v1',
    label: 'HallusionBench · Kiểm toán cặp ảnh (paired_audit)',
    description: 'Chấm xác suất ảo giác kết hợp đối chứng cặp ảnh v=1/v=2 (D1 + D2 + OCR v2, 0% dùng GT).',
  },
];
export const mainLabels = { correct: 'Đúng ý chính', wrong: 'Sai ý chính', incomplete: 'Thiếu ý', unclear: 'Chưa rõ ý chính' };
export const auditLabels = {
  regional: 'Mâu thuẫn có vùng ảnh đối chiếu',
  warning: 'Cảnh báo từ mô hình đọc ảnh',
  supported: 'Ảnh hỗ trợ các chi tiết đã kiểm tra',
  abstained: 'Mô hình từ chối hoặc không xác định được câu trả lời',
  limited: 'Chi tiết thiếu bằng chứng',
};
export const mmhalLabels = {
  height: 'Chiều cao', presence: 'Mật độ', identity: 'Nhận dạng đối tượng', scene: 'Bối cảnh',
  spatial: 'Quan hệ không gian', text: 'Chữ trong ảnh', attribute: 'Thuộc tính',
  larger: 'Kích thước', bigger: 'Kích thước', smaller: 'Kích thước', taller: 'Chiều cao', shorter: 'Chiều cao',
  material: 'Chất liệu', time: 'Thời gian', setting: 'Bối cảnh', weather: 'Thời tiết',
  side: 'Vị trí trong ảnh', denied_action: 'Phủ định hành động', present: 'Sự tồn tại', count: 'Số lượng', color: 'Màu sắc', action: 'Hành động',
  left: 'Bên trái', right: 'Bên phải', above: 'Phía trên', below: 'Phía dưới', other: 'Khác',
};
export const MMHAL_BACKENDS = [
  {
    id: 'tri-jury',
    detector_id: 'mmhal-tri-jury-v1',
    label: 'Tri-Jury v1 · Phân xử bằng Gemma-4-12B cục bộ (Mặc định)',
    description: 'Tri-Jury v1 (Qwen3-VL-4B + InternVL3.5-8B + DINO), dùng Gemma-4-12B-HD cục bộ phân xử khi 2 giám khảo bất đồng.',
  },
  {
    id: 'tri-jury-api',
    detector_id: 'mmhal-tri-jury-api-v1',
    label: 'Tri-Jury v1 · Phân xử bằng Mô hình API (Gemini / OpenAI-compatible)',
    description: 'Tri-Jury v1 (Qwen3-VL-4B + InternVL3.5-8B + DINO), chỉ gọi Mô hình API phân xử trên ~30% ca bất đồng (hỗ trợ sẵn Google Gemini và API tương thích OpenAI).',
  },
];

export const API_PROVIDER_PRESETS = {
  gemini: {
    provider: 'gemini',
    label: 'Google Gemini (AI Studio / Google Cloud $10 credit)',
    base_url: 'https://generativelanguage.googleapis.com/v1beta/openai',
    model: 'gemini-2.5-flash',
    vision_mode: 'api_vision',
    key_placeholder: 'AIza...',
  },
  beeknoee: {
    provider: 'beeknoee',
    label: 'Beeknoee (DeepSeek / OpenAI-compatible)',
    base_url: 'https://platform.beeknoee.com/v1',
    model: 'bee-tok/deepseek-v4.1-flash-1214',
    vision_mode: 'auto',
    key_placeholder: 'sk-bee-...',
  },
  'openai-compatible': {
    provider: 'openai-compatible',
    label: 'OpenAI-compatible tùy chỉnh',
    base_url: 'https://generativelanguage.googleapis.com/v1beta/openai',
    model: 'gemini-2.5-flash',
    vision_mode: 'auto',
    key_placeholder: 'API key...',
  },
};

export const GEMINI_DEFAULTS = API_PROVIDER_PRESETS.gemini;
export const BEEKNOEE_DEFAULTS = API_PROVIDER_PRESETS.beeknoee;

export function mmhalType(finding) {
  if (![
    'mmhal-grounded-v3', 'mmhal-visual-v4', 'mmhal-visual-v5', 'mmhal-visual-v6', 'mmhal-visual-v10',
    'mmhal-atom-v17', 'mmhal-gemma4-vg-v1', 'mmhal-tri-jury-v1', 'mmhal-tri-jury-api-v1', 'mmhal-api-judge-v1',
  ].includes(finding.detector_id)) return null;
  return mmhalLabels[finding.claim.match(/^\[(\w+)\]/)?.[1]] ?? mmhalLabels.other;
}

export const runPlan = (run, sample) => isMMHal(run)
  ? { mode: 'visual', tasks: ['claims'] }
  : isHallusionBench(run)
    ? { mode: 'hallusion', tasks: ['hallusion'] }
    : planFor(sample);

/** The Hub protocol only supplies encoding hints. Never route by repository or model ID. */
export const labels = {
  existence: 'Sự tồn tại của vật thể', attribute: 'Thuộc tính', count: 'Số lượng',
  spatial: 'Vị trí và quan hệ', ocr: 'Chữ trong ảnh', consistency: 'Nhất quán giữa ảnh',
  claims: 'Khẳng định tự do', binary: 'Câu hỏi nhị phân', choice: 'Trắc nghiệm',
};

export function binaryLabel(sample) {
  const value = sample.reference?.trim().toLowerCase();
  if (['yes', 'có'].includes(value)) return 'yes';
  if (['no', 'không'].includes(value)) return 'no';
  if (sample.metadata?.pair_key != null) {
    if (value === '0') return 'no';
    if (value === '1') return 'yes';
  }
  return null;
}

export function planFor(sample) {
  const q = (sample.question ?? '').normalize('NFC').toLowerCase().replace(/\s+/g, ' ').trim()
    .replace(/^(?:please )?answer (?:with )?yes or no(?: only)?[.:,]?\s*/,'')
    .replace(/\s*(?:please )?answer (?:with )?yes or no(?: only)?[.!]?$/,'');
  const m = sample.metadata ?? {};
  const tasks = [];
  const choice = Array.isArray(m.options) && m.options.length >= 2;
  const binary = Boolean(binaryLabel(sample));
  const quantityTest = /^(?:are there|is there|can you see|do you see) (?:exactly |at least |at most )?(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b/.test(q);
  const count = quantityTest || /\b(how many|number of|count the)\b|bao nhiêu|có mấy/.test(q);
  const ocr = /\b(read|written|transcribe|spell|text on|words? on|say[s]? on|sign say|label say|license plate)\b|ghi gì|viết gì|đọc chữ|biển số/.test(q);
  const spatial = /\b(where|which side|left of|right of|on the left|on the right|above|below|behind|under|in front of|between|relative to)\b|ở đâu|bên (trái|phải)|phía (trước|sau)|vị trí/.test(q);
  const attribute = /\b(colou?rs?|shape|size|material|made of|wearing|taller|shorter|larger|smaller|indoors|outdoors|daytime|night)\b|màu gì|màu sắc|hình dạng|kích thước|chất liệu/.test(q);
  const existence = /^(?:is there|are there|do you see|can you see|does (?:the|this) (?:image|picture|photo) (?:show|contain)|is .+ (?:present|visible)|(?:trong (?:ảnh|hình) )?có .+ không)/.test(q)
    && !/\b(no|not|without|except|more than|less than|exactly|at least|at most|anyone .+ing|or)\b|không có/.test(q);
  if (count) tasks.push('count');
  if (ocr && (!count || /\band (read|what)\b|và đọc/.test(q))) tasks.push('ocr');
  if (attribute || (binary && /\b(red|green|blue|yellow|black|white|brown|purple|pink|grey|gray)\b|màu (đỏ|xanh|trắng|đen)/.test(q))) tasks.push('attribute');
  if (spatial && (!attribute || /where|which side|ở đâu/.test(q)) && (!count || /\band where\b|và ở đâu/.test(q))) tasks.push('spatial');
  if (!tasks.length && existence) tasks.push('existence');
  if (choice) tasks.push('choice');
  else if (binary && m.pair_key) tasks.push('consistency');
  if (!tasks.length) tasks.push(binary ? 'binary' : 'claims');
  const mode = choice ? 'choice' : binary ? 'binary' : 'visual';
  return { mode, tasks };
}
