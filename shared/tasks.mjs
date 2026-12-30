export const isMMHal = (run) => ['mmhal', 'shengcao1006/mmhal-bench'].includes(run?.dataset?.id?.toLowerCase());

export function classifyRunArchitecture(run) {
  if (!run) {
    return { group: 'legacy', tone: 'legacy', badge: 'Hệ thống cũ', note: '' };
  }
  const detectorIds = Array.isArray(run.detector_ids)
    ? run.detector_ids
    : [...new Set((run.samples ?? []).flatMap((sample) => (sample.findings ?? []).map((item) => item.detector_id)).filter(Boolean))];
  const detectedCount = typeof run.detected_count === 'number'
    ? run.detected_count
    : (run.samples ?? []).filter((sample) => (sample.findings ?? []).length > 0).length;
  const totalOutputs = run.progress?.outputs ?? (run.samples ?? []).length;

  const hasTriJuryApi = detectorIds.includes('mmhal-tri-jury-api-v1');
  const hasTriJuryLocal = detectorIds.includes('mmhal-tri-jury-v1');
  if (hasTriJuryApi || hasTriJuryLocal) {
    const modeLabel = hasTriJuryApi && hasTriJuryLocal
      ? 'Cục bộ + API'
      : hasTriJuryApi ? 'API' : 'Cục bộ';
    return {
      group: 'tri-jury',
      tone: 'tri-jury',
      badge: `Tri-Jury v1 · ${modeLabel}`,
      short: `Tri-Jury v1 (${modeLabel} · ${detectedCount}/${totalOutputs})`,
      note: 'Đang dùng kiến trúc Hội đồng 3 họ đoản mạch mới (Qwen3-VL-4B + InternVL3.5-8B + DINO + phân xử cục bộ/API).',
      detected_count: detectedCount,
    };
  }

  if (run.source === 'synthetic_demo') {
    return {
      group: 'legacy',
      tone: 'legacy',
      badge: 'Hệ thống cũ · Dữ liệu mẫu',
      short: 'Hệ thống cũ · Dữ liệu mẫu',
      note: 'Dữ liệu giả lập của giao diện cũ để thử hiển thị.',
      detected_count: detectedCount,
    };
  }

  if (detectorIds.some((id) => /^mmhal-(grounded|visual|atom|gemma4|api-judge)/.test(id))) {
    return {
      group: 'legacy',
      tone: 'legacy',
      badge: 'Hệ thống cũ · D03 cũ',
      short: `Hệ thống cũ · D03 cũ (${detectedCount}/${totalOutputs})`,
      note: 'Kết quả detect từ phiên bản detector MMHal trước khi chốt kiến trúc Tri-Jury v1.',
      detected_count: detectedCount,
    };
  }

  if (isMMHal(run) && run.source === 'worker') {
    return {
      group: 'tri-jury',
      tone: 'tri-jury-ready',
      badge: 'Tri-Jury v1 · Chưa chạy',
      short: 'Tri-Jury v1 (chưa chạy Detect)',
      note: 'Lượt MMHal-Bench hỗ trợ kiến trúc Tri-Jury v1 mới, nhưng chưa có kết quả Detect của Tri-Jury v1.',
      detected_count: detectedCount,
    };
  }

  return {
    group: 'legacy',
    tone: 'legacy',
    badge: detectedCount > 0 ? 'Hệ thống cũ · tasks-v1' : 'Hệ thống cũ',
    short: detectedCount > 0 ? `Hệ thống cũ · tasks-v1 (${detectedCount}/${totalOutputs})` : 'Hệ thống cũ',
    note: 'Lượt thuộc bộ giao thức đối chiếu nhãn/trắc nghiệm cũ (POPE, HOPE, MMMU-Pro, HallusionBench), không dùng Tri-Jury v1.',
    detected_count: detectedCount,
  };
}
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
    description: 'Tri-Jury v1 (Qwen3-VL-4B + InternVL3.5-8B + DINO), chỉ gọi mô hình API phân xử trên ~30% ca bất đồng (hỗ trợ sẵn Google Gemini và API chuẩn OpenAI).',
  },
];

export const API_PROVIDER_PRESETS = {
  gemini: {
    provider: 'gemini',
    label: 'Google Gemini (AI Studio / Google Cloud $10 credit)',
    base_url: 'https://generativelanguage.googleapis.com/v1beta/openai',
    model: 'gemini-flash-latest',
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
    model: 'gemini-flash-latest',
    vision_mode: 'auto',
    key_placeholder: 'API key...',
  },
};

export const GEMINI_DEFAULTS = API_PROVIDER_PRESETS.gemini;
export const BEEKNOEE_DEFAULTS = API_PROVIDER_PRESETS.beeknoee;

export const MMHAL_JUDGE_MODES = [
  {
    id: 'api',
    label: 'Gọi API giám khảo (Gemini / OpenAI-compatible)',
    description: 'Tự động gửi từng mẫu lên mô hình API để chấm thang điểm 0–6 theo rubric MMHal-Bench.',
  },
  {
    id: 'local',
    label: 'Mô hình giám khảo cục bộ (chạy trên máy)',
    description: 'Chạy mô hình đã tải sẵn trên GPU/CPU cục bộ để chấm thang điểm 0–6 mà không cần API key.',
  },
];

export const MMHAL_LOCAL_JUDGES = [
  {
    id: 'qwen3-4b',
    repo: 'Qwen/Qwen3-VL-4B-Instruct',
    label: 'Qwen3-VL-4B (Nhanh, ~4 GB VRAM · Mặc định)',
    note: 'Cân bằng tốt giữa tốc độ chấm và độ bám sát rubric MMHal trên GPU 8 GB.',
  },
  {
    id: 'internvl35-8b',
    repo: 'OpenGVLab/InternVL3_5-8B-HF',
    label: 'InternVL3.5-8B (4-bit, ~6.5 GB VRAM)',
    note: 'Đọc câu dài tốt hơn bản 4B, chạy 4-bit vừa vặn trên GPU 8 GB.',
  },
  {
    id: 'gemma4-12b',
    repo: 'google/gemma-4-12b-it',
    label: 'Gemma-4-12B-IT (Suy luận sâu, chậm hơn)',
    note: 'Chấm chặt tay trên các câu dễ lách lỗi, đổi lại thời gian xử lý lâu hơn.',
  },
  {
    id: 'qwen25-1.5b',
    repo: 'Qwen/Qwen2.5-1.5B-Instruct',
    label: 'Qwen2.5-1.5B (Rất nhẹ, chạy được cả CPU)',
    note: 'Phù hợp để thử nhanh luồng chấm hoặc khi máy không có GPU rảnh.',
  },
];

export function mmhalType(finding) {
  if (![
    'mmhal-grounded-v3', 'mmhal-visual-v4', 'mmhal-visual-v5', 'mmhal-visual-v6', 'mmhal-visual-v10',
    'mmhal-atom-v17', 'mmhal-gemma4-vg-v1', 'mmhal-tri-jury-v1', 'mmhal-tri-jury-api-v1', 'mmhal-api-judge-v1',
  ].includes(finding.detector_id)) return null;
  return mmhalLabels[finding.claim.match(/^\[(\w+)\]/)?.[1]] ?? mmhalLabels.other;
}

export const runPlan = (run, sample) => isMMHal(run)
  ? { mode: 'visual', tasks: ['claims'] } : planFor(sample);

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
