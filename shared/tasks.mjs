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

export const HALLUSION_RISK_ZONES = {
  GREEN_VERIFIED: { label: 'Xanh · Đã xác minh OCR', tone: 'green-verified' },
  GREEN_AUTO_ACCEPT: { label: 'Xanh · Tự động chấp nhận', tone: 'green' },
  YELLOW_MITIGATE: { label: 'Vàng · Cần can thiệp (VCD/PA2)', tone: 'yellow' },
  RED_NEEDS_REVIEW: { label: 'Đỏ · Cần kiểm duyệt lại', tone: 'red' },
  GUARD_UNTOUCHED: { label: 'Bảo vệ · Giữ nguyên (v=0 / chất lượng)', tone: 'guard' },
};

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
  const hasTriJuryCloud = detectorIds.includes('mmhal-tri-jury-cloud-v1');
  const hasTriJuryLocal = detectorIds.includes('mmhal-tri-jury-v1');
  if (hasTriJuryApi || hasTriJuryCloud || hasTriJuryLocal) {
    const modes = [
      ...(hasTriJuryLocal ? ['Cục bộ'] : []),
      ...(hasTriJuryCloud ? ['GPU Cloud'] : []),
      ...(hasTriJuryApi ? ['API'] : []),
    ];
    const modeLabel = modes.join(' + ');
    return {
      group: 'tri-jury',
      tone: 'tri-jury',
      badge: `Tri-Jury v1 · ${modeLabel}`,
      short: `Tri-Jury v1 (${modeLabel} · ${detectedCount}/${totalOutputs})`,
      note: 'Đang dùng kiến trúc Hội đồng 3 họ đoản mạch mới (Qwen3-VL-4B + InternVL3.5-8B + DINO + phân xử cục bộ / GPU Cloud / API).',
      detected_count: detectedCount,
    };
  }

  const hasHallusionSingle = detectorIds.includes('hallusion-detect-single-v1');
  const hasHallusionPaired = detectorIds.includes('hallusion-detect-paired-v1');
  if (hasHallusionSingle || hasHallusionPaired) {
    const modes = [
      ...(hasHallusionSingle ? ['Đơn lẻ'] : []),
      ...(hasHallusionPaired ? ['Cặp ảnh'] : []),
    ];
    const modeLabel = modes.join(' + ');
    return {
      group: 'hallusion',
      tone: 'hallusion',
      badge: `HallusionBench · ${modeLabel}`,
      short: `HallusionBench (${modeLabel} · ${detectedCount}/${totalOutputs})`,
      note: 'Đang dùng bộ phát hiện ảo giác HallusionBench (D1 đối chứng cặp ảnh + D2 xác suất + OCR v2 + phân vùng U5, 0% dùng GT).',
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

  if (isHallusionBench(run) && run.source === 'worker') {
    return {
      group: 'hallusion',
      tone: 'hallusion-ready',
      badge: 'HallusionBench · Chưa chạy',
      short: 'HallusionBench (chưa chạy Detect)',
      note: 'Lượt HallusionBench hỗ trợ bộ phát hiện ảo giác chuyên biệt (single_sample / paired_audit), nhưng chưa chạy Detect.',
      detected_count: detectedCount,
    };
  }

  return {
    group: 'legacy',
    tone: 'legacy',
    badge: detectedCount > 0 ? 'Hệ thống cũ · tasks-v1' : 'Hệ thống cũ',
    short: detectedCount > 0 ? `Hệ thống cũ · tasks-v1 (${detectedCount}/${totalOutputs})` : 'Hệ thống cũ',
    note: 'Lượt thuộc bộ giao thức đối chiếu nhãn/trắc nghiệm cũ (POPE, HOPE, MMMU-Pro).',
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
export const EXECUTION_MODES = [
  {
    id: 'local',
    label: 'GPU cục bộ',
    short: 'GPU cục bộ',
    description: 'Chạy trực tiếp trên GPU/CPU máy hiện tại, không gửi dữ liệu ra ngoài và không tốn phí API.',
  },
  {
    id: 'cloud',
    label: 'GPU Cloud (Kaggle / Google Colab)',
    short: 'GPU Cloud',
    description: 'Đẩy phần chạy mô hình GPU sang Google Colab hoặc Kaggle (T4 / P100 / L4 / A100), giảm tải 100% GPU máy cá nhân.',
  },
  {
    id: 'api',
    label: 'Mô hình API (Gemini / OpenAI-compatible)',
    short: 'API Model',
    description: 'Gọi trực tiếp API đa phương thức (Google Gemini, Beeknoee, OpenRouter, OpenAI-compatible) với 0% GPU cục bộ.',
  },
];

export const KAGGLE_GPU_OPTIONS = [
  {
    id: 'NvidiaTeslaT4',
    label: 'NVIDIA Tesla T4 x2 (30 GB VRAM · Miễn phí · Khuyên dùng)',
    short: 'Tesla T4 x2 (30 GB)',
    enable_gpu: true,
  },
  {
    id: 'NvidiaTeslaP100',
    label: 'NVIDIA Tesla P100 (16 GB VRAM · Miễn phí)',
    short: 'Tesla P100 (16 GB)',
    enable_gpu: true,
  },
  {
    id: 'None',
    label: 'CPU Cloud Kaggle (Không tốn quota GPU 30h/tuần)',
    short: 'CPU Cloud',
    enable_gpu: false,
  },
];

export const CLOUD_PLATFORMS = [
  {
    id: 'kaggle_api',
    label: 'Kaggle 1-Click Tự động (Chọn GPU trên web · Không copy-dán · Khuyên dùng)',
    short: 'Kaggle 1-Click',
    transport: 'kaggle_rest',
    description: 'Chỉ nhập Kaggle Username + API Key (hoặc chọn file kaggle.json) 1 lần, chọn loại GPU T4 x2 / P100 ngay trên web rồi bấm chạy — hệ thống tự đẩy bài và tự tải kết quả về.',
  },
  {
    id: 'colab',
    label: 'Google Colab (Mở thẳng Colab + Live GPU Tunnel)',
    short: 'Google Colab',
    transport: 'remote_worker',
    description: 'Bấm 1 nút mở thẳng notebook trên Google Colab đã đăng nhập sẵn (chọn GPU T4/L4/A100), chạy cell để nối về web.',
  },
  {
    id: 'kaggle_live',
    label: 'Kaggle Notebook · Live GPU Tunnel (Giữ GPU nóng nhiều lô)',
    short: 'Kaggle Live GPU',
    transport: 'remote_worker',
    description: 'Chạy notebook trên Kaggle GPU T4x2/P100 có bật Internet và nối trực tiếp qua Tunnel URL khi muốn giữ model nóng liên tục.',
  },
  {
    id: 'kaggle_cli',
    label: 'Kaggle CLI cục bộ (nếu đã cài lệnh kaggle)',
    short: 'Kaggle CLI',
    transport: 'kaggle_cli',
    description: 'Dùng lệnh kaggle CLI cục bộ nếu máy chủ đã cấu hình sẵn.',
  },
];

export const TRI_JURY_SLOTS = [
  {
    key: 'v10',
    step: 'Bước 1 · Vòng 1 (Giám khảo 1)',
    title: 'Qwen3-VL-4B + SmolVLM2 + DINO',
    role: 'Kiểm chứng từng khẳng định thị giác & định vị vùng ảnh độ chính xác cao.',
  },
  {
    key: 'internvl',
    step: 'Bước 2 · Vòng 1 (Giám khảo 2)',
    title: 'InternVL3.5-8B + DINO',
    role: 'Đọc ảnh độc lập khác họ mô hình (InternViT + Qwen3) để đối chứng chéo.',
  },
  {
    key: 'gemma4',
    step: 'Bước 3 · Vòng 2 (Phân xử ~30% ca bất đồng)',
    title: 'Gemma-4-12B-HD (hoặc API/Cloud)',
    role: 'Chỉ kích hoạt khi Giám khảo 1 và Giám khảo 2 cho phiếu ngược nhau (1–1).',
  },
];

export const TRI_JURY_PRESETS = [
  {
    id: 'local-all',
    label: 'Toàn bộ GPU cục bộ (Tri-Jury v1 gốc)',
    slot_modes: { v10: 'local', internvl: 'local', gemma4: 'local' },
    backend: 'tri-jury',
  },
  {
    id: 'local-api',
    label: 'Vòng 1 GPU cục bộ · Vòng 2 Mô hình API',
    slot_modes: { v10: 'local', internvl: 'local', gemma4: 'api' },
    backend: 'tri-jury-api',
  },
  {
    id: 'cloud-all',
    label: 'Toàn bộ GPU Cloud (Google Colab / Kaggle · 0% GPU máy)',
    slot_modes: { v10: 'cloud', internvl: 'cloud', gemma4: 'cloud' },
    backend: 'tri-jury-cloud',
  },
  {
    id: 'cloud-api',
    label: 'Vòng 1 GPU Cloud (Colab/Kaggle) · Vòng 2 Mô hình API',
    slot_modes: { v10: 'cloud', internvl: 'cloud', gemma4: 'api' },
    backend: 'tri-jury-cloud',
  },
  {
    id: 'api-all',
    label: 'Toàn bộ Mô hình API (0% GPU · nhanh nhất)',
    slot_modes: { v10: 'api', internvl: 'api', gemma4: 'api' },
    backend: 'tri-jury-api',
  },
];

export function normalizeExecutionMode(value, fallback = 'local') {
  return ['local', 'cloud', 'api'].includes(value) ? value : fallback;
}

export function normalizeCloudPlatform(value, fallback = 'kaggle_api') {
  return ['kaggle_api', 'colab', 'kaggle_live', 'kaggle_cli'].includes(value) ? value : fallback;
}

export function normalizeKaggleGpu(value, fallback = 'NvidiaTeslaT4') {
  return ['NvidiaTeslaT4', 'NvidiaTeslaP100', 'None'].includes(value) ? value : fallback;
}

export function normalizeSlotModes(slotModes, backend = 'tri-jury') {
  const defaultByBackend = backend === 'tri-jury-api'
    ? { v10: 'local', internvl: 'local', gemma4: 'api' }
    : backend === 'tri-jury-cloud'
      ? { v10: 'cloud', internvl: 'cloud', gemma4: 'cloud' }
      : { v10: 'local', internvl: 'local', gemma4: 'local' };
  if (!slotModes || typeof slotModes !== 'object') return defaultByBackend;
  return {
    v10: normalizeExecutionMode(slotModes.v10, defaultByBackend.v10),
    internvl: normalizeExecutionMode(slotModes.internvl, defaultByBackend.internvl),
    gemma4: normalizeExecutionMode(slotModes.gemma4, defaultByBackend.gemma4),
  };
}

export function deriveBackendFromSlots(slotModes) {
  const norm = normalizeSlotModes(slotModes);
  const values = [norm.v10, norm.internvl, norm.gemma4];
  if (values.includes('cloud')) return 'tri-jury-cloud';
  if (values.includes('api')) return 'tri-jury-api';
  return 'tri-jury';
}

export function slotModesUse(slotModes, mode) {
  const norm = normalizeSlotModes(slotModes);
  return norm.v10 === mode || norm.internvl === mode || norm.gemma4 === mode;
}

export const MMHAL_BACKENDS = [
  {
    id: 'tri-jury',
    detector_id: 'mmhal-tri-jury-v1',
    label: 'Tri-Jury v1 · GPU cục bộ (Mặc định)',
    description: 'Tri-Jury v1 chạy hoàn toàn trên GPU cục bộ (Qwen3-VL-4B + InternVL3.5-8B + Gemma-4-12B-HD + DINO).',
  },
  {
    id: 'tri-jury-cloud',
    detector_id: 'mmhal-tri-jury-cloud-v1',
    label: 'Tri-Jury v1 · GPU Cloud (Google Colab / Kaggle)',
    description: 'Tri-Jury v1 đẩy một phần hoặc toàn bộ 3 bước giám khảo sang GPU Cloud (Colab/Kaggle T4/L4/A100), có thể kết hợp với API phân xử.',
  },
  {
    id: 'tri-jury-api',
    detector_id: 'mmhal-tri-jury-api-v1',
    label: 'Tri-Jury v1 · Mô hình API (Gemini / OpenAI-compatible)',
    description: 'Tri-Jury v1 dùng Mô hình API cho bước phân xử (~30% ca bất đồng) hoặc cho cả 3 giám khảo (0% GPU cục bộ).',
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
    label: 'Mô hình API (Gemini / OpenAI-compatible)',
    description: 'Tự động gửi từng mẫu lên mô hình API để chấm thang điểm 0–6 theo rubric MMHal-Bench (0% GPU cục bộ).',
  },
  {
    id: 'cloud',
    label: 'GPU Cloud (Kaggle / Google Colab)',
    description: 'Chạy mô hình giám khảo trên GPU Cloud (Colab/Kaggle T4/L4/A100) qua Live GPU Worker hoặc Kaggle CLI.',
  },
  {
    id: 'local',
    label: 'GPU cục bộ (chạy trên máy)',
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
    'mmhal-atom-v17', 'mmhal-gemma4-vg-v1', 'mmhal-tri-jury-v1', 'mmhal-tri-jury-api-v1',
    'mmhal-tri-jury-cloud-v1', 'mmhal-api-judge-v1',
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
  hallusion: 'Kiểm định HallusionBench',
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
