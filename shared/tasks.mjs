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
