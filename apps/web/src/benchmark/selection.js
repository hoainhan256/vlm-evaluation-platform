// Phạm vi mẫu: phân tích, kiểm tra và quy đổi thành danh sách vị trí.
// Vị trí bắt đầu từ 1 và luôn nằm trong [1, total].

export const SCOPE_MODES = [
  { id: 'first', label: 'N mẫu đầu tiên', hint: 'Nhanh nhất để thử. Lấy các mẫu từ vị trí 1.' },
  { id: 'random', label: 'N mẫu ngẫu nhiên', hint: 'Cùng seed luôn cho cùng tập mẫu, nên chạy lại được.' },
  { id: 'range', label: 'Một khoảng vị trí', hint: 'Lấy liên tục từ vị trí bắt đầu đến vị trí kết thúc.' },
  { id: 'list', label: 'Chọn theo vị trí', hint: 'Nhập danh sách, ví dụ 1-5, 9, 12-15.' },
  { id: 'all', label: 'Toàn bộ dataset', hint: 'Chạy mọi mẫu của dataset.' },
];

export const DEFAULT_SCOPE = { mode: 'first', count: '5', seed: '42', start: '1', end: '5', text: '' };

function toInteger(value) {
  if (typeof value === 'number') return Number.isInteger(value) ? value : null;
  const text = String(value ?? '').trim();
  return /^-?\d+$/.test(text) ? Number(text) : null;
}

/**
 * Đọc chuỗi như "1-5, 9, 12-15" thành danh sách vị trí đã sắp xếp, không trùng.
 * Trả về { positions, error } với error là chuỗi tiếng Việt hoặc null.
 */
export function parsePositionList(text, total) {
  const source = String(text ?? '').trim();
  if (!source) return { positions: [], error: 'Nhập ít nhất một vị trí mẫu.' };
  const found = new Set();
  for (const raw of source.split(',')) {
    const token = raw.trim();
    if (!token) return { positions: [], error: 'Có dấu phẩy thừa hoặc mục trống trong danh sách.' };
    const range = /^(\d+)\s*-\s*(\d+)$/.exec(token);
    const single = /^\d+$/.exec(token);
    if (!range && !single) return { positions: [], error: `"${token}" không hợp lệ. Dùng số hoặc khoảng như 3-7.` };
    const from = Number(range ? range[1] : token);
    const to = Number(range ? range[2] : token);
    if (from > to) return { positions: [], error: `Khoảng "${token}" bị ngược: số đầu phải nhỏ hơn hoặc bằng số sau.` };
    if (from < 1 || to > total) return { positions: [], error: `"${token}" nằm ngoài phạm vi 1–${total}.` };
    for (let position = from; position <= to; position += 1) found.add(position);
  }
  return { positions: [...found].sort((a, b) => a - b), error: null };
}

// Bộ sinh số giả ngẫu nhiên có seed (mulberry32), đủ cho việc chọn mẫu lặp lại được.
function seededRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomPositions(total, count, seed) {
  const pool = Array.from({ length: total }, (_, index) => index + 1);
  const next = seededRandom(seed);
  for (let i = 0; i < count; i += 1) {
    const j = i + Math.floor(next() * (total - i));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  return pool.slice(0, count).sort((a, b) => a - b);
}

/**
 * Kiểm tra phạm vi do người dùng nhập.
 * Trả về { ok, errors, selection, positions }.
 * errors là object theo tên trường (count, seed, start, end, text) để hiện lỗi đúng chỗ.
 * selection là bản đã chuẩn hóa thành số, dùng làm payload.
 */
export function validateScope(scope, total) {
  const errors = {};
  let selection = null;
  let positions = [];
  const mode = scope?.mode;

  if (!Number.isInteger(total) || total < 1) {
    return { ok: false, errors: { mode: 'Hãy chọn dataset trước.' }, selection: null, positions: [] };
  }

  if (mode === 'all') {
    selection = { mode };
    positions = Array.from({ length: total }, (_, index) => index + 1);
  } else if (mode === 'first' || mode === 'random') {
    const count = toInteger(scope.count);
    if (count === null || count < 1 || count > total) {
      errors.count = `Số mẫu phải là số nguyên từ 1 đến ${total}.`;
    }
    let seed = null;
    if (mode === 'random') {
      seed = toInteger(scope.seed);
      if (seed === null || seed < 0 || seed > 4294967295) errors.seed = 'Seed phải là số nguyên từ 0 đến 4294967295.';
    }
    if (!errors.count && !errors.seed) {
      selection = mode === 'first' ? { mode, count } : { mode, count, seed };
      positions = mode === 'first'
        ? Array.from({ length: count }, (_, index) => index + 1)
        : randomPositions(total, count, seed);
    }
  } else if (mode === 'range') {
    const start = toInteger(scope.start);
    const end = toInteger(scope.end);
    if (start === null || start < 1 || start > total) errors.start = `Vị trí bắt đầu phải từ 1 đến ${total}.`;
    if (end === null || end < 1 || end > total) errors.end = `Vị trí kết thúc phải từ 1 đến ${total}.`;
    if (!errors.start && !errors.end && start > end) errors.end = 'Vị trí kết thúc phải lớn hơn hoặc bằng vị trí bắt đầu.';
    if (!errors.start && !errors.end) {
      selection = { mode, start, end };
      positions = Array.from({ length: end - start + 1 }, (_, index) => start + index);
    }
  } else if (mode === 'list') {
    const parsed = parsePositionList(scope.text, total);
    if (parsed.error) errors.text = parsed.error;
    else {
      positions = parsed.positions;
      selection = { mode, positions };
    }
  } else {
    errors.mode = 'Hãy chọn cách chọn phạm vi mẫu.';
  }

  const ok = Object.keys(errors).length === 0 && selection !== null;
  return { ok, errors, selection: ok ? selection : null, positions: ok ? positions : [] };
}

/** Rút gọn danh sách vị trí đã sắp xếp thành chuỗi như "1–5, 9, 12–15". */
export function formatPositions(positions, limit = 8) {
  if (positions.length === 0) return '';
  const groups = [];
  let start = positions[0];
  let previous = positions[0];
  for (let i = 1; i <= positions.length; i += 1) {
    const value = positions[i];
    if (value === previous + 1) {
      previous = value;
      continue;
    }
    groups.push(start === previous ? `${start}` : `${start}–${previous}`);
    start = value;
    previous = value;
  }
  if (groups.length <= limit) return groups.join(', ');
  return `${groups.slice(0, limit).join(', ')}, … (+${groups.length - limit} nhóm)`;
}

export function describeSelection(selection, total) {
  if (!selection) return '';
  switch (selection.mode) {
    case 'first': return `${selection.count} mẫu đầu tiên`;
    case 'random': return `${selection.count} mẫu ngẫu nhiên (seed ${selection.seed})`;
    case 'range': return `Vị trí ${selection.start}–${selection.end}`;
    case 'list': return `Vị trí ${formatPositions(selection.positions)}`;
    case 'all': return `Toàn bộ ${total} mẫu`;
    default: return '';
  }
}
