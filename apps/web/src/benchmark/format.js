// Định dạng hiển thị dùng chung cho các màn hình benchmark.

/** Nhận mili-giây epoch hoặc chuỗi ISO 8601 (API thật có thể trả một trong hai). Không đọc được thì trả null. */
export function toMs(value) {
  if (value == null || value === '') return null;
  const ms = typeof value === 'number' ? value : Date.parse(value);
  return Number.isFinite(ms) ? ms : null;
}

/** "04/12 07:35:05": ngày/tháng rồi giờ, theo múi giờ của trình duyệt. */
export function formatDateTime(value) {
  const ms = toMs(value);
  if (ms === null) return '—';
  const date = new Date(ms);
  const two = (value) => String(value).padStart(2, '0');
  return `${two(date.getDate())}/${two(date.getMonth() + 1)} ${two(date.getHours())}:${two(date.getMinutes())}:${two(date.getSeconds())}`;
}

/** 65_000 -> "1 phút 5 giây". Dưới 1 giây hiển thị "< 1 giây". */
export function formatDuration(ms) {
  if (ms == null || ms < 0) return '—';
  const totalSeconds = Math.floor(ms / 1000);
  if (totalSeconds < 1) return '< 1 giây';
  const hours = Math.floor(totalSeconds / 3600);
  const minutes = Math.floor((totalSeconds % 3600) / 60);
  const seconds = totalSeconds % 60;
  const parts = [];
  if (hours) parts.push(`${hours} giờ`);
  if (minutes) parts.push(`${minutes} phút`);
  if (seconds && !hours) parts.push(`${seconds} giây`);
  return parts.join(' ');
}

/** Cùng quy ước với giao diện kết quả: ratio là tỷ lệ 0–1. */
export function formatMetric(metric) {
  if (metric.unit === 'ratio') {
    return metric.value.toLocaleString('vi-VN', { style: 'percent', maximumFractionDigits: 2 });
  }
  const value = metric.value.toLocaleString('vi-VN', { maximumFractionDigits: 2 });
  return metric.maximum ? `${value} / ${metric.maximum}` : value;
}
