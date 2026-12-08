// Chọn backend cho giao diện benchmark.
//   VITE_BENCHMARK_BACKEND=http (mặc định) -> gọi API thật
//   VITE_BENCHMARK_BACKEND=mock           -> backend giả lập trong trình duyệt
// Đặt biến trong apps/web/.env.local (xem apps/web/.env.example).

import { createHttpBackend } from './httpBackend.js';
import { createMockBackend } from './mockBackend.js';

function browserStorage() {
  try {
    const storage = globalThis.localStorage;
    if (!storage) return null;
    storage.setItem('vlm.benchmark.probe', '1');
    storage.removeItem('vlm.benchmark.probe');
    return storage;
  } catch {
    return null;
  }
}

export function createBackend(kind = import.meta.env?.VITE_BENCHMARK_BACKEND ?? 'http') {
  if (kind === 'http') return createHttpBackend();
  return createMockBackend({ storage: browserStorage() });
}
