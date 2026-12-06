// Chọn backend cho giao diện benchmark.
//   VITE_BENCHMARK_BACKEND=mock (mặc định)  -> backend giả lập trong trình duyệt
//   VITE_BENCHMARK_BACKEND=http             -> gọi API thật (cần B02 có endpoint ghi)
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

export function createBackend(kind = import.meta.env?.VITE_BENCHMARK_BACKEND ?? 'mock') {
  if (kind === 'http') return createHttpBackend();
  return createMockBackend({ storage: browserStorage() });
}
