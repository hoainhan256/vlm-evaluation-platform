import { CATALOG_SOURCE } from './catalog.js';

/** Thông báo rõ nguồn dữ liệu: giả lập hay API thật, để không ai nhầm kết quả giả với kết quả thật. */
export function BackendNotice({ backend, catalogSource }) {
  if (backend.mode === 'mock') {
    return (
      <p className="notice" role="note">
        <strong>Đang ở chế độ giả lập.</strong> Job chạy ngay trong trình duyệt, không dùng GPU hay API.
        Mọi đầu ra đều là văn bản giả lập.
        {catalogSource === CATALOG_SOURCE && ' Danh mục model và dataset đến từ fixture.'}
        {' '}
        Để chạy pilot thật, bật cấu hình worker và đặt <code>VITE_BENCHMARK_BACKEND=http</code>.
      </p>
    );
  }
  return <p className="notice" role="note">Đang dùng API thật qua <code>/api</code>.</p>;
}
