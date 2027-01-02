import { useState } from 'react';
import { classifyRunArchitecture, detectDatasetProfile } from '../../../../shared/tasks.mjs';
import { formatMetric } from '../lib/format';
import { UiIcon } from './UiIcon.jsx';

export function hasDetectHistory(item) {
  if (!item) return false;
  if (typeof item.has_detect_history === 'boolean') return item.has_detect_history;
  if ((item.detected_count ?? 0) > 0) return true;
  if (Array.isArray(item.saved_sidecars) && item.saved_sidecars.some((s) => (s.detected_count ?? 0) > 0)) return true;
  return false;
}

function detectorShortLabel(profile) {
  if (profile?.detector === 'tri-jury') return 'Tri-Jury v1';
  if (profile?.detector === 'hallusion') return 'HallusionBench';
  return 'Protocol tasks-v1';
}

function detectorTone(profile) {
  if (profile?.detector === 'tri-jury') return 'is-tri-jury';
  if (profile?.detector === 'hallusion') return 'is-hallusion';
  return 'is-legacy';
}

function shortRunId(id) {
  const s = String(id ?? '');
  return s.length > 22 ? `${s.slice(0, 14)}…${s.slice(-6)}` : s;
}

function benchmarkScoreBadge(item) {
  const metrics = item.benchmark?.metrics;
  if (!Array.isArray(metrics) || !metrics.length) return null;
  const primary = metrics.find((m) => ['average_score', 'accuracy', 'f1', 'hallucination_rate'].includes(m.key)) ?? metrics[0];
  return `${primary.label}: ${formatMetric(primary)}`;
}

export function RunHistoryHub({
  runs,
  selectedRunId,
  selectedSidecarBackend,
  modelFilter,
  datasetFilter,
  onFilterChange,
  onSelectRun,
  onSendToDetect,
}) {
  const allDetected = runs.filter(hasDetectHistory);
  const allReadyBenchmark = runs.filter((item) => !hasDetectHistory(item) && (item.progress?.outputs ?? 0) > 0);
  const [tab, setTab] = useState(() => (allDetected.length > 0 ? 'detect' : 'benchmark'));
  const [collapsed, setCollapsed] = useState(false);

  const modelOptions = new Map(runs.map(({ model }) => [model.id, model.label]));
  const modelFiltered = runs.filter((item) => !modelFilter || item.model.id === modelFilter);
  const datasetOptions = new Map(modelFiltered.map(({ dataset }) => [dataset.id, dataset.label || dataset.id]));
  const filteredRuns = modelFiltered.filter((item) => !datasetFilter || item.dataset.id === datasetFilter);

  const detectRuns = filteredRuns
    .filter(hasDetectHistory)
    .sort((a, b) => (b.detected_count ?? 0) - (a.detected_count ?? 0));

  const benchmarkRuns = [...filteredRuns]
    .filter((item) => (item.progress?.outputs ?? 0) > 0)
    .sort((a, b) => {
      const aRank = !hasDetectHistory(a) ? 0 : (a.detected_count ?? 0) < (a.progress?.outputs ?? 0) ? 1 : 2;
      const bRank = !hasDetectHistory(b) ? 0 : (b.detected_count ?? 0) < (b.progress?.outputs ?? 0) ? 1 : 2;
      if (aRank !== bRank) return aRank - bRank;
      return (b.progress?.outputs ?? 0) - (a.progress?.outputs ?? 0);
    });

  const readyCountFiltered = benchmarkRuns.filter((item) => !hasDetectHistory(item)).length;

  return (
    <section className="panel history-hub" aria-labelledby="history-hub-heading">
      <div className="history-hub-head">
        <div className="history-hub-title">
          <h2 id="history-hub-heading">
            <UiIcon name="layers" size={20} />
            Lịch sử Detect &amp; Kết quả Benchmark sẵn sàng Detect
          </h2>
          <p className="history-hub-sub">
            Tách riêng các lượt đã phát hiện ảo giác với các kết quả Benchmark có sẵn để chuyển sang Detect chỉ bằng 1 nút — hệ thống tự nhận diện bản chất dữ liệu, không cần chọn thuật toán thủ công.
          </p>
        </div>
        <button
          type="button"
          className="secondary history-collapse-btn"
          aria-expanded={!collapsed}
          onClick={() => setCollapsed((prev) => !prev)}
        >
          {collapsed ? `Mở lịch sử (${runs.length})` : 'Thu gọn'}
        </button>
      </div>

      <div className="history-hub-toolbar">
        <div className="history-tabs" role="tablist" aria-label="Phân loại lịch sử chạy">
          <button
            type="button"
            role="tab"
            id="tab-detect-history"
            aria-selected={tab === 'detect'}
            aria-controls="panel-detect-history"
            className={`history-tab${tab === 'detect' ? ' is-active' : ''}`}
            onClick={() => { setTab('detect'); setCollapsed(false); }}
          >
            <UiIcon name="scanEye" size={16} />
            <span>Lịch sử chạy Detect</span>
            <strong className="history-tab-count">{detectRuns.length}</strong>
          </button>
          <button
            type="button"
            role="tab"
            id="tab-benchmark-history"
            aria-selected={tab === 'benchmark'}
            aria-controls="panel-benchmark-history"
            className={`history-tab${tab === 'benchmark' ? ' is-active' : ''}`}
            onClick={() => { setTab('benchmark'); setCollapsed(false); }}
          >
            <UiIcon name="database" size={16} />
            <span>Lịch sử chạy Benchmark</span>
            <strong className="history-tab-count">{benchmarkRuns.length}</strong>
            {readyCountFiltered > 0 && (
              <span className="history-ready-pill">{readyCountFiltered} sẵn sàng Detect</span>
            )}
          </button>
        </div>

        <div className="history-filters">
          <label className="history-filter-field">
            <span>Mô hình</span>
            <select
              aria-label="Lọc lịch sử theo mô hình"
              value={modelFilter}
              onChange={(event) => onFilterChange(event.target.value, '')}
            >
              <option value="">Tất cả mô hình ({modelOptions.size})</option>
              {[...modelOptions].map(([id, label]) => (
                <option key={id} value={id}>{label}</option>
              ))}
            </select>
          </label>
          <label className="history-filter-field">
            <span>Dataset</span>
            <select
              aria-label="Lọc lịch sử theo dataset"
              value={datasetFilter}
              onChange={(event) => onFilterChange(modelFilter, event.target.value)}
            >
              <option value="">Tất cả dataset ({datasetOptions.size})</option>
              {[...datasetOptions].map(([id, label]) => (
                <option key={id} value={id}>{label}</option>
              ))}
            </select>
          </label>
        </div>
      </div>

      {!collapsed && tab === 'detect' && (
        <div
          id="panel-detect-history"
          role="tabpanel"
          aria-labelledby="tab-detect-history"
          className="history-list"
        >
          {detectRuns.length === 0 ? (
            <div className="history-empty">
              <p>Chưa có lượt chạy Detect nào khớp bộ lọc hiện tại.</p>
              {allReadyBenchmark.length > 0 && (
                <button type="button" className="primary" onClick={() => setTab('benchmark')}>
                  Xem {allReadyBenchmark.length} kết quả Benchmark sẵn sàng Detect →
                </button>
              )}
            </div>
          ) : (
            detectRuns.map((item) => {
              const profile = item.dataset_profile ?? detectDatasetProfile(item);
              const arch = item.architecture ?? classifyRunArchitecture(item);
              const outputs = item.progress?.outputs ?? 0;
              const detected = item.detected_count ?? 0;
              const remaining = Math.max(0, outputs - detected);
              const isSelected = item.run_id === selectedRunId;
              const sidecars = Array.isArray(item.saved_sidecars) ? item.saved_sidecars : [];
              return (
                <article key={item.run_id} className={`history-card${isSelected ? ' is-selected' : ''}`}>
                  <div className="history-card-main">
                    <div className="history-card-top">
                      <span className={`arch-badge is-compact ${detectorTone(profile)}`}>
                        {arch.badge}
                      </span>
                      <span className={`history-state-pill ${remaining === 0 ? 'is-done' : 'is-partial'}`}>
                        {remaining === 0 ? `Đã detect đủ ${detected}/${outputs} mẫu` : `Đã detect ${detected}/${outputs} · còn ${remaining} mẫu`}
                      </span>
                      <kbd title={item.run_id}>{shortRunId(item.run_id)}</kbd>
                    </div>
                    <strong className="history-card-title">
                      {item.dataset.label} <span className="history-dot">·</span> {item.model.label}
                    </strong>
                    {sidecars.length > 0 && (
                      <div className="history-sidecar-row" aria-label="Các bản kết quả Detect đã lưu">
                        {sidecars.map((sc) => {
                          const scActive = isSelected && (selectedSidecarBackend || sidecars[0]?.backend) === sc.backend;
                          return (
                            <button
                              key={sc.backend}
                              type="button"
                              className={`history-sidecar-pill${scActive ? ' is-active' : ''}`}
                              onClick={() => onSelectRun(item.run_id, sc.backend)}
                            >
                              {sc.label}: <strong>{sc.detected_count}/{sc.total_count}</strong>
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>
                  <div className="history-card-actions">
                    {isSelected ? (
                      <span className="history-viewing-badge">
                        <UiIcon name="check" size={14} />Đang xem
                      </span>
                    ) : (
                      <button
                        type="button"
                        className="secondary"
                        onClick={() => onSelectRun(item.run_id, '')}
                      >
                        Xem kết quả Detect
                      </button>
                    )}
                    {remaining > 0 && (
                      <button
                        type="button"
                        className="primary"
                        onClick={() => onSendToDetect(item.run_id)}
                      >
                        Detect tiếp ({remaining}) →
                      </button>
                    )}
                  </div>
                </article>
              );
            })
          )}
        </div>
      )}

      {!collapsed && tab === 'benchmark' && (
        <div
          id="panel-benchmark-history"
          role="tabpanel"
          aria-labelledby="tab-benchmark-history"
          className="history-list"
        >
          {benchmarkRuns.length === 0 ? (
            <div className="history-empty">
              <p>Chưa có lượt chạy Benchmark nào có đầu ra khớp bộ lọc. Hãy chạy suy luận ở tab <strong>Tạo benchmark</strong> trước.</p>
              <a className="primary" href="#/create">Tạo benchmark mới</a>
            </div>
          ) : (
            benchmarkRuns.map((item) => {
              const profile = item.dataset_profile ?? detectDatasetProfile(item);
              const outputs = item.progress?.outputs ?? 0;
              const requested = item.progress?.requested ?? outputs;
              const detected = item.detected_count ?? 0;
              const alreadyDetected = hasDetectHistory(item);
              const remaining = Math.max(0, outputs - detected);
              const scoreText = benchmarkScoreBadge(item);
              const isSelected = item.run_id === selectedRunId;
              return (
                <article
                  key={item.run_id}
                  className={`history-card${isSelected ? ' is-selected' : ''}${!alreadyDetected ? ' is-ready-highlight' : ''}`}
                >
                  <div className="history-card-main">
                    <div className="history-card-top">
                      <span className={`history-state-pill ${!alreadyDetected ? 'is-ready' : remaining > 0 ? 'is-partial' : 'is-done'}`}>
                        {!alreadyDetected
                          ? 'Chưa Detect · Sẵn sàng'
                          : remaining > 0
                            ? `Đã Detect ${detected}/${outputs} · còn ${remaining} mẫu`
                            : `Đã Detect đủ (${detected}/${outputs})`}
                      </span>
                      <span className={`arch-badge is-compact ${detectorTone(profile)}`}>
                        Tự động: {detectorShortLabel(profile)}
                      </span>
                      {scoreText && <span className="history-score-pill">{scoreText}</span>}
                      <kbd title={item.run_id}>{shortRunId(item.run_id)}</kbd>
                    </div>
                    <strong className="history-card-title">
                      {item.dataset.label} <span className="history-dot">·</span> {item.model.label}
                    </strong>
                    <p className="history-card-meta">
                      Đầu ra Benchmark: <strong>{outputs}/{requested} mẫu</strong>
                      {' · '}
                      {profile.label}
                    </p>
                  </div>
                  <div className="history-card-actions">
                    <button
                      type="button"
                      className={!alreadyDetected || remaining > 0 ? 'primary' : 'secondary'}
                      onClick={() => onSendToDetect(item.run_id)}
                    >
                      {!alreadyDetected
                        ? 'Chuyển sang Detect →'
                        : remaining > 0
                          ? `Detect tiếp (${remaining}) →`
                          : 'Mở Detect / Đổi chế độ →'}
                    </button>
                  </div>
                </article>
              );
            })
          )}
        </div>
      )}
    </section>
  );
}
