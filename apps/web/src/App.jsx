import { useCallback, useEffect, useMemo, useState } from 'react';
import { classifyRunArchitecture, detectDatasetProfile } from '../../../shared/tasks.mjs';
import { getJson } from './api';
import { CaseDetail } from './components/CaseDetail';
import { CaseList } from './components/CaseList';
import { RunPicker } from './components/RunPicker';
import { RunHistoryHub, hasDetectHistory } from './components/RunHistoryHub';
import { MMHalDetect } from './components/MMHalDetect';
import { DetectionSummary } from './components/DetectionSummary';
import { UiIcon } from './components/UiIcon.jsx';
import { CASE_FILTERS, filterCases, pickDefaultCase, toCase } from './lib/cases';
import { formatMetric } from './lib/format';
import { readUrlState, writeUrlState } from './lib/url';

function metricIcon(key) {
  const value = String(key).toLowerCase();
  if (value.includes('precision')) return 'gauge';
  if (value.includes('recall')) return 'scanEye';
  if (value.includes('f1')) return 'activity';
  if (value.includes('accuracy')) return 'check';
  return 'chart';
}

export function App({
  detectMode = false,
  focusTarget = null,
  activeTasks = [],
  onActiveRunChange = null,
  onOpenDetect = null,
}) {
  const [initial] = useState(() => readUrlState());
  const [runs, setRuns] = useState(null);
  const [runId, setRunId] = useState(initial.runId);
  const [run, setRun] = useState(null);
  const [caseId, setCaseId] = useState(initial.caseId);
  const [filter, setFilter] = useState(() =>
    CASE_FILTERS.some((item) => item.id === initial.filter) ? initial.filter : 'all',
  );
  const [error, setError] = useState('');
  const [detection, setDetection] = useState(null);
  const [detectViewBackend, setDetectViewBackend] = useState('');
  const [savedSidecars, setSavedSidecars] = useState([]);
  const [modelFilter, setModelFilter] = useState('');
  const [datasetFilter, setDatasetFilter] = useState('');
  const runUrlFor = useCallback((id, viewBackend = '') => {
    const base = `/api/runs/${encodeURIComponent(id)}`;
    return viewBackend ? `${base}?detect_backend=${encodeURIComponent(viewBackend)}` : base;
  }, []);
  const refreshDetectedRun = useCallback((detectedId) => {
    getJson(runUrlFor(detectedId, detectViewBackend))
      .then((data) => setRun((current) => current?.run_id === detectedId ? data : current))
      .catch((err) => setError(err.message));
    getJson('/api/runs')
      .then(({ runs: allRuns }) => {
        setRuns(detectMode ? allRuns.filter((item) => item.can_detect) : allRuns);
      })
      .catch(() => {});
  }, [runUrlFor, detectViewBackend, detectMode]);
  const handleDetectState = useCallback((next) => {
    setDetection(next);
    if (next?.runId === runId && Array.isArray(next.savedSidecars)) {
      setSavedSidecars(next.savedSidecars);
    }
  }, [runId]);

  useEffect(() => {
    const controller = new AbortController();
    getJson('/api/runs', controller.signal)
      .then(({ runs: allRuns }) => {
        const list = detectMode ? allRuns.filter((item) => item.can_detect) : allRuns;
        setRuns(list);
        const requested = list.some((item) => item.run_id === initial.runId);
        const runningDetect = detectMode
          ? activeTasks.find((task) => task.kind === 'detect' && list.some((item) => item.run_id === task.run_id))
          : null;
        setRunId((current) => {
          if (current && list.some((item) => item.run_id === current)) return current;
          if (requested) return initial.runId;
          if (runningDetect) return runningDetect.run_id;
          return list[0]?.run_id ?? '';
        });
      })
      .catch((err) => {
        if (!controller.signal.aborted) setError(err.message);
      });
    return () => controller.abort();
  }, [initial, detectMode]);

  useEffect(() => {
    if (!detectMode || !focusTarget?.runId) return;
    setModelFilter('');
    setDatasetFilter('');
    setFilter('all');
    setError('');
    setDetectViewBackend(focusTarget.backend ?? '');
    setRunId((current) => {
      if (current === focusTarget.runId) return current;
      setRun(null);
      setCaseId('');
      return focusTarget.runId;
    });
  }, [detectMode, focusTarget]);

  useEffect(() => {
    if (onActiveRunChange) onActiveRunChange(runId);
  }, [onActiveRunChange, runId]);

  useEffect(() => {
    if (!runId) return;
    const controller = new AbortController();
    setRun(null);
    setError('');
    getJson(runUrlFor(runId, detectViewBackend), controller.signal)
      .then((data) => {
        setRun(data);
        const allCases = data.samples.map(toCase);
        setCaseId((previous) =>
          allCases.some((item) => item.sample_id === previous)
            ? previous
            : pickDefaultCase(allCases),
        );
      })
      .catch((err) => {
        if (!controller.signal.aborted) setError(err.message);
      });
    return () => controller.abort();
  }, [runId, detectViewBackend, runUrlFor]);

  const cases = useMemo(() => (run ? run.samples.map(toCase) : []), [run]);

  useEffect(() => {
    if (!run) return;
    const visible = filterCases(cases, filter);
    setCaseId((previous) =>
      visible.some((item) => item.sample_id === previous)
        ? previous
        : visible[0]?.sample_id ?? '',
    );
  }, [cases, filter, run]);

  useEffect(() => {
    if (runId) writeUrlState({ runId, caseId, filter });
  }, [runId, caseId, filter]);

  const selected = cases.find((item) => item.sample_id === caseId) ?? null;
  const canPreview = run?.source === 'worker'
    && (run.run_id.startsWith('web-') || run.run_id.startsWith('hb-web-'))
    && run.samples.some((sample) => sample.image_ref);
  const currentRunSummary = runs?.find((item) => item.run_id === run?.run_id) ?? null;
  const canDetect = Boolean(currentRunSummary?.can_detect);
  const modelRuns = (runs ?? []).filter((item) => !modelFilter || item.model.id === modelFilter);
  const visibleRuns = detectMode
    ? modelRuns.filter((item) => !datasetFilter || item.dataset.id === datasetFilter)
    : runs;
  const runArchitecture = run ? classifyRunArchitecture(run) : null;

  function changeRun(nextRunId, nextBackend = '') {
    if (nextRunId === runId) {
      if (nextBackend !== detectViewBackend) setDetectViewBackend(nextBackend);
      return;
    }
    setError('');
    setRun(null);
    setCaseId('');
    setFilter('all');
    setDetectViewBackend(nextBackend);
    setSavedSidecars([]);
    setRunId(nextRunId);
  }

  function sendRunToDetect(targetRunId) {
    changeRun(targetRunId, '');
    window.setTimeout(() => {
      document.getElementById('detect-controls-heading')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 120);
  }

  function changeFilterSelection(model, dataset) {
    setModelFilter(model);
    setDatasetFilter(dataset);
    const matching = runs.filter((item) =>
      (!model || item.model.id === model)
      && (!dataset || item.dataset.id === dataset));
    if (!matching.some((item) => item.run_id === runId)) changeRun(matching[0]?.run_id ?? '');
  }

  function inspectFinding(sampleId) {
    setFilter(cases.find((item) => item.sample_id === sampleId)?.verdict ?? 'all');
    setCaseId(sampleId);
    document.getElementById('detect-sample-detail')?.focus();
  }

  return (
      <main className={detectMode ? 'detect-page' : 'results-page'}>
        <div className={detectMode ? 'detect-page-heading' : 'results-heading'}>
          <section className="intro">
            <h1><UiIcon name={detectMode ? 'scanEye' : 'chart'} size={32} />{detectMode ? 'Phát hiện ảo giác' : 'Kết quả đánh giá mô hình'}</h1>
            <p>{detectMode
              ? 'Chọn lượt benchmark đã lưu để tự động kiểm tra ảo giác trên từng câu trả lời.'
              : 'Xem điểm tổng hợp và kiểm tra từng câu trả lời trong lượt benchmark.'}</p>
          </section>
          {visibleRuns?.length > 0 && (
            <RunPicker runs={visibleRuns} value={runId} onChange={changeRun} />
          )}
        </div>

        {error && (
          <p className="notice error" role="alert">{error}</p>
        )}
        {!error && !runs && <p role="status">Đang tải kết quả…</p>}
        {runs?.length === 0 && (
          detectMode ? (
            <section className="route-empty detect-empty-state" aria-labelledby="detect-empty-title">
              <span className="route-empty-icon"><UiIcon name="scanEye" size={32} /></span>
              <div className="route-empty-copy">
                <span className="route-empty-eyebrow">Chưa sẵn sàng</span>
                <h2 id="detect-empty-title">Chưa có lượt benchmark đủ điều kiện</h2>
                <p>Cần ít nhất một lượt benchmark đã có câu trả lời và ảnh đi kèm. Hãy tạo lượt chạy trước rồi quay lại đây để kiểm tra.</p>
                <a className="primary route-empty-action" href="#/create">Tạo benchmark</a>
              </div>
            </section>
          ) : (
            <p>Chưa có lượt chạy. Hãy nạp dữ liệu mẫu theo README.</p>
          )
        )}

        {detectMode && runs?.length > 0 && (
          <RunHistoryHub
            runs={runs}
            selectedRunId={runId}
            selectedSidecarBackend={detectViewBackend}
            modelFilter={modelFilter}
            datasetFilter={datasetFilter}
            onFilterChange={changeFilterSelection}
            onSelectRun={changeRun}
            onSendToDetect={sendRunToDetect}
          />
        )}
        {run && (
          <>
            {runArchitecture && (detectMode || runArchitecture.detected_count > 0) && (
              <div className={`run-arch-strip is-${runArchitecture.tone}`}>
                <span className={`arch-badge is-${runArchitecture.tone}`}>
                  <UiIcon name={runArchitecture.group === 'tri-jury' ? 'shield' : runArchitecture.group === 'hallusion' ? 'scanEye' : 'layers'} size={16} />
                  {runArchitecture.badge}
                </span>
                {runArchitecture.profile?.auto_detected && (
                  <span className="auto-route-tag">
                    <UiIcon name="sparkles" size={14} />Tự nhận diện theo dữ liệu
                  </span>
                )}
                <span className="run-arch-note">{runArchitecture.note}</span>
              </div>
            )}
            {!detectMode && <section className="results-overview" aria-label="Tổng quan lượt benchmark">
              {run.source === 'synthetic_demo' && (
                <p className="notice">
                  Dữ liệu giả lập dùng để thử giao diện. Điểm và nhận xét bên dưới là ví dụ minh họa.
                </p>
              )}
              <div className="metrics">
                <div>
                  <UiIcon className="kpi-icon" name="image" size={24} />
                  <span>Số mẫu có đầu ra</span>
                  <strong>{run.progress.outputs} / {run.progress.requested}</strong>
                </div>
                {(run.benchmark?.metrics ?? []).map((metric) => (
                  <div key={metric.key}>
                    <UiIcon className="kpi-icon" name={metricIcon(metric.key)} size={24} />
                    <span>{metric.label}</span>
                    <strong>{formatMetric(metric)}</strong>
                  </div>
                ))}
              </div>
              {run.benchmark && (
                <p className="protocol">
                  Giao thức <code>{run.benchmark.protocol}</code>
                  <span aria-hidden="true"> · </span>
                  {run.benchmark.evaluated_samples} mẫu được chấm
                </p>
              )}
              {canDetect && onOpenDetect && (() => {
                const prof = detectDatasetProfile(run);
                const detectedAlready = hasDetectHistory(currentRunSummary);
                const detectedCount = currentRunSummary?.detected_count ?? 0;
                const outputs = run.progress?.outputs ?? 0;
                return (
                  <div className="results-detect-handoff">
                    <div>
                      <strong>{detectedAlready ? 'Đã có kết quả phát hiện ảo giác' : 'Sẵn sàng chuyển sang Detect ảo giác'}</strong>
                      <p>
                        {detectedAlready
                          ? `Đã kiểm tra ${detectedCount}/${outputs} mẫu (${prof.label}). Mở trang Detect để xem chi tiết hoặc chạy thêm chế độ khác.`
                          : `Lượt benchmark này đã có ${outputs} câu trả lời đầu ra. Hệ thống sẽ tự nhận diện và dùng ${prof.label}.`}
                      </p>
                    </div>
                    <button
                      type="button"
                      className={detectedAlready ? 'secondary' : 'primary'}
                      onClick={() => onOpenDetect(run.run_id)}
                    >
                      <UiIcon name="scanEye" size={16} />
                      {detectedAlready ? 'Xem kết quả Detect →' : 'Chuyển sang Detect ảo giác →'}
                    </button>
                  </div>
                );
              })()}
            </section>}

            {detectMode && run.source === 'synthetic_demo' && (
              <p className="notice">
                Dữ liệu giả lập dùng để thử giao diện. Điểm và nhận xét bên dưới là ví dụ minh họa.
              </p>
            )}

            {canDetect && <MMHalDetect key={run.run_id} run={run} selected={selected}
              onState={handleDetectState} onComplete={refreshDetectedRun} />}
            {savedSidecars.length > 0 && (
              <section className="sidecar-history-bar" aria-label="Lịch sử kết quả Detect đã lưu">
                <span className="sidecar-history-label">
                  <UiIcon name="layers" size={16} />
                  <strong>Lịch sử kết quả Detect đã lưu:</strong>
                </span>
                <div className="sidecar-history-chips" role="group" aria-label="Chọn bản kết quả Detect để xem">
                  {savedSidecars.map((item, idx) => {
                    const activeBackend = detectViewBackend || savedSidecars[0]?.backend;
                    const isSelected = activeBackend === item.backend;
                    return (
                      <button
                        key={item.backend}
                        type="button"
                        className={`sidecar-history-chip${isSelected ? ' is-active' : ''}`}
                        aria-pressed={isSelected}
                        onClick={() => setDetectViewBackend(item.backend)}
                      >
                        <span>{item.label}</span>
                        <strong>{item.detected_count}/{item.total_count}</strong>
                        {idx === 0 && !detectViewBackend && <small>mặc định</small>}
                      </button>
                    );
                  })}
                </div>
              </section>
            )}
            {detectMode && <DetectionSummary
              cases={cases}
              errors={detection?.runId === run.run_id ? detection.errors : []}
              hallusionSummary={detection?.runId === run.run_id ? detection.hallusionSummary : null}
              onInspect={inspectFinding}
            />}

            <div className={`workspace${detectMode ? '' : ' results-workspace'}`}>
              <CaseList
                cases={cases}
                filter={filter}
                onFilterChange={setFilter}
                caseId={caseId}
                onSelect={setCaseId}
              />
              <div id={detectMode ? 'detect-sample-detail' : undefined} tabIndex={detectMode ? -1 : undefined}>
                <CaseDetail sample={selected}
                imageUrl={canPreview && selected?.image_ref
                  ? `/api/runs/${encodeURIComponent(run.run_id)}/samples/${encodeURIComponent(selected.sample_id)}/image`
                  : null}
                detectionError={detection?.runId === run.run_id
                  ? detection.errors.find((item) => item.sample_id === selected?.sample_id)?.error : null} />
              </div>
            </div>
          </>
        )}
      </main>
  );
}
