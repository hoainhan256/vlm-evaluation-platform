import { useCallback, useEffect, useMemo, useState } from 'react';
import { getJson } from './api';
import { CaseDetail } from './components/CaseDetail';
import { CaseList } from './components/CaseList';
import { RunPicker } from './components/RunPicker';
import { MMHalDetect } from './components/MMHalDetect';
import { DetectionSummary } from './components/DetectionSummary';
import { CASE_FILTERS, filterCases, pickDefaultCase, toCase } from './lib/cases';
import { formatMetric } from './lib/format';
import { readUrlState, writeUrlState } from './lib/url';

export function App({ detectMode = false }) {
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
  const [modelFilter, setModelFilter] = useState('');
  const [datasetFilter, setDatasetFilter] = useState('');
  const refreshDetectedRun = useCallback((detectedId) => {
    getJson(`/api/runs/${encodeURIComponent(detectedId)}`)
      .then((data) => setRun((current) => current?.run_id === detectedId ? data : current))
      .catch((err) => setError(err.message));
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    getJson('/api/runs', controller.signal)
      .then(({ runs: allRuns }) => {
        const list = detectMode ? allRuns.filter((item) => item.can_detect) : allRuns;
        setRuns(list);
        const requested = list.some((item) => item.run_id === initial.runId);
        setRunId(requested ? initial.runId : list[0]?.run_id ?? '');
      })
      .catch((err) => {
        if (!controller.signal.aborted) setError(err.message);
      });
    return () => controller.abort();
  }, [initial, detectMode]);

  useEffect(() => {
    if (!runId) return;
    const controller = new AbortController();
    setRun(null);
    setError('');
    getJson(`/api/runs/${encodeURIComponent(runId)}`, controller.signal)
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
  }, [runId]);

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
  const canPreview = run?.source === 'worker' && run.run_id.startsWith('web-') &&
    run.samples.some((sample) => sample.image_ref);
  const canDetect = runs?.some((item) => item.run_id === run?.run_id && item.can_detect);
  const modelOptions = new Map((runs ?? []).map(({ model }) => [model.id, model.label]));
  const modelRuns = (runs ?? []).filter((item) => !modelFilter || item.model.id === modelFilter);
  const datasetOptions = new Map(modelRuns.map(({ dataset }) => [dataset.id, dataset.id]));
  const visibleRuns = detectMode
    ? modelRuns.filter((item) => !datasetFilter || item.dataset.id === datasetFilter)
    : runs;

  function changeRun(nextRunId) {
    if (nextRunId === runId) return;
    setError('');
    setRun(null);
    setCaseId('');
    setFilter('all');
    setRunId(nextRunId);
  }

  function changeSelection(model, dataset) {
    setModelFilter(model);
    setDatasetFilter(dataset);
    const matching = runs.filter((item) =>
      (!model || item.model.id === model) && (!dataset || item.dataset.id === dataset));
    if (!matching.some((item) => item.run_id === runId)) changeRun(matching[0]?.run_id ?? '');
  }

  function inspectFinding(sampleId) {
    setFilter(cases.find((item) => item.sample_id === sampleId)?.verdict ?? 'all');
    setCaseId(sampleId);
    document.getElementById('detect-sample-detail')?.focus();
  }

  return (
      <main>
        <section className="intro">
          <h1>{detectMode ? 'Phát hiện ảo giác' : 'Kết quả đánh giá mô hình'}</h1>
          <p>{detectMode
            ? 'Chọn mô hình, dataset và lượt benchmark đã lưu để kiểm tra câu trả lời theo giao thức tương ứng.'
            : 'Xem điểm benchmark và đối chiếu từng câu trả lời với bằng chứng.'}</p>
        </section>

        {error && (
          <p className="notice error" role="alert">{error}</p>
        )}
        {!error && !runs && <p role="status">Đang tải kết quả…</p>}
        {runs?.length === 0 && (
          <p>{detectMode
            ? 'Chưa có lượt benchmark đủ điều kiện. Hãy chạy benchmark trước.'
            : 'Chưa có lượt chạy. Hãy nạp dữ liệu mẫu theo README.'}</p>
        )}

        {detectMode && runs?.length > 0 && (
          <div className="detect-filters">
            <label className="run-select">
              Mô hình
              <select value={modelFilter} onChange={(event) => changeSelection(event.target.value, '')}>
                <option value="">Tất cả mô hình</option>
                {[...modelOptions].map(([id, label]) => <option key={id} value={id}>{label}</option>)}
              </select>
            </label>
            <label className="run-select">
              Dataset
              <select value={datasetFilter} onChange={(event) => changeSelection(modelFilter, event.target.value)}>
                <option value="">Tất cả dataset</option>
                {[...datasetOptions].map(([id, label]) => <option key={id} value={id}>{label}</option>)}
              </select>
            </label>
          </div>
        )}
        {visibleRuns?.length > 0 && (
          <RunPicker runs={visibleRuns} value={runId} onChange={changeRun} />
        )}

        {run && (
          <>
            {run.source === 'synthetic_demo' && (
              <p className="notice">
                Dữ liệu giả lập dùng để thử giao diện. Điểm và nhận xét bên dưới là ví dụ minh họa.
              </p>
            )}

            {canDetect && <MMHalDetect key={run.run_id} run={run} selected={selected}
              onState={setDetection} onComplete={refreshDetectedRun} />}
            {detectMode && <DetectionSummary cases={cases}
              errors={detection?.runId === run.run_id ? detection.errors : []} onInspect={inspectFinding} />}

            {!detectMode && <div className="metrics">
              <div>
                <span>Số mẫu có đầu ra</span>
                <strong>{run.progress.outputs} / {run.progress.requested}</strong>
              </div>
              {(run.benchmark?.metrics ?? []).map((metric) => (
                <div key={metric.key}>
                  <span>{metric.label}</span>
                  <strong>{formatMetric(metric)}</strong>
                </div>
              ))}
            </div>}

            {!detectMode && run.benchmark && (
              <p className="protocol">
                Giao thức: <code>{run.benchmark.protocol}</code> ·{' '}
                {run.benchmark.evaluated_samples} mẫu được chấm
              </p>
            )}

            <div className="workspace">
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
