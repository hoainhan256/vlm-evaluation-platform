import { API_PROVIDER_PRESETS, GEMINI_DEFAULTS, MMHAL_BACKENDS, isMMHal, runPlan, labels } from '../../../../shared/tasks.mjs';
import { useEffect, useRef, useState } from 'react';
import { usePolling } from '../benchmark/usePolling';
import { UiIcon } from './UiIcon.jsx';
import { HelpTooltip } from './HelpTooltip.jsx';
import { TOOLTIPS } from '../lib/tooltips.js';
import { formatElapsed, notifyActivityChanged, requestResumeTask, requestStopTask } from '../lib/activity.js';

async function requestDetection(runId, selection, query = '') {
  const url = `/api/runs/${encodeURIComponent(runId)}/detect${query ? `?${query}` : ''}`;
  const response = await fetch(url, selection === undefined ? undefined : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(selection),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ?? `Không thể kiểm tra lượt chạy (HTTP ${response.status}).`);
  return data;
}

export function MMHalDetect({ run, selected, onState, onComplete }) {
  const [submitting, setSubmitting] = useState(false);
  const [pendingJob, setPendingJob] = useState(null);
  const [count, setCount] = useState('');
  const [error, setError] = useState('');
  const [controlling, setControlling] = useState(false);
  const [backend, setBackend] = useState('tri-jury');
  const [apiProvider, setApiProvider] = useState(GEMINI_DEFAULTS.provider);
  const [apiBaseUrl, setApiBaseUrl] = useState(GEMINI_DEFAULTS.base_url);
  const [apiModel, setApiModel] = useState(GEMINI_DEFAULTS.model);
  const [apiVisionMode, setApiVisionMode] = useState(GEMINI_DEFAULTS.vision_mode);
  const [apiKey, setApiKey] = useState('');
  const [nowMs, setNowMs] = useState(() => Date.now());
  const seenResult = useRef('');
  const syncedJobId = useRef('');
  const mmhal = isMMHal(run);

  const queryParams = mmhal ? new URLSearchParams({
    backend,
    ...(backend === 'tri-jury-api' ? {
      api_provider: apiProvider,
      api_base_url: apiBaseUrl,
      api_model: apiModel,
      api_vision_mode: apiVisionMode,
    } : {}),
  }).toString() : '';

  const { data, error: pollError, refresh } = usePolling(
    () => requestDetection(run.run_id, undefined, queryParams),
    pendingJob ? 1000 : 4000,
    [run.run_id, queryParams],
  );
  const job = data?.job;
  const waiting = job?.status === 'queued' || job?.status === 'running';
  const paused = job?.status === 'failed' && Boolean(job?.paused);
  const busy = submitting || waiting || Boolean(pendingJob);
  const plans = run.samples.filter((s) => s.status === 'completed').map((s) => runPlan(run, s));
  const visual = plans.filter((p) => p.mode === 'visual').length;
  const canInspect = (sample) => runPlan(run, sample).mode !== 'visual' || Boolean(sample.image_ref);
  const remainingCount = data?.remaining_count ?? 0;
  const requestedCount = count === '' ? Math.min(10, remainingCount) : Number(count);
  const validCount = Number.isInteger(requestedCount) && requestedCount > 0 && requestedCount <= remainingCount;
  const canInspectSelected = selected && canInspect(selected) && (selected.status === 'completed'
    || (selected.status === 'failed' && !selected.metadata.hub_protocol));
  const selectedBackendMeta = MMHAL_BACKENDS.find((item) => item.id === backend) ?? MMHAL_BACKENDS[0];
  const providerMeta = API_PROVIDER_PRESETS[apiProvider] ?? GEMINI_DEFAULTS;
  const apiReady = backend !== 'tri-jury-api' || (Boolean(apiBaseUrl.trim()) && Boolean(apiModel.trim())
    && (Boolean(apiKey.trim()) || Boolean(data?.api_key_configured)));

  useEffect(() => {
    if (!busy) return undefined;
    setNowMs(Date.now());
    const timer = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [busy]);

  useEffect(() => {
    if (pendingJob === job?.job_id) setPendingJob(null);
    if (waiting && job?.detect_config?.backend && syncedJobId.current !== job.job_id) {
      syncedJobId.current = job.job_id;
      const cfg = job.detect_config;
      if (cfg.backend !== backend) setBackend(cfg.backend);
      if (cfg.backend === 'tri-jury-api') {
        if (cfg.api_provider) setApiProvider(cfg.api_provider);
        if (cfg.api_base_url) setApiBaseUrl(cfg.api_base_url);
        if (cfg.api_model) setApiModel(cfg.api_model);
        if (cfg.api_vision_mode) setApiVisionMode(cfg.api_vision_mode);
      }
    }
    if (data) onState({ runId: run.run_id, errors: data.errors });
    const resultKey = job && `${job.job_id}:${job.result?.attempted_count ?? 0}:${waiting}`;
    if (job && (!waiting || job.result) && seenResult.current !== resultKey) {
      seenResult.current = resultKey;
      onComplete(run.run_id);
    }
  }, [data, job, waiting, pendingJob, backend, onState, onComplete, run.run_id]);

  function onProviderChange(nextProvider) {
    setApiProvider(nextProvider);
    const preset = API_PROVIDER_PRESETS[nextProvider];
    if (preset) {
      setApiBaseUrl(preset.base_url);
      setApiModel(preset.model);
      setApiVisionMode(preset.vision_mode);
    }
  }

  async function stopCurrent() {
    if (!job?.job_id || controlling) return;
    setControlling(true);
    setError('');
    try {
      await requestStopTask('detect', job.job_id);
      refresh();
    } catch (err) {
      setError(err.message);
    } finally {
      setControlling(false);
    }
  }

  async function resumePaused() {
    if (!job?.job_id || controlling) return;
    setControlling(true);
    setError('');
    try {
      await requestResumeTask('detect', job.job_id, { apiKey: apiKey.trim() || undefined });
      setPendingJob(job.job_id);
      refresh();
    } catch (err) {
      setError(err.message);
    } finally {
      setControlling(false);
    }
  }

  async function start(selection) {
    setSubmitting(true);
    setError('');
    try {
      const payload = mmhal ? {
        ...selection,
        backend,
        ...(backend === 'tri-jury-api' ? {
          api_provider: apiProvider,
          api_base_url: apiBaseUrl.trim(),
          api_model: apiModel.trim(),
          api_vision_mode: apiVisionMode,
          ...(apiKey.trim() ? { api_key: apiKey.trim() } : {}),
        } : {}),
      } : selection;
      const next = await requestDetection(run.run_id, payload);
      setPendingJob(next.job_id);
      notifyActivityChanged();
      refresh();
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <section className="panel detect-controls" aria-labelledby="detect-controls-heading">
      <div className="detect-controls-head">
        <h2 id="detect-controls-heading"><UiIcon name="shield" size={20} />Kiểm tra câu trả lời</h2>
        {mmhal && <span className="chip detect-method-chip">{selectedBackendMeta.detector_id}</span>}
      </div>
      {mmhal ? (
        <>
          <p className="detect-controls-desc">{selectedBackendMeta.description} Câu đúng ý vẫn có thể chứa ảo giác. Đây là nhận định tự động, độc lập với điểm benchmark và đáp án chuẩn.</p>
          <div className="detect-config">
            <div className="detect-field">
              <span className="field-label-row">
                <label htmlFor="mmhal-detect-backend">Giám khảo phân xử (Tri-Jury v1)</label>
                <HelpTooltip {...TOOLTIPS.mmhalBackend} />
              </span>
              <select id="mmhal-detect-backend" value={backend} disabled={busy} onChange={(e) => setBackend(e.target.value)}>
                {MMHAL_BACKENDS.map((item) => (
                  <option key={item.id} value={item.id}>{item.label}</option>
                ))}
              </select>
            </div>
            <p className="detect-mode-hint">
              <UiIcon name={backend === 'tri-jury' ? 'shield' : 'sparkles'} size={16} />
              <span>{backend === 'tri-jury'
                ? 'Chạy hoàn toàn trên máy, không tốn phí API và không gửi ảnh ra ngoài.'
                : 'Chỉ gọi API trên ~30% ca 2 giám khảo đầu bất đồng; hợp khi muốn phân xử nhanh bằng Gemini 2.5.'}</span>
            </p>
          </div>
          {backend === 'tri-jury-api' && (
            <div className="detect-api-grid">
              <div className="detect-field">
                <span className="field-label-row">
                  <label htmlFor="mmhal-detect-provider">Nhà cung cấp API phân xử</label>
                  <HelpTooltip {...TOOLTIPS.apiProvider} />
                </span>
                <select id="mmhal-detect-provider" value={apiProvider} disabled={busy} onChange={(e) => onProviderChange(e.target.value)}>
                  {Object.values(API_PROVIDER_PRESETS).map((preset) => (
                    <option key={preset.provider} value={preset.provider}>{preset.label}</option>
                  ))}
                </select>
              </div>
              <div className="detect-field">
                <span className="field-label-row">
                  <label htmlFor="mmhal-detect-vision-mode">Chế độ đọc ảnh</label>
                  <HelpTooltip {...TOOLTIPS.apiVisionMode} />
                </span>
                <select id="mmhal-detect-vision-mode" value={apiVisionMode} disabled={busy} onChange={(e) => setApiVisionMode(e.target.value)}>
                  <option value="api_vision">Chỉ Vision API (khuyên dùng cho Gemini)</option>
                  <option value="auto">Tự động (Vision API, fallback VLM cục bộ)</option>
                  <option value="local_vision_bridge">VLM cục bộ đọc ảnh + API phân tích</option>
                </select>
              </div>
              <div className="detect-field">
                <span className="field-label-row">
                  <label htmlFor="mmhal-detect-base-url">API Base URL</label>
                  <HelpTooltip {...TOOLTIPS.apiBaseUrl} />
                </span>
                <input id="mmhal-detect-base-url" type="url" value={apiBaseUrl} disabled={busy}
                  placeholder={providerMeta.base_url}
                  onChange={(e) => setApiBaseUrl(e.target.value)} />
              </div>
              <div className="detect-field">
                <span className="field-label-row">
                  <label htmlFor="mmhal-detect-model">Model ID</label>
                  <HelpTooltip {...TOOLTIPS.apiModel} />
                </span>
                <input id="mmhal-detect-model" type="text" value={apiModel} disabled={busy}
                  placeholder={providerMeta.model}
                  onChange={(e) => setApiModel(e.target.value)} />
              </div>
              <div className="detect-field detect-field-wide">
                <span className="field-label-row">
                  <label htmlFor="mmhal-detect-api-key">API Key {data?.api_key_configured ? '(đã cấu hình trong .env, có thể để trống)' : '(không lưu vào DB/Git)'}</label>
                  <HelpTooltip {...TOOLTIPS.apiKey} />
                </span>
                <input id="mmhal-detect-api-key" type="password" value={apiKey} disabled={busy} autoComplete="off"
                  placeholder={data?.api_key_configured ? 'Đang dùng GEMINI_API_KEY / MMHAL_API_KEY' : providerMeta.key_placeholder}
                  onChange={(e) => setApiKey(e.target.value)} />
              </div>
            </div>
          )}
        </>
      ) : (
        <div className="detect-controls-desc">
          <p>Tự chọn phép kiểm tra theo từng câu hỏi. Trong {plans.length} đầu ra, {plans.length - visual} mẫu dùng nhãn đã lưu và {visual} mẫu cần đọc ảnh.</p>
          {visual > 0 && <p>SmolVLM2 kiểm tra chi tiết trên ảnh. Thiếu tham chiếu độc lập sẽ giữ trạng thái chưa kết luận.</p>}
        </div>
      )}
      <div className="detect-meta">
        {selected && <span className="detect-meta-item"><UiIcon name="scanEye" size={16} />Mẫu <strong>{selected.sample_id}</strong> · {runPlan(run, selected).tasks.map((id) => labels[id]).join(' · ')}</span>}
        {data && <span className="detect-meta-item"><UiIcon name="layers" size={16} />Còn <strong>{remainingCount}</strong> mẫu đủ điều kiện chưa kiểm tra{mmhal ? ` (${selectedBackendMeta.detector_id})` : ''}.</span>}
      </div>
      <div className="detect-actions">
        <div className="detect-field detect-count">
          <span className="field-label-row">
            <label htmlFor="mmhal-detect-count">Số mẫu cần kiểm tra</label>
            <HelpTooltip {...TOOLTIPS.detectActions} />
          </span>
          <input id="mmhal-detect-count" type="number" min={1} max={remainingCount} step={1} value={count}
            placeholder={String(requestedCount)}
            disabled={busy || !remainingCount} onChange={(event) => setCount(event.target.value)} />
        </div>
        <div className="detect-buttons">
          <button type="button" className="primary" disabled={busy || !validCount || !apiReady}
            onClick={() => start({ scope: 'next', count: requestedCount })}>
            Kiểm tra theo số lượng
          </button>
          <button type="button" className="secondary" disabled={busy || !remainingCount || !apiReady}
            onClick={() => start({ scope: 'all' })}>
            Kiểm tra toàn bộ mẫu còn lại ({remainingCount})
          </button>
          {canInspectSelected && (
            <button type="button" className="secondary" disabled={busy || !apiReady} onClick={() => start({ sample_ids: [selected.sample_id] })}>
              {selected.status === 'failed' ? 'Suy luận lại và kiểm tra mẫu này' : 'Chỉ kiểm tra mẫu đang xem'}
            </button>
          )}
        </div>
      </div>
      {backend === 'tri-jury-api' && !apiReady && <p className="notice detect-status">Nhập API key (hoặc cấu hình <code>GEMINI_API_KEY</code> / <code>MMHAL_API_KEY</code> trong <code>.env</code>) để chạy giám khảo phân xử API.</p>}
      {remainingCount > 0 && !validCount && <p className="field-error detect-status">Nhập số nguyên từ 1 đến {remainingCount}.</p>}
      {busy && (
        <div className="notice detect-status detect-running" role="status" aria-live="polite">
          <div className="detect-running-head">
            <span className="activity-spinner is-teal" aria-hidden="true" />
            <strong>
              {waiting && job.depends_on && job.status === 'queued'
                ? 'Đang chờ suy luận những mẫu còn thiếu đầu ra…'
                : (job?.result?.attempted_count ?? 0) === 0
                  ? 'Đang nạp mô hình và xử lý lô đầu tiên…'
                  : 'Đang kiểm tra ảo giác…'}
            </strong>
            {job?.started_at && (
              <span className="detect-running-elapsed">
                <UiIcon name="clock" size={16} />
                {formatElapsed(job.started_at, nowMs)}
              </span>
            )}
            {waiting && (
              <button
                type="button"
                className="inline-stop-btn"
                disabled={controlling}
                onClick={stopCurrent}
              >
                {controlling ? 'Đang ngưng…' : 'Ngưng'}
              </button>
            )}
          </div>
          {waiting && (() => {
            const total = job.sample_ids.length || 0;
            const done = job.result?.attempted_count ?? 0;
            const pct = total > 0 ? Math.round((done / total) * 100) : 0;
            const indeterminate = total === 0 || done === 0;
            return (
              <>
                <p>
                  Đã xử lý <strong>{done}/{total}</strong> mẫu ({indeterminate ? 'đang xử lý lô 1' : `${pct}%`})
                  {job.detect_config?.backend === 'tri-jury-api' ? ` · API (${job.detect_config.api_model || apiModel})` : ' · Cục bộ (Gemma-4-12B)'}.
                </p>
                {indeterminate && mmhal && (
                  <p className="detect-running-note">
                    Tiến độ được lưu và cộng dồn sau mỗi lô 4 mẫu, nên trong vài phút đầu số mẫu vẫn hiển thị 0/{total}.
                  </p>
                )}
                <div
                  className={`detect-progress-bar${indeterminate ? ' is-indeterminate' : ' is-active'}`}
                  role="progressbar"
                  aria-valuemin={0}
                  aria-valuemax={total}
                  aria-valuenow={indeterminate ? undefined : done}
                >
                  <span style={indeterminate ? undefined : { width: `${Math.max(pct, 3)}%` }} />
                </div>
              </>
            );
          })()}
        </div>
      )}
      {paused && !busy && (
        <div className="notice detect-status detect-paused" role="status">
          <div className="detect-paused-head">
            <UiIcon name="clock" size={16} />
            <strong>Đã tạm ngưng lượt Detect</strong>
            <span className="detect-paused-count">
              {job.result?.attempted_count ?? 0}/{job.sample_ids.length} mẫu đã lưu
            </span>
          </div>
          <p>{job.error || 'Các mẫu đã chạy theo lô vẫn được lưu an toàn. Bấm Tiếp tục để chạy nốt phần còn lại.'}</p>
          <div className="detect-paused-actions">
            <button
              type="button"
              className="primary inline-resume-btn"
              disabled={controlling}
              onClick={resumePaused}
            >
              {controlling ? 'Đang nối lại…' : 'Tiếp tục chạy phần còn lại'}
            </button>
          </div>
        </div>
      )}
      {job?.status === 'completed' && <p className="notice detect-status" role="status">
        Đã kiểm tra {job.result.processed_sample_ids.length} mẫu.
        {job.result.technical_error_count > 0 && ` Lỗi kỹ thuật ở ${job.result.technical_error_count} mẫu.`}
        {job.result.missing_inference_sample_ids.length > 0 && ` Còn ${job.result.missing_inference_sample_ids.length} mẫu thiếu đầu ra.`}
      </p>}
      {(error || (!paused && job?.error) || pollError) && <p className="notice error detect-status" role="alert">{error || (!paused ? job?.error : '') || pollError.message}</p>}
    </section>
  );
}
