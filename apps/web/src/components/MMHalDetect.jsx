import {
  API_PROVIDER_PRESETS,
  EXECUTION_MODES,
  GEMINI_DEFAULTS,
  HALLUSION_BACKENDS,
  MMHAL_BACKENDS,
  TRI_JURY_PRESETS,
  TRI_JURY_SLOTS,
  deriveBackendFromSlots,
  detectDatasetProfile,
  isHallusionBench,
  isMMHal,
  labels,
  normalizeSlotModes,
  runPlan,
  slotModesUse,
} from '../../../../shared/tasks.mjs';
import { useEffect, useRef, useState } from 'react';
import { usePolling } from '../benchmark/usePolling';
import { UiIcon } from './UiIcon.jsx';
import { HelpTooltip } from './HelpTooltip.jsx';
import { CloudGpuPanel } from './CloudGpuPanel.jsx';
import { TOOLTIPS } from '../lib/tooltips.js';
import { estimateTaskEta, formatElapsed, getKagglePhaseBadge, notifyActivityChanged, requestResumeTask, requestStopTask } from '../lib/activity.js';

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

function matchingPresetId(slotModes) {
  const found = TRI_JURY_PRESETS.find((preset) => (
    preset.slot_modes.v10 === slotModes.v10
    && preset.slot_modes.internvl === slotModes.internvl
    && preset.slot_modes.gemma4 === slotModes.gemma4
  ));
  return found ? found.id : 'custom';
}

function kaggleGpuShort(gpu) {
  if (gpu === 'NvidiaTeslaP100') return 'P100';
  if (gpu === 'None') return 'CPU';
  return 'T4 x2';
}

function slotSummaryLabel(slotModes, cloudPlatform, cloudGpu, apiModel) {
  const cloudTag = cloudPlatform === 'kaggle_api'
    ? `Kaggle ${kaggleGpuShort(cloudGpu)}`
    : String(cloudPlatform || '').startsWith('kaggle')
      ? 'Kaggle'
      : 'Colab';
  const modeText = (mode) => (mode === 'cloud' ? `Cloud (${cloudTag})` : mode === 'api' ? `API (${apiModel})` : 'GPU cục bộ');
  if (slotModes.v10 === slotModes.internvl && slotModes.internvl === slotModes.gemma4) {
    return `Cả 3 bước: ${modeText(slotModes.v10)}`;
  }
  return `S1: ${modeText(slotModes.v10)} · S2: ${modeText(slotModes.internvl)} · S3: ${modeText(slotModes.gemma4)}`;
}

export function MMHalDetect({ run, selected, onState, onComplete }) {
  const [submitting, setSubmitting] = useState(false);
  const [pendingJob, setPendingJob] = useState(null);
  const [count, setCount] = useState('');
  const [error, setError] = useState('');
  const [controlling, setControlling] = useState(false);

  const [slotModes, setSlotModes] = useState({ v10: 'local', internvl: 'local', gemma4: 'local' });
  const [slotApiModels, setSlotApiModels] = useState({ v10: '', internvl: '', gemma4: '' });
  const [visualMode, setVisualMode] = useState('local');
  const [hallusionBackend, setHallusionBackend] = useState('single_sample');

  const [cloudPlatform, setCloudPlatform] = useState('kaggle_api');
  const [cloudGpu, setCloudGpu] = useState('NvidiaTeslaT4');
  const [kaggleUsername, setKaggleUsername] = useState('');
  const [kaggleKey, setKaggleKey] = useState('');
  const [kaggleVerified, setKaggleVerified] = useState(false);
  const [cloudUrl, setCloudUrl] = useState('');
  const [cloudToken, setCloudToken] = useState('');

  const [apiProvider, setApiProvider] = useState(GEMINI_DEFAULTS.provider);
  const [apiBaseUrl, setApiBaseUrl] = useState(GEMINI_DEFAULTS.base_url);
  const [apiModel, setApiModel] = useState(GEMINI_DEFAULTS.model);
  const [apiVisionMode, setApiVisionMode] = useState(GEMINI_DEFAULTS.vision_mode);
  const [apiKey, setApiKey] = useState('');

  const [nowMs, setNowMs] = useState(() => Date.now());
  const seenResult = useRef('');
  const syncedJobId = useRef('');
  const localProfile = detectDatasetProfile(run);
  const mmhal = isMMHal(run);
  const hallusion = isHallusionBench(run);

  const backend = deriveBackendFromSlots(slotModes);
  const presetId = matchingPresetId(slotModes);
  const usesApi = mmhal ? slotModesUse(slotModes, 'api') : (!hallusion && visualMode === 'api');
  const usesCloud = mmhal ? slotModesUse(slotModes, 'cloud') : (!hallusion && visualMode === 'cloud');
  const apiSlotCount = mmhal ? ['v10', 'internvl', 'gemma4'].filter((k) => slotModes[k] === 'api').length : 0;

  const queryParams = mmhal ? new URLSearchParams({
    backend,
    slot1_mode: slotModes.v10,
    slot2_mode: slotModes.internvl,
    slot3_mode: slotModes.gemma4,
    ...(usesCloud ? {
      cloud_platform: cloudPlatform,
      ...(cloudPlatform === 'kaggle_api' ? { cloud_gpu: cloudGpu } : {}),
      ...(cloudPlatform !== 'kaggle_api' && cloudUrl.trim() ? { cloud_url: cloudUrl.trim() } : {}),
    } : {}),
    ...(usesApi ? {
      api_provider: apiProvider,
      api_base_url: apiBaseUrl,
      api_model: apiModel,
      api_vision_mode: apiVisionMode,
    } : {}),
  }).toString() : hallusion ? new URLSearchParams({
    backend: hallusionBackend,
  }).toString() : (visualMode !== 'local' ? new URLSearchParams({
    visual_mode: visualMode,
    ...(visualMode === 'cloud' ? {
      cloud_platform: cloudPlatform,
      ...(cloudPlatform === 'kaggle_api' ? { cloud_gpu: cloudGpu } : {}),
      ...(cloudPlatform !== 'kaggle_api' && cloudUrl.trim() ? { cloud_url: cloudUrl.trim() } : {}),
    } : {}),
    ...(visualMode === 'api' ? {
      api_provider: apiProvider,
      api_base_url: apiBaseUrl,
      api_model: apiModel,
      api_vision_mode: apiVisionMode,
    } : {}),
  }).toString() : '');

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
    || (selected.status === 'failed' && !selected.metadata.hub_protocol && !run.run_id.startsWith('hb-web-')));
  const selectedBackendMeta = MMHAL_BACKENDS.find((item) => item.id === backend) ?? MMHAL_BACKENDS[0];
  const selectedHallusionMeta = HALLUSION_BACKENDS.find((item) => item.id === hallusionBackend) ?? HALLUSION_BACKENDS[0];
  const hallusionV0Count = hallusion
    ? run.samples.filter((s) => s.status === 'completed' && (s.metadata?.visual_input === 0 || !s.image_ref)).length
    : 0;
  const hallusionVisualCount = hallusion
    ? run.samples.filter((s) => s.status === 'completed' && s.metadata?.visual_input !== 0 && Boolean(s.image_ref)).length
    : 0;
  const providerMeta = API_PROVIDER_PRESETS[apiProvider] ?? GEMINI_DEFAULTS;
  const cloudStatus = data?.cloud_gpu_status ?? null;
  const effectiveCloudUrl = (cloudUrl || cloudStatus?.cloud_url_default || '').trim();

  const apiReady = !usesApi || (Boolean(apiBaseUrl.trim()) && Boolean(apiModel.trim())
    && (Boolean(apiKey.trim()) || Boolean(data?.api_key_configured)));
  const effectiveKaggleUser = (kaggleUsername || cloudStatus?.kaggle_username || '').trim();
  const kaggleApiReady = Boolean(cloudStatus?.kaggle_api_configured)
    || kaggleVerified
    || (Boolean(effectiveKaggleUser) && Boolean(kaggleKey.trim()));
  const cloudReady = !usesCloud || (
    cloudPlatform === 'kaggle_api'
      ? kaggleApiReady
      : cloudPlatform === 'kaggle_cli'
        ? Boolean(cloudStatus?.kaggle_cli_configured)
        : Boolean(effectiveCloudUrl)
  );
  const configReady = apiReady && cloudReady;

  useEffect(() => {
    if (!busy) return undefined;
    setNowMs(Date.now());
    const timer = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [busy]);

  useEffect(() => {
    if (pendingJob === job?.job_id) setPendingJob(null);
    if (waiting && job?.detect_config && syncedJobId.current !== job.job_id) {
      syncedJobId.current = job.job_id;
      const cfg = job.detect_config;
      if (mmhal && (cfg.slot_modes || cfg.backend)) {
        setSlotModes(normalizeSlotModes(cfg.slot_modes, cfg.backend || 'tri-jury'));
      }
      if (hallusion && cfg.backend && HALLUSION_BACKENDS.some((item) => item.id === cfg.backend)) {
        setHallusionBackend(cfg.backend);
      }
      if (!mmhal && !hallusion && cfg.visual_mode) setVisualMode(cfg.visual_mode);
      if (cfg.cloud_platform) setCloudPlatform(cfg.cloud_platform);
      if (cfg.cloud_gpu) setCloudGpu(cfg.cloud_gpu);
      if (cfg.cloud_url) setCloudUrl(cfg.cloud_url);
      if (cfg.api_provider) setApiProvider(cfg.api_provider);
      if (cfg.api_base_url) setApiBaseUrl(cfg.api_base_url);
      if (cfg.api_model) setApiModel(cfg.api_model);
      if (cfg.api_vision_mode) setApiVisionMode(cfg.api_vision_mode);
      if (cfg.slot_api_models) {
        setSlotApiModels((prev) => ({ ...prev, ...cfg.slot_api_models }));
      }
    }
    if (data) {
      onState({
        runId: run.run_id,
        errors: data.errors,
        savedSidecars: data.saved_sidecars ?? [],
        hallusionSummary: data.hallusion_summary ?? null,
      });
    }
    const resultKey = job && `${job.job_id}:${job.result?.attempted_count ?? 0}:${waiting}`;
    if (job && (!waiting || job.result) && seenResult.current !== resultKey) {
      seenResult.current = resultKey;
      onComplete(run.run_id);
    }
  }, [data, job, waiting, pendingJob, mmhal, hallusion, onState, onComplete, run.run_id]);

  function onPresetChange(nextPresetId) {
    const preset = TRI_JURY_PRESETS.find((item) => item.id === nextPresetId);
    if (preset) setSlotModes({ ...preset.slot_modes });
  }

  function setSingleSlotMode(slotKey, nextMode) {
    setSlotModes((prev) => ({ ...prev, [slotKey]: nextMode }));
  }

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
      await requestResumeTask('detect', job.job_id, {
        apiKey: apiKey.trim() || undefined,
        cloudToken: cloudToken.trim() || undefined,
        kaggleUsername: kaggleUsername.trim() || undefined,
        kaggleKey: kaggleKey.trim() || undefined,
      });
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
      const apiPart = usesApi ? {
        api_provider: apiProvider,
        api_base_url: apiBaseUrl.trim(),
        api_model: apiModel.trim(),
        api_vision_mode: apiVisionMode,
        ...(apiKey.trim() ? { api_key: apiKey.trim() } : {}),
        ...(mmhal && apiSlotCount > 1 ? { slot_api_models: slotApiModels } : {}),
      } : {};
      const cloudPart = usesCloud ? (
        cloudPlatform === 'kaggle_api'
          ? {
            cloud_platform: 'kaggle_api',
            cloud_gpu: cloudGpu,
            ...(kaggleUsername.trim() ? { kaggle_username: kaggleUsername.trim() } : {}),
            ...(kaggleKey.trim() ? { kaggle_key: kaggleKey.trim() } : {}),
          }
          : {
            cloud_platform: cloudPlatform,
            ...(effectiveCloudUrl ? { cloud_url: effectiveCloudUrl } : {}),
            ...(cloudToken.trim() ? { cloud_token: cloudToken.trim() } : {}),
          }
      ) : {};
      const payload = hallusion
        ? { ...selection, backend: hallusionBackend }
        : mmhal
          ? { ...selection, backend, slot_modes: slotModes, ...cloudPart, ...apiPart }
          : (visual > 0 && visualMode !== 'local'
            ? { ...selection, visual_mode: visualMode, ...cloudPart, ...apiPart }
            : selection);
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
        {hallusion && <span className="chip detect-method-chip is-hallusion">{selectedHallusionMeta.detector_id}</span>}
      </div>

      {(() => {
        const activeProfile = data?.dataset_profile ?? localProfile;
        return activeProfile?.reason ? (
          <div className={`auto-route-banner is-${activeProfile.detector}`}>
            <span className="auto-route-tag">
              <UiIcon name="sparkles" size={14} />
              {activeProfile.auto_detected ? 'Tự động nhận diện dữ liệu' : 'Định tuyến tự động'}
            </span>
            <strong>{activeProfile.label}</strong>
            <span className="auto-route-reason">{activeProfile.reason}</span>
          </div>
        ) : null;
      })()}

      {mmhal ? (
        <>
          <p className="detect-controls-desc">
            {selectedBackendMeta.description} Câu đúng ý vẫn có thể chứa ảo giác. Mỗi bước giám khảo đều có đủ 3 lựa chọn: <strong>GPU cục bộ</strong>, <strong>GPU Cloud (Kaggle / Google Colab)</strong> và <strong>Mô hình API</strong>.
          </p>

          <div className="detect-config">
            <div className="detect-field">
              <span className="field-label-row">
                <label htmlFor="mmhal-detect-preset">Cấu hình nhanh (Tri-Jury v1)</label>
                <HelpTooltip {...TOOLTIPS.triJurySlots} />
              </span>
              <select
                id="mmhal-detect-preset"
                value={presetId}
                disabled={busy}
                onChange={(e) => onPresetChange(e.target.value)}
              >
                {TRI_JURY_PRESETS.map((item) => (
                  <option key={item.id} value={item.id}>{item.label}</option>
                ))}
                {presetId === 'custom' && <option value="custom">Tùy chỉnh riêng từng bước bên dưới</option>}
              </select>
            </div>
            <p className="detect-mode-hint">
              <UiIcon name={usesCloud ? 'cloud' : usesApi ? 'sparkles' : 'shield'} size={16} />
              <span>{slotSummaryLabel(slotModes, cloudPlatform, cloudGpu, apiModel)}</span>
            </p>
          </div>

          <div className="tri-jury-slots-grid" role="group" aria-label="Chọn nơi chạy cho từng bước giám khảo Tri-Jury v1">
            {TRI_JURY_SLOTS.map((slot) => {
              const modeVal = slotModes[slot.key];
              return (
                <div key={slot.key} className={`tri-jury-slot-card is-${modeVal}`}>
                  <div className="tri-jury-slot-head">
                    <span className="tri-jury-slot-step">{slot.step}</span>
                    <strong>{slot.title}</strong>
                    <span className="tri-jury-slot-role">{slot.role}</span>
                  </div>
                  <div className="detect-field">
                    <label htmlFor={`mmhal-slot-${slot.key}`}>Nơi chạy mô hình</label>
                    <select
                      id={`mmhal-slot-${slot.key}`}
                      value={modeVal}
                      disabled={busy}
                      onChange={(e) => setSingleSlotMode(slot.key, e.target.value)}
                    >
                      {EXECUTION_MODES.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.id === 'cloud' ? 'GPU Cloud (Colab / Kaggle)' : m.short}
                        </option>
                      ))}
                    </select>
                  </div>
                  {modeVal === 'api' && apiSlotCount > 1 && (
                    <div className="detect-field">
                      <label htmlFor={`mmhal-slot-api-${slot.key}`}>Model API riêng (tùy chọn)</label>
                      <input
                        id={`mmhal-slot-api-${slot.key}`}
                        type="text"
                        value={slotApiModels[slot.key]}
                        disabled={busy}
                        placeholder={`Mặc định: ${apiModel}`}
                        onChange={(e) => setSlotApiModels((prev) => ({ ...prev, [slot.key]: e.target.value }))}
                      />
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </>
      ) : hallusion ? (
        <>
          <p className="detect-controls-desc">
            Bộ phát hiện ảo giác chuyên biệt cho <strong>HallusionBench</strong> — chạy hoàn toàn <strong>không dùng đáp án chuẩn (0% GT leakage)</strong>, bảo toàn đầy đủ mẫu chỉ văn bản <code>v=0</code> ({hallusionV0Count} mẫu) cùng {hallusionVisualCount} mẫu có ảnh. Hỗ trợ cả bản precomputed (D1 + D2 + OCR v2 + U5) và chế độ rút gọn (D1 + OCR) trên mọi lượt HallusionBench mới.
          </p>
          <div className="detect-config">
            <div className="detect-field">
              <span className="field-label-row">
                <label htmlFor="hallusion-detect-backend">Chế độ phát hiện HallusionBench</label>
                <HelpTooltip {...TOOLTIPS.hallusionBackend} />
              </span>
              <select
                id="hallusion-detect-backend"
                value={hallusionBackend}
                disabled={busy}
                onChange={(e) => setHallusionBackend(e.target.value)}
              >
                {(data?.hallusion_backends ?? HALLUSION_BACKENDS).map((item) => (
                  <option key={item.id} value={item.id}>{item.label}</option>
                ))}
              </select>
            </div>
            <p className="detect-mode-hint">
              <UiIcon name="scanEye" size={16} />
              <span>{selectedHallusionMeta.description}</span>
            </p>
          </div>
          {data?.hallusion_summary?.degraded_mode && (
            <p className="notice detect-status">
              <strong>Chế độ rút gọn (Degraded mode):</strong> Lượt này chưa có dữ liệu nhiễu ảnh <code>perturb_records.jsonl</code> / xác suất <code>yes_no_probs</code> nên hệ thống chỉ chạy kiểm tra bất biến cặp ảnh (D1) và OCR, không tự bịa xác suất <code>p_hallucination</code>.
            </p>
          )}
        </>
      ) : (
        <div className="detect-controls-desc">
          <p>Tự chọn phép kiểm tra theo từng câu hỏi. Trong {plans.length} đầu ra, {plans.length - visual} mẫu dùng nhãn đã lưu và {visual} mẫu cần đọc ảnh.</p>
          {visual > 0 && (
            <div className="detect-config">
              <div className="detect-field">
                <span className="field-label-row">
                  <label htmlFor="generic-visual-mode">Nơi chạy mô hình đọc ảnh (cho {visual} mẫu thị giác)</label>
                  <HelpTooltip {...TOOLTIPS.executionMode} />
                </span>
                <select id="generic-visual-mode" value={visualMode} disabled={busy} onChange={(e) => setVisualMode(e.target.value)}>
                  {EXECUTION_MODES.map((m) => (
                    <option key={m.id} value={m.id}>{m.label}</option>
                  ))}
                </select>
              </div>
              <p className="detect-mode-hint">
                <UiIcon name={visualMode === 'cloud' ? 'cloud' : visualMode === 'api' ? 'sparkles' : 'shield'} size={16} />
                <span>{EXECUTION_MODES.find((m) => m.id === visualMode)?.description}</span>
              </p>
            </div>
          )}
        </div>
      )}

      {usesCloud && (
        <CloudGpuPanel
          idPrefix="detect"
          platform={cloudPlatform}
          onPlatformChange={setCloudPlatform}
          gpu={cloudGpu}
          onGpuChange={setCloudGpu}
          kaggleUsername={kaggleUsername}
          onKaggleUsernameChange={setKaggleUsername}
          kaggleKey={kaggleKey}
          onKaggleKeyChange={setKaggleKey}
          url={cloudUrl}
          onUrlChange={setCloudUrl}
          token={cloudToken}
          onTokenChange={setCloudToken}
          status={cloudStatus}
          disabled={busy}
          allowKaggleCli={false}
          kaggleCliReady={Boolean(cloudStatus?.kaggle_cli_configured)}
          onKaggleVerified={() => setKaggleVerified(true)}
          onStatusRefresh={refresh}
        />
      )}

      {usesApi && (
        <div className="detect-api-grid">
          <div className="detect-field">
            <span className="field-label-row">
              <label htmlFor="mmhal-detect-provider">Nhà cung cấp API</label>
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
              <label htmlFor="mmhal-detect-vision-mode">Chế độ đọc ảnh API</label>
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
              <label htmlFor="mmhal-detect-model">Model ID (mặc định)</label>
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

      <div className="detect-meta">
        {selected && <span className="detect-meta-item"><UiIcon name="scanEye" size={16} />Mẫu <strong>{selected.sample_id}</strong> · {runPlan(run, selected).tasks.map((id) => labels[id]).join(' · ')}</span>}
        {data && <span className="detect-meta-item"><UiIcon name="layers" size={16} />Còn <strong>{remainingCount}</strong> mẫu đủ điều kiện chưa kiểm tra{mmhal ? ` (${selectedBackendMeta.detector_id})` : hallusion ? ` (${selectedHallusionMeta.detector_id})` : ''}.</span>}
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
          <button type="button" className="primary" disabled={busy || !validCount || !configReady}
            onClick={() => start({ scope: 'next', count: requestedCount })}>
            Kiểm tra theo số lượng
          </button>
          <button type="button" className="secondary" disabled={busy || !remainingCount || !configReady}
            onClick={() => start({ scope: 'all' })}>
            Kiểm tra toàn bộ mẫu còn lại ({remainingCount})
          </button>
          {canInspectSelected && (
            <button type="button" className="secondary" disabled={busy || !configReady} onClick={() => start({ sample_ids: [selected.sample_id] })}>
              {selected.status === 'failed' ? 'Suy luận lại và kiểm tra mẫu này' : 'Chỉ kiểm tra mẫu đang xem'}
            </button>
          )}
        </div>
      </div>

      {usesCloud && !cloudReady && (
        <p className="notice detect-status">
          {cloudPlatform === 'kaggle_api'
            ? <>Chọn file <code>kaggle.json</code> (hoặc nhập <strong>Kaggle Username &amp; API Key</strong>) 1 lần để chạy Kaggle 1-Click tự động.</>
            : <>Nhập <strong>Cloud GPU Worker URL</strong> (sao chép từ Google Colab / Kaggle Notebook) hoặc đặt <code>VLM_CLOUD_GPU_URL</code> trong <code>.env</code> để bắt đầu chạy GPU Cloud.</>}
        </p>
      )}
      {usesApi && !apiReady && (
        <p className="notice detect-status">
          Nhập <strong>API Key</strong> (hoặc cấu hình <code>GEMINI_API_KEY</code> / <code>MMHAL_API_KEY</code> trong <code>.env</code>) để chạy bước Mô hình API.
        </p>
      )}
      {remainingCount > 0 && !validCount && <p className="field-error detect-status">Nhập số nguyên từ 1 đến {remainingCount}.</p>}

      {busy && (() => {
        const kaggleInfo = getKagglePhaseBadge(job?.phase, job?.cloud_live);
        return (
        <div className="notice detect-status detect-running" role="status" aria-live="polite">
          <div className="detect-running-head">
            <span className="activity-spinner is-teal" aria-hidden="true" />
            <strong>
              {waiting && job.depends_on && job.status === 'queued'
                ? 'Đang chờ suy luận những mẫu còn thiếu đầu ra…'
                : kaggleInfo
                  ? kaggleInfo.badge
                  : (job?.result?.attempted_count ?? 0) === 0
                    ? 'Đang nạp mô hình và xử lý lô đầu tiên…'
                    : 'Đang kiểm tra ảo giác…'}
            </strong>
            {kaggleInfo && (
              <span className={`kaggle-live-pill is-${kaggleInfo.tone}`}>
                <span className="kaggle-live-dot" aria-hidden="true" />
                {kaggleInfo.tone === 'queued' ? 'Chờ cấp GPU' : kaggleInfo.tone === 'running' ? 'Đang chạy thật' : kaggleInfo.tone === 'downloading' ? 'Đang tải về' : 'Đang gửi bài'}
              </span>
            )}
            {kaggleInfo?.kernelUrl && (
              <a
                href={kaggleInfo.kernelUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="kaggle-kernel-link"
              >
                <UiIcon name="externalLink" size={16} />Mở kernel Kaggle
              </a>
            )}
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
          {kaggleInfo && (
            <p className="detect-running-note">
              {kaggleInfo.detail}
              {kaggleInfo.kernelSlug ? <> · Kernel: <code>{kaggleInfo.kernelSlug}</code></> : null}
            </p>
          )}
          {waiting && (() => {
            const total = job.sample_ids.length || 0;
            const done = job.result?.attempted_count ?? 0;
            const pct = total > 0 ? Math.round((done / total) * 100) : 0;
            const indeterminate = total === 0 || done === 0;
            const eta = estimateTaskEta({
              taskKey: job.job_id,
              completed: done,
              total,
              startedAt: job.started_at ?? job.created_at,
              nowMs,
              phase: job.phase,
              status: job.status,
              cloudLive: job.cloud_live,
            });
            const jobSlots = mmhal
              ? normalizeSlotModes(job.detect_config?.slot_modes, job.detect_config?.backend || 'tri-jury')
              : null;
            const jobCloudPlatform = job.detect_config?.cloud_platform || cloudPlatform;
            const jobCloudGpu = job.detect_config?.cloud_gpu || cloudGpu;
            const batchHint = jobSlots && !slotModesUse(jobSlots, 'local')
              ? (jobCloudPlatform === 'kaggle_api' && slotModesUse(jobSlots, 'cloud') ? 5 : 12)
              : 4;
            return (
              <>
                <p>
                  Đã xử lý <strong>{done}/{total}</strong> mẫu ({indeterminate ? 'đang xử lý lô 1' : `${pct}%`})
                  {jobSlots
                    ? ` · ${slotSummaryLabel(jobSlots, jobCloudPlatform, jobCloudGpu, job.detect_config?.api_model || apiModel)}`
                    : ''}.
                </p>
                {eta && (
                  <p className="detect-running-eta">
                    <UiIcon name="clock" size={14} />
                    <strong>
                      {eta.state === 'ready'
                        ? `Dự kiến hoàn tất lượt chạy: ${eta.short.toLowerCase()} (xong lúc ~${eta.finishAtText})`
                        : `Dự kiến hoàn tất lượt chạy: ${eta.short}`}
                    </strong>
                    {eta.state === 'ready' && eta.speedText ? ` · Tốc độ ${eta.speedText}` : ` · ${eta.detail}`}
                  </p>
                )}
                {indeterminate && mmhal && !kaggleInfo && (
                  <p className="detect-running-note">
                    Tiến độ được lưu và cộng dồn sau mỗi lô {batchHint} mẫu, nên trong vài phút đầu số mẫu vẫn hiển thị 0/{total}.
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
        );
      })()}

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
