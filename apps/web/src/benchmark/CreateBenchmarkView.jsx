import { useEffect, useMemo, useState } from 'react';
import { API_PROVIDER_PRESETS, EXECUTION_MODES, GEMINI_DEFAULTS } from '../../../../shared/tasks.mjs';
import { BackendNotice } from './BackendNotice.jsx';
import { HuggingFaceSources } from './HuggingFaceSources.jsx';
import { sampleIdFor } from './catalog.js';
import { buildJobPayload } from './jobs.js';
import { DEFAULT_SCOPE, SCOPE_MODES, describeSelection, formatPositions, validateScope } from './selection.js';
import { UiIcon } from '../components/UiIcon.jsx';
import { HelpTooltip } from '../components/HelpTooltip.jsx';
import { CloudGpuPanel } from '../components/CloudGpuPanel.jsx';
import { TOOLTIPS } from '../lib/tooltips.js';
import { notifyActivityChanged } from '../lib/activity.js';

const LARGE_RUN = 100;
const FIRST_TRIAL_MAX = 8;

function Choice({ name, value, checked, disabled, onChange, title, detail, chips }) {
  return (
    <label className={`choice${checked ? ' is-checked' : ''}${disabled ? ' is-disabled' : ''}`}>
      <input type="radio" name={name} value={value} checked={checked} disabled={disabled} onChange={() => onChange(value)} />
      <span className="choice-body">
        <strong>{title}</strong>
        <span className="choice-detail">{detail}</span>
      </span>
      <span className="chips">
        {chips.map((chip) => (
          <span key={chip.text} className={`chip${chip.tone ? ` chip-${chip.tone}` : ''}`}>{chip.text}</span>
        ))}
      </span>
    </label>
  );
}

function modelChips(model) {
  const chips = [];
  if (model.kind === 'local') chips.push({ text: 'Chạy local' });
  if (model.requires_gpu) chips.push({ text: 'Cần GPU' });
  if (model.availability !== 'ready') chips.push({ text: 'Chưa tải về máy', tone: 'warn' });
  return chips;
}

function ModelFieldset({ models, value, onChange, execution }) {
  const local = models.filter((model) => model.kind === 'local');
  const fake = models.filter((model) => model.kind !== 'local');
  const allowRemote = execution === 'cloud';
  const render = (model) => (
    <Choice
      key={model.id}
      name="model"
      value={model.id}
      checked={value === model.id}
      disabled={!allowRemote && model.availability !== 'ready'}
      onChange={onChange}
      title={model.label}
      detail={model.repo ? `${model.params}. Nguồn ${model.repo}` : model.params}
      chips={modelChips(model)}
    />
  );
  return (
    <fieldset className="panel">
      <legend><span className="form-step-number">01</span><UiIcon name="brain" size={18} />Model</legend>
      <p className="panel-help">
        {execution === 'api'
          ? 'Đang ở chế độ Mô hình API — cấu hình nhà cung cấp & Model ID ở Bước 04 (không cần chọn trọng số cục bộ).'
          : execution === 'cloud'
            ? 'Đang ở chế độ GPU Cloud (Colab/Kaggle) — có thể chọn cả các model chưa tải về máy cục bộ.'
            : 'Chọn một model đã có trên máy. Model chưa tải về không chọn được ở chế độ GPU cục bộ.'}
      </p>
      {execution !== 'api' && (models.length === 0 ? (
        <div className="catalog-empty" role="status">
          <span className="catalog-empty-icon"><UiIcon name="brain" size={24} /></span>
          <div>
            <h3>Chưa có model khả dụng</h3>
            <p>Chưa có model nào trong danh mục cục bộ.</p>
          </div>
        </div>
      ) : (
        <>
          <div className="choice-group">
            <h3>Model chạy trên máy</h3>
            {local.map(render)}
          </div>
          {fake.length > 0 && (
            <div className="choice-group">
              <h3>Model giả để thử luồng chạy</h3>
              {fake.map(render)}
            </div>
          )}
        </>
      ))}
    </fieldset>
  );
}

function DatasetFieldset({ datasets, value, onChange }) {
  return (
    <fieldset className="panel">
      <legend><span className="form-step-number">02</span><UiIcon name="database" size={18} />Dataset</legend>
      <div className="choice-group">
        {datasets.map((dataset) => (
          <Choice
            key={dataset.id}
            name="dataset"
            value={dataset.id}
            checked={value === dataset.id}
            onChange={onChange}
            title={dataset.label}
            detail={dataset.description}
            chips={[
              { text: `${dataset.total.toLocaleString('vi-VN')} mẫu${dataset.total_confirmed ? '' : ' (ước lượng)'}`, tone: dataset.total_confirmed ? undefined : 'warn' },
            ]}
          />
        ))}
        {datasets.length === 0 && (
          <div className="catalog-empty" role="status">
            <span className="catalog-empty-icon"><UiIcon name="database" size={24} /></span>
            <div>
              <h3>Chưa có dataset khả dụng</h3>
              <p>Chưa có dataset nào trong danh mục cục bộ.</p>
            </div>
          </div>
        )}
      </div>
    </fieldset>
  );
}

function NumberField({ id, label, value, onChange, error, max, hint }) {
  const describedBy = [error ? `${id}-error` : null, hint ? `${id}-hint` : null].filter(Boolean).join(' ') || undefined;
  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <input
        id={id}
        type="number"
        inputMode="numeric"
        min="0"
        max={max}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        aria-invalid={error ? 'true' : undefined}
        aria-describedby={describedBy}
      />
      {hint && <span className="field-hint" id={`${id}-hint`}>{hint}</span>}
      {error && <span className="field-error" id={`${id}-error`} role="alert">{error}</span>}
    </div>
  );
}

function ScopeFieldset({ scope, onChange, dataset, check }) {
  const set = (patch) => onChange({ ...scope, ...patch });
  const total = dataset?.total ?? 0;
  const active = SCOPE_MODES.find((mode) => mode.id === scope.mode);
  const { errors } = check;
  return (
    <fieldset className="panel">
      <legend><span className="form-step-number">03</span><UiIcon name="layers" size={18} />Phạm vi mẫu<HelpTooltip {...TOOLTIPS.scopeMode} /></legend>
      <div className="segmented">
        {SCOPE_MODES.map((mode) => (
          <label key={mode.id} className={scope.mode === mode.id ? 'is-checked' : ''}>
            <input type="radio" name="scope-mode" value={mode.id} checked={scope.mode === mode.id} onChange={() => set({ mode: mode.id })} />
            <span><UiIcon name={{ first: 'layers', random: 'shuffle', range: 'activity', list: 'code', all: 'database' }[mode.id]} size={16} />{mode.label}</span>
          </label>
        ))}
      </div>
      <p className="panel-help" id="scope-hint">{active?.hint}</p>
      {!dataset && <p className="field-error">Hãy chọn dataset để đặt phạm vi mẫu.</p>}
      {dataset && (
        <div className="field-row">
          {(scope.mode === 'first' || scope.mode === 'random') && (
            <NumberField id="scope-count" label="Số mẫu" value={scope.count} onChange={(count) => set({ count })} error={errors.count} max={total} hint={`Tối đa ${total.toLocaleString('vi-VN')}`} />
          )}
          {scope.mode === 'random' && (
            <NumberField id="scope-seed" label="Seed" value={scope.seed} onChange={(seed) => set({ seed })} error={errors.seed} hint="Ghi lại seed để tái lập" />
          )}
          {scope.mode === 'range' && (
            <>
              <NumberField id="scope-start" label="Từ vị trí" value={scope.start} onChange={(start) => set({ start })} error={errors.start} max={total} />
              <NumberField id="scope-end" label="Đến vị trí" value={scope.end} onChange={(end) => set({ end })} error={errors.end} max={total} hint={`Dataset có ${total.toLocaleString('vi-VN')} mẫu`} />
            </>
          )}
          {scope.mode === 'list' && (
            <div className="field field-wide">
              <label htmlFor="scope-text">Vị trí mẫu</label>
              <input
                id="scope-text"
                type="text"
                placeholder="1-5, 9, 12-15"
                value={scope.text}
                onChange={(event) => set({ text: event.target.value })}
                aria-invalid={errors.text ? 'true' : undefined}
                aria-describedby={errors.text ? 'scope-text-error' : 'scope-text-hint'}
                autoComplete="off"
              />
              <span className="field-hint" id="scope-text-hint">Vị trí bắt đầu từ 1, trong khoảng 1–{total.toLocaleString('vi-VN')}.</span>
              {errors.text && <span className="field-error" id="scope-text-error" role="alert">{errors.text}</span>}
            </div>
          )}
        </div>
      )}
      {check.ok && dataset && (
        <p className="scope-preview" aria-live="polite">
          Sẽ chạy <strong>{check.positions.length.toLocaleString('vi-VN')}</strong> / {total.toLocaleString('vi-VN')} mẫu
          {check.positions.length <= 3
            ? `: ${check.positions.map((position) => sampleIdFor(dataset, position)).join(', ')}`
            : `, từ ${sampleIdFor(dataset, check.positions[0])} đến ${sampleIdFor(dataset, check.positions[check.positions.length - 1])}`}
        </p>
      )}
    </fieldset>
  );
}

function collectNotes({ model, dataset, check }) {
  const notes = [];
  const count = check.ok ? check.positions.length : 0;
  if (count > LARGE_RUN) {
    notes.push({ tone: 'warn', text: `Lượt chạy lớn (${count.toLocaleString('vi-VN')} mẫu). Theo docs/ARCHITECTURE.md, B02 và B03 cần chốt cách lưu run/sample phân trang trước khi chạy lớn.` });
  } else if (count > FIRST_TRIAL_MAX && model?.kind === 'local') {
    notes.push({ tone: 'info', text: `Lượt thử đầu tiên với model local nên dùng 3–${FIRST_TRIAL_MAX} mẫu (docs/PHAN_CONG.md, B04).` });
  }
  if (dataset && !dataset.total_confirmed) {
    notes.push({ tone: 'info', text: `Số mẫu của ${dataset.label} chỉ là ước lượng. B05 cần xác nhận theo bản dữ liệu nhóm dùng.` });
  }
  if (model && model.kind === 'local' && !model.revision) {
    notes.push({ tone: 'info', text: 'Revision model chưa được ghim. B04 ghi revision khi chạy thật.' });
  }
  return notes;
}

function Summary({ model, dataset, check, notes, blockers, submitting, submitError, execution, apiModel, cloudPlatform, cloudGpu }) {
  const execMeta = EXECUTION_MODES.find((item) => item.id === execution) ?? EXECUTION_MODES[0];
  const displayModel = execution === 'api'
    ? `API · ${apiModel || GEMINI_DEFAULTS.model}`
    : (model ? model.label : 'Chưa chọn');
  const gpuTag = cloudGpu === 'NvidiaTeslaP100' ? 'P100' : cloudGpu === 'None' ? 'CPU' : 'T4 x2';
  const displayExec = execution === 'cloud'
    ? (cloudPlatform === 'kaggle_api'
      ? `GPU Cloud · Kaggle 1-Click (${gpuTag})`
      : `GPU Cloud (${String(cloudPlatform).startsWith('kaggle') ? 'Kaggle' : 'Google Colab'})`)
    : execMeta.label;
  return (
    <aside className="summary" aria-label="Tóm tắt lượt chạy">
      <h2><UiIcon name="settings" size={20} />Tóm tắt lượt chạy</h2>
      <dl>
        <div><dt><UiIcon name="brain" size={16} />Model</dt><dd>{displayModel}</dd></div>
        <div><dt><UiIcon name={execution === 'cloud' ? 'cloud' : execution === 'api' ? 'sparkles' : 'shield'} size={16} />Nơi chạy</dt><dd>{displayExec}</dd></div>
        <div><dt><UiIcon name="database" size={16} />Dataset</dt><dd>{dataset ? dataset.label : 'Chưa chọn'}</dd></div>
        <div><dt><UiIcon name="layers" size={16} />Phạm vi</dt><dd>{check.ok ? describeSelection(check.selection, dataset.total) : 'Chưa hợp lệ'}</dd></div>
        <div><dt><UiIcon name="image" size={16} />Số mẫu</dt><dd>{check.ok ? check.positions.length.toLocaleString('vi-VN') : '—'}</dd></div>
        {check.ok && check.selection.mode !== 'first' && check.selection.mode !== 'range' && (
          <div><dt><UiIcon name="code" size={16} />Vị trí</dt><dd>{formatPositions(check.positions, 4)}</dd></div>
        )}
      </dl>
      {notes.length > 0 && (
        <ul className="notes">
          {notes.map((note) => <li key={note.text} className={`note-${note.tone}`}>{note.text}</li>)}
        </ul>
      )}
      {submitError && <p className="notice notice-error" role="alert">{submitError}</p>}
      <button type="submit" className="primary" disabled={blockers.length > 0 || submitting}>
        <UiIcon name={submitting ? 'activity' : 'chart'} size={18} />{submitting ? 'Đang tạo job…' : 'Bắt đầu chạy'}
      </button>
      {blockers.length > 0 && !submitting && <p className="blocker">{blockers[0]}</p>}
    </aside>
  );
}

export function CreateBenchmarkView({ backend, onCreated }) {
  const [catalog, setCatalog] = useState(null);
  const [loadError, setLoadError] = useState('');
  const [modelId, setModelId] = useState('');
  const [datasetId, setDatasetId] = useState('');
  const [scope, setScope] = useState(DEFAULT_SCOPE);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState('');
  const [source, setSource] = useState(backend.mode === 'http' ? 'hub' : 'preset');
  const [execution, setExecution] = useState('local');
  const [cloudPlatform, setCloudPlatform] = useState('kaggle_api');
  const [cloudGpu, setCloudGpu] = useState('NvidiaTeslaT4');
  const [kaggleUsername, setKaggleUsername] = useState('');
  const [kaggleKey, setKaggleKey] = useState('');
  const [kaggleVerified, setKaggleVerified] = useState(false);
  const [cloudUrl, setCloudUrl] = useState('');
  const [cloudToken, setCloudToken] = useState('');
  const [cloudStatus, setCloudStatus] = useState(null);
  const [apiProvider, setApiProvider] = useState(GEMINI_DEFAULTS.provider);
  const [apiBaseUrl, setApiBaseUrl] = useState(GEMINI_DEFAULTS.base_url);
  const [apiModel, setApiModel] = useState(GEMINI_DEFAULTS.model);
  const [apiKey, setApiKey] = useState('');
  const [apiKeyConfigured, setApiKeyConfigured] = useState(false);
  const showHub = source === 'hub' && backend.mode === 'http';

  function refreshCloudStatus() {
    if (backend.mode !== 'http') return;
    backend.getHubExecution?.().then((info) => {
      if (!info) return;
      setCloudStatus(info);
      setApiKeyConfigured(Boolean(info.api_key_configured));
    }).catch(() => {});
  }

  useEffect(() => {
    if (backend.mode !== 'http') return undefined;
    let active = true;
    backend.getHubExecution?.().then((info) => {
      if (!active || !info) return;
      setCloudStatus(info);
      setApiKeyConfigured(Boolean(info.api_key_configured));
    }).catch(() => {});
    return () => { active = false; };
  }, [backend]);

  useEffect(() => {
    let cancelled = false;
    setCatalog(null);
    setLoadError('');
    backend.getCatalog().then((data) => {
      if (cancelled) return;
      setCatalog(data);
      setModelId((current) => current || (data.models.find((m) => m.kind === 'local' && m.availability === 'ready') ?? data.models.find((m) => m.availability === 'ready'))?.id || '');
      setDatasetId((current) => current || data.datasets[0]?.id || '');
    }).catch((error) => { if (!cancelled) setLoadError(error.message); });
    return () => { cancelled = true; };
  }, [backend]);

  const model = catalog?.models.find((item) => item.id === modelId) ?? null;
  const dataset = catalog?.datasets.find((item) => item.id === datasetId) ?? null;
  const check = useMemo(() => validateScope(scope, dataset?.total ?? 0), [scope, dataset]);
  const notes = useMemo(() => collectNotes({ model, dataset, check }), [model, dataset, check]);
  const effectiveCloudUrl = (cloudUrl || cloudStatus?.cloud_url_default || '').trim();
  const effectiveKaggleUser = (kaggleUsername || cloudStatus?.kaggle_username || '').trim();
  const kaggleApiReady = Boolean(cloudStatus?.kaggle_api_configured)
    || kaggleVerified
    || (Boolean(effectiveKaggleUser) && Boolean(kaggleKey.trim()));
  const providerMeta = API_PROVIDER_PRESETS[apiProvider] ?? GEMINI_DEFAULTS;

  const blockers = [];
  if (execution !== 'api' && !model) blockers.push('Chọn một model để tiếp tục.');
  if (!dataset) blockers.push('Chọn một dataset để tiếp tục.');
  if (dataset && !check.ok) blockers.push('Sửa phạm vi mẫu có lỗi ở trên để tiếp tục.');
  if (execution === 'cloud') {
    if (cloudPlatform === 'kaggle_api' && !kaggleApiReady) {
      blockers.push('Chọn file kaggle.json (hoặc nhập Kaggle Username & API Key) để chạy Kaggle 1-Click.');
    } else if (cloudPlatform !== 'kaggle_api' && !effectiveCloudUrl) {
      blockers.push('Nhập Cloud GPU Worker URL (Google Colab / Kaggle) để tiếp tục.');
    }
  }
  if (execution === 'api' && (!apiBaseUrl.trim() || !apiModel.trim() || (!apiKey.trim() && !apiKeyConfigured))) {
    blockers.push('Nhập đủ API Base URL, Model ID và API Key để chạy bằng Mô hình API.');
  }

  function onProviderChange(nextProvider) {
    setApiProvider(nextProvider);
    const preset = API_PROVIDER_PRESETS[nextProvider];
    if (preset) {
      setApiBaseUrl(preset.base_url);
      setApiModel(preset.model);
    }
  }

  async function submit(event) {
    event.preventDefault();
    if (blockers.length > 0 || submitting) return;
    setSubmitting(true);
    setSubmitError('');
    try {
      const basePayload = buildJobPayload({
        model: model ?? catalog?.models[0] ?? { id: 'smolvlm2-2.2b-instruct' },
        dataset,
        selection: check.selection,
        positions: check.positions,
      });
      const payload = execution === 'local'
        ? basePayload
        : execution === 'cloud'
          ? (cloudPlatform === 'kaggle_api'
            ? {
              ...basePayload,
              execution: 'cloud',
              cloud_platform: 'kaggle_api',
              cloud_gpu: cloudGpu,
              ...(kaggleUsername.trim() ? { kaggle_username: kaggleUsername.trim() } : {}),
              ...(kaggleKey.trim() ? { kaggle_key: kaggleKey.trim() } : {}),
            }
            : {
              ...basePayload,
              execution: 'cloud',
              cloud_platform: cloudPlatform,
              cloud_url: effectiveCloudUrl,
              ...(cloudToken.trim() ? { cloud_token: cloudToken.trim() } : {}),
            })
          : {
            ...basePayload,
            execution: 'api',
            api_provider: apiProvider,
            api_base_url: apiBaseUrl.trim(),
            api_model: apiModel.trim(),
            ...(apiKey.trim() ? { api_key: apiKey.trim() } : {}),
          };
      const job = await backend.createJob(payload);
      notifyActivityChanged();
      onCreated(job);
    } catch (error) {
      setSubmitError(error.message);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="benchmark">
      <section className="intro">
        <h1><UiIcon name="plusCircle" size={32} />Tạo benchmark</h1>
        <p>{showHub ? 'Tìm model và dataset trên Hugging Face, sau đó chọn chạy GPU cục bộ, GPU Cloud (Kaggle/Colab) hoặc Mô hình API.'
          : 'Chọn model và dataset đã cấu hình, hỗ trợ chạy GPU cục bộ, GPU Cloud (Kaggle/Colab) hoặc Mô hình API.'}</p>
      </section>
      {backend.mode === 'http' && (
        <div className="source-bar">
          <div className="segmented" aria-label="Nguồn benchmark">
            <button type="button" className="secondary" aria-pressed={showHub} onClick={() => setSource('hub')}>Hugging Face</button>
            <button type="button" className="secondary" aria-pressed={!showHub} onClick={() => setSource('preset')}>Cấu hình cục bộ</button>
          </div>
          <HelpTooltip {...TOOLTIPS.benchmarkSource} />
        </div>
      )}
      {showHub && <HuggingFaceSources backend={backend} onCreated={onCreated} />}
      {!showHub && <BackendNotice backend={backend} catalogSource={catalog?.source} />}
      {!showHub && loadError && <p className="notice notice-error" role="alert">{loadError}</p>}
      {!showHub && !catalog && !loadError && <p role="status">Đang tải danh mục model và dataset…</p>}
      {!showHub && catalog && (
        <form className="create-layout" onSubmit={submit} noValidate>
          <div className="create-form">
            <ModelFieldset models={catalog.models} value={modelId} onChange={setModelId} execution={execution} />
            <DatasetFieldset datasets={catalog.datasets} value={datasetId} onChange={setDatasetId} />
            <ScopeFieldset scope={scope} onChange={setScope} dataset={dataset} check={check} />
            <fieldset className="panel panel-wide">
              <legend><span className="form-step-number">04</span><UiIcon name="cloud" size={18} />Nơi chạy mô hình<HelpTooltip {...TOOLTIPS.executionMode} /></legend>
              <div className="segmented">
                {EXECUTION_MODES.map((item) => (
                  <label key={item.id} className={execution === item.id ? 'is-checked' : ''}>
                    <input
                      type="radio"
                      name="preset-execution"
                      value={item.id}
                      checked={execution === item.id}
                      onChange={() => setExecution(item.id)}
                    />
                    <span>
                      <UiIcon name={item.id === 'cloud' ? 'cloud' : item.id === 'api' ? 'sparkles' : 'shield'} size={16} />
                      {item.label}
                    </span>
                  </label>
                ))}
              </div>
              <p className="panel-help">{EXECUTION_MODES.find((item) => item.id === execution)?.description}</p>
              {execution === 'cloud' && (
                <CloudGpuPanel
                  idPrefix="preset-infer"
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
                  disabled={submitting}
                  allowKaggleCli={false}
                  onKaggleVerified={() => setKaggleVerified(true)}
                  onStatusRefresh={refreshCloudStatus}
                />
              )}
              {execution === 'api' && (
                <div className="detect-api-grid">
                  <div className="detect-field">
                    <label htmlFor="preset-api-provider">Nhà cung cấp API</label>
                    <select id="preset-api-provider" value={apiProvider} disabled={submitting} onChange={(e) => onProviderChange(e.target.value)}>
                      {Object.values(API_PROVIDER_PRESETS).map((preset) => (
                        <option key={preset.provider} value={preset.provider}>{preset.label}</option>
                      ))}
                    </select>
                  </div>
                  <div className="detect-field">
                    <label htmlFor="preset-api-model">Model ID</label>
                    <input id="preset-api-model" type="text" value={apiModel} disabled={submitting}
                      placeholder={providerMeta.model} onChange={(e) => setApiModel(e.target.value)} />
                  </div>
                  <div className="detect-field">
                    <label htmlFor="preset-api-base-url">API Base URL</label>
                    <input id="preset-api-base-url" type="url" value={apiBaseUrl} disabled={submitting}
                      placeholder={providerMeta.base_url} onChange={(e) => setApiBaseUrl(e.target.value)} />
                  </div>
                  <div className="detect-field">
                    <label htmlFor="preset-api-key">API Key {apiKeyConfigured ? '(đã có trong .env)' : '(không lưu DB/Git)'}</label>
                    <input id="preset-api-key" type="password" value={apiKey} disabled={submitting} autoComplete="off"
                      placeholder={apiKeyConfigured ? 'Đang dùng GEMINI_API_KEY / MMHAL_API_KEY' : providerMeta.key_placeholder}
                      onChange={(e) => setApiKey(e.target.value)} />
                  </div>
                </div>
              )}
            </fieldset>
          </div>
          <Summary
            model={model}
            dataset={dataset}
            check={check}
            notes={notes}
            blockers={blockers}
            submitting={submitting}
            submitError={submitError}
            execution={execution}
            apiModel={apiModel}
            cloudPlatform={cloudPlatform}
            cloudGpu={cloudGpu}
          />
        </form>
      )}
    </main>
  );
}
