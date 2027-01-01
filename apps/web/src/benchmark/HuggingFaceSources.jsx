import { useEffect, useRef, useState } from 'react';
import { API_PROVIDER_PRESETS, EXECUTION_MODES, GEMINI_DEFAULTS } from '../../../../shared/tasks.mjs';
import { UiIcon } from '../components/UiIcon.jsx';
import { HelpTooltip } from '../components/HelpTooltip.jsx';
import { CloudGpuPanel } from '../components/CloudGpuPanel.jsx';
import { TOOLTIPS } from '../lib/tooltips.js';

const PROTOCOLS = [
  ['yes-no', 'Có / Không (Yes/No)'],
  ['mmhal', 'Câu hỏi mở theo rubric MMHal'],
  ['inference', 'Chỉ suy luận'],
];
const PRESET_PROTOCOLS = { mmhal: 'Rubric MMHal (nhập điểm GPT-6)',
  pope: 'POPE · Accuracy, F1 và các nhóm câu hỏi',
  'mmmu-pro': 'MMMU-Pro · Tính Accuracy theo ký tự đáp án',
  hallusionbench: 'HallusionBench · chấm theo quy tắc của dự án' };

function RepositoryField({ kind, label, value, onChange, backend, disabled, children }) {
  const [query, setQuery] = useState('');
  const [matches, setMatches] = useState([]);
  const [searching, setSearching] = useState(false);
  const [feedback, setFeedback] = useState(null);
  const focusInput = useRef(false);
  const input = useRef(null);
  const id = `hf-${kind}`;
  const term = query.trim();

  useEffect(() => {
    if (!value && focusInput.current && !disabled) {
      input.current?.focus();
      focusInput.current = false;
    }
  }, [value, disabled]);

  function select(repo) {
    setQuery(repo);
    setMatches([]);
    setFeedback(null);
    onChange(repo);
  }

  async function search(text = term) {
    if (!text || searching || disabled) return;
    setSearching(true);
    setMatches([]);
    setFeedback(null);
    try {
      const { results, exact } = await backend.searchHub(kind, text);
      if (exact && !results[0].issue) select(results[0].id);
      else {
        setMatches(results);
        if (!results.length) setFeedback({ text: 'Không có kết quả. Thử tên ngắn hơn hoặc dán ID đầy đủ.' });
        else if (kind === 'model' && exact && results[0].issue) {
          setFeedback({ replacement: true });
        }
      }
    } catch (error) {
      setFeedback({ text: error.message, error: true });
    } finally {
      setSearching(false);
    }
  }

  return (
    <fieldset className="panel hub-source">
      <legend><UiIcon name={kind === 'model' ? 'brain' : 'database'} size={18} />{label}</legend>
      {value ? (
        <div className="hub-selected">
          <div><span>Đã chọn</span><strong>{value}</strong></div>
          <button type="button" className="secondary" disabled={disabled}
            onClick={() => { focusInput.current = true; onChange(''); }}>Đổi {label.toLowerCase()}</button>
        </div>
      ) : (
        <div className="field hub-search-field">
          <label className="visually-hidden" htmlFor={id}>Tìm {label.toLowerCase()} trên Hugging Face</label>
          <div className="hub-search">
            <input id={id} ref={input} type="search" value={query} maxLength={240}
              disabled={disabled || searching} placeholder="Nhập tên, ID hoặc dán link Hugging Face"
              onKeyDown={(event) => { if (event.key === 'Enter') { event.preventDefault(); search(); } }}
              onChange={(event) => { setMatches([]); setFeedback(null); setQuery(event.target.value); }} />
            <button type="button" className="secondary" disabled={disabled || searching || !term} onClick={() => search()}>
              <UiIcon name={searching ? 'activity' : 'search'} size={16} />{searching ? 'Đang tìm…' : 'Tìm'}
            </button>
          </div>
          {feedback?.text && <p role={feedback.error ? 'alert' : 'status'} className={feedback.error ? 'field-error' : 'field-hint'}>
            {feedback.text}
          </p>}
          {matches.length > 0 && (
            <ul className="hub-results" aria-label={`Kết quả tìm ${label.toLowerCase()}`}>
              {matches.map(({ id: repo, issue }) => (
                <li className="hub-result" key={repo}>
                  <div><strong>{repo}</strong>{issue && <small className="field-error">{issue}</small>}</div>
                  {!issue && <button type="button" className="secondary" disabled={disabled}
                    aria-label={`Chọn ${repo}`} onClick={() => select(repo)}>Chọn</button>}
                </li>
              ))}
            </ul>
          )}
          {feedback?.replacement && (
            <button type="button" className="secondary hub-retry"
              disabled={disabled || searching} onClick={() => { setQuery('SmolVLM2'); search('SmolVLM2'); }}>
              Tìm SmolVLM2 để trả lời từ ảnh
            </button>
          )}
        </div>
      )}
      {children}
    </fieldset>
  );
}

export function HuggingFaceSources({ backend, onCreated }) {
  const [model, setModel] = useState('');
  const [dataset, setDataset] = useState('');
  const [splits, setSplits] = useState([]);
  const [selected, setSelected] = useState('');
  const [preview, setPreview] = useState(null);
  const [protocol, setProtocol] = useState('yes-no');
  const [mapping, setMapping] = useState({});
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [execution, setExecution] = useState('local');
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
  const [apiKey, setApiKey] = useState('');
  const [count, setCount] = useState('1');
  const [startRow, setStartRow] = useState('1');
  const [availability, setAvailability] = useState(null);

  function refreshAvailability() {
    backend.getHubExecution().then((value) => { if (value) setAvailability(value); }).catch(() => {});
  }

  useEffect(() => {
    let active = true;
    backend.getHubExecution().then((value) => { if (active) setAvailability(value); })
      .catch(() => { if (active) setAvailability({ local: false, kaggle: false }); });
    return () => { active = false; };
  }, [backend]);
  const split = selected ? splits[Number(selected)] : null;
  const offset = Number(startRow) - 1;
  const validStart = Number.isInteger(offset) && offset >= 0 && offset <= 1_000_000
    && (result?.total == null || offset < result.total);
  const configuredLimit = availability?.max_samples;
  const remaining = result?.total == null || !validStart ? null : result.total - offset;
  const limit = Math.min(configuredLimit ?? Infinity, remaining ?? Infinity);
  const sampleCount = Number(count);
  const validCount = Number.isInteger(sampleCount) && sampleCount >= 1 && sampleCount <= limit;
  const countError = !Number.isInteger(sampleCount) || sampleCount < 1 ? 'Nhập số mẫu nguyên dương.'
    : remaining === limit ? `Split chỉ còn ${remaining.toLocaleString('vi-VN')} mẫu từ vị trí đã chọn.`
      : `Giới hạn hệ thống là ${configuredLimit?.toLocaleString('vi-VN')} mẫu mỗi lượt.`;
  const phiLocalUnavailable = result?.model.adapter === 'phi4' && execution === 'local' && !availability?.phi4_local;
  const effectiveCloudUrl = (cloudUrl || availability?.cloud_url_default || '').trim();
  const effectiveKaggleUser = (kaggleUsername || availability?.kaggle_username || '').trim();
  const kaggleApiReady = Boolean(availability?.kaggle_api_configured)
    || kaggleVerified
    || (Boolean(effectiveKaggleUser) && Boolean(kaggleKey.trim()));
  const providerMeta = API_PROVIDER_PRESETS[apiProvider] ?? GEMINI_DEFAULTS;
  const executionReady = execution === 'local'
    ? Boolean(availability?.local)
    : execution === 'cloud'
      ? (cloudPlatform === 'kaggle_api'
        ? Boolean(availability?.kaggle_api !== false && kaggleApiReady)
        : cloudPlatform === 'kaggle_cli'
          ? Boolean(availability?.kaggle)
          : Boolean(availability?.cloud && effectiveCloudUrl))
      : Boolean(availability?.api && apiBaseUrl.trim() && apiModel.trim() && (apiKey.trim() || availability?.api_key_configured));

  function onProviderChange(nextProvider) {
    setApiProvider(nextProvider);
    const preset = API_PROVIDER_PRESETS[nextProvider];
    if (preset) {
      setApiBaseUrl(preset.base_url);
      setApiModel(preset.model);
    }
  }

  function resetResult() {
    setResult(null);
    setError('');
  }

  function chooseDataset(value) {
    setDataset(value);
    setSplits([]);
    setSelected('');
    setPreview(null);
    setMapping({});
    setProtocol('yes-no');
    setStartRow('1');
    resetResult();
    if (value) loadSplits(value);
  }

  async function runStep(name, action) {
    resetResult();
    setBusy(name);
    try {
      await action();
    } catch (failure) {
      setError(failure.message);
    } finally {
      setBusy('');
    }
  }

  function loadSplits(source) {
    setSplits([]);
    setSelected('');
    setPreview(null);
    setMapping({});
    runStep('Đang lấy split…', async () => {
      const { splits: available } = await backend.getHubSplits(source);
      setSplits(available);
      if (available.length === 1) {
        setSelected('0');
        await loadPreview(source, available[0]);
      }
    });
  }

  async function loadPreview(source, { config, split }) {
    const data = await backend.previewHub(source, config, split);
    setPreview(data);
    setProtocol(data.preset?.protocol ?? 'yes-no');
    setMapping(data.preset?.columns ?? Object.fromEntries(
      [['image', ['image']], ['question', ['question', 'query']], ['reference', ['answer', 'label']]]
        .map(([key, candidates]) => [key, candidates.find((name) => data.columns.some((column) => column.name === name))])
        .filter(([, name]) => name),
    ));
  }

  function chooseSplit(value) {
    setSelected(value);
    setPreview(null);
    setMapping({});
    resetResult();
    if (value) runStep('Đang đọc các cột…', () => loadPreview(dataset, splits[Number(value)]));
  }

  function check(event) {
    event.preventDefault();
    if (!model || !split || !preview || busy) return;
    runStep('Đang kiểm tra tương thích…', async () => {
      setResult(await backend.checkHub({ model, dataset, ...split, protocol, columns: mapping }));
    });
  }

  function start() {
    if (busy || !result?.compatible || !executionReady || phiLocalUnavailable || !validStart || !validCount) return;
    const verified = result;
    // Keep the checked revisions visible if job creation returns a recoverable error.
    setBusy('Đang tạo lượt chạy…');
    setError('');
    const resolvedExec = execution === 'cloud'
      ? (cloudPlatform === 'kaggle_cli' ? 'kaggle' : cloudPlatform === 'kaggle_api' ? 'kaggle_api' : 'cloud')
      : execution;
    backend.createHubJob({
      model, dataset, ...split, protocol, columns: mapping, execution: resolvedExec, count: Number(count), offset,
      model_revision: verified.model.revision, dataset_revision: verified.dataset.revision,
      ...(resolvedExec === 'kaggle_api' ? {
        cloud_platform: 'kaggle_api',
        cloud_gpu: cloudGpu,
        ...(kaggleUsername.trim() ? { kaggle_username: kaggleUsername.trim() } : {}),
        ...(kaggleKey.trim() ? { kaggle_key: kaggleKey.trim() } : {}),
      } : {}),
      ...(resolvedExec === 'cloud' ? {
        cloud_platform: cloudPlatform,
        cloud_url: effectiveCloudUrl,
        ...(cloudToken.trim() ? { cloud_token: cloudToken.trim() } : {}),
      } : {}),
      ...(resolvedExec === 'api' ? {
        api_provider: apiProvider,
        api_base_url: apiBaseUrl.trim(),
        api_model: apiModel.trim(),
        ...(apiKey.trim() ? { api_key: apiKey.trim() } : {}),
      } : {}),
    }).then(onCreated).catch((failure) => setError(failure.message)).finally(() => setBusy(''));
  }

  const fields = [
    ['image', 'Cột ảnh', ['image']],
    ['question', 'Cột câu hỏi', ['text']],
  ];
  if (protocol === 'inference') fields.push(['reference', 'Tham chiếu cho Detect (tùy chọn)', ['text']],
    ['options', 'Danh sách lựa chọn nếu trắc nghiệm (tùy chọn)', ['text-list']]);
  if (protocol === 'yes-no') fields.push(['reference', 'Cột nhãn Yes/No', ['text', 'label']],
    ['pairKey', 'Mã nhóm câu hỏi đối ứng (tùy chọn)', ['text', 'other']],
    ['figureId', 'Mã hình trong nhóm (tùy chọn)', ['text', 'other']]);
  if (protocol === 'mmhal') fields.push(['reference', 'Cột đáp án tham chiếu', ['text']],
    ['imageContent', 'Cột nhãn nội dung ảnh', ['text-list']]);

  return (
    <form className="hub-sources" onSubmit={check}>
      <RepositoryField kind="model" label="Model" value={model} backend={backend} disabled={Boolean(busy)}
        onChange={(value) => { setModel(value); resetResult(); }} />
      <RepositoryField kind="dataset" label="Dataset" value={dataset} backend={backend} disabled={Boolean(busy)}
        onChange={chooseDataset}>
        {splits.length > 0 && (
          <label className="field">Cấu hình / split
            <select value={selected} disabled={Boolean(busy)} onChange={(event) => chooseSplit(event.target.value)}>
              <option value="">Chọn split</option>
              {splits.map(({ config, split }, index) => <option key={JSON.stringify([config, split])} value={index}>{config} / {split}</option>)}
            </select>
          </label>
        )}
        {dataset && !preview && !busy && (split || !splits.length) && (
          <button type="button" className="secondary hub-retry"
            onClick={() => split ? chooseSplit(selected) : loadSplits(dataset)}>Thử đọc lại dataset</button>
        )}
      </RepositoryField>
      {!model && !dataset && (
        <aside className="hub-empty-state" role="status">
          <span className="hub-empty-icon"><UiIcon name="layers" size={24} /></span>
          <div>
            <span className="hub-empty-eyebrow">Bắt đầu cấu hình</span>
            <h2>Chưa chọn model hoặc dataset</h2>
            <p>Tìm một model và một dataset trên Hugging Face để chọn split, khớp cột dữ liệu và kiểm tra tương thích trước khi chạy.</p>
          </div>
        </aside>
      )}
      {preview && (
        <fieldset className="panel hub-source">
          <legend>Cách chấm</legend>
          {preview.preset ? <p className="panel-help">Giao thức đã chọn · {PRESET_PROTOCOLS[protocol]}</p> : <div className="field">
            <span className="field-label-row">
              <label htmlFor="hub-protocol-select">Giao thức</label>
              <HelpTooltip {...TOOLTIPS.hubProtocol} />
            </span>
            <select id="hub-protocol-select" value={protocol} disabled={Boolean(busy)}
              onChange={(event) => { setProtocol(event.target.value); setMapping(({ image, question }) => ({ image, question })); resetResult(); }}>
              {PROTOCOLS.filter(([id]) => id !== 'mmhal' || preview.columns.some(({ kind }) => kind === 'text-list'))
                .map(([id, label]) => <option key={id} value={id}>{label}</option>)}
            </select>
          </div>}
          {!preview.preset && <div className="field-row">
            {fields.map(([key, label, kinds]) => {
              const available = preview.columns.filter(({ kind }) => kinds.includes(kind));
              return (
                <label className="field" key={key}>{label}
                  <select value={mapping[key] || ''} disabled={Boolean(busy)} onChange={(event) => {
                    setMapping({ ...mapping, [key]: event.target.value });
                    resetResult();
                  }}>
                    <option value="">{available.length ? 'Chọn cột' : 'Không có cột phù hợp'}</option>
                    {available.map(({ name }) => <option key={name} value={name}>{name}</option>)}
                  </select>
                </label>
              );
            })}
          </div>}
          {!model && <p className="panel-help">Chọn model để kiểm tra tương thích.</p>}
          <button type="submit" className="primary" disabled={Boolean(busy) || !model}>Kiểm tra tương thích</button>
        </fieldset>
      )}
      {busy && <p role="status">{busy}</p>}
      {error && <p className="notice notice-error" role="alert">{error}</p>}
      {result?.compatible && (
        <fieldset className="panel hub-source">
          <legend>Phạm vi và nơi chạy</legend>
          <p className="panel-help">Đã kiểm tra tương thích sơ bộ trên {result.rowsChecked} mẫu xem trước.</p>
          <div className="field-row">
            <div className="field">
              <span className="field-label-row">
                <label htmlFor="hub-execution-select">Nơi chạy</label>
                <HelpTooltip {...TOOLTIPS.hubExecution} />
              </span>
              <select id="hub-execution-select" value={execution} disabled={Boolean(busy)} onChange={(event) => setExecution(event.target.value)}>
                {EXECUTION_MODES.map((m) => (
                  <option key={m.id} value={m.id}>{m.label}</option>
                ))}
              </select>
            </div>
            <label className="field">Vị trí bắt đầu (từ 1)
              <input type="number" min="1" max={result.total ?? 1_000_001} value={startRow} disabled={Boolean(busy)}
                onChange={(event) => setStartRow(event.target.value)} />
            </label>
            <label className="field">Số mẫu
              <input type="number" min="1" max={Number.isFinite(limit) ? limit : undefined} value={count} disabled={Boolean(busy)}
                onChange={(event) => setCount(event.target.value)} />
            </label>
          </div>
          {execution === 'cloud' && (
            <CloudGpuPanel
              idPrefix="hub-infer"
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
              status={availability}
              disabled={Boolean(busy)}
              allowKaggleCli
              kaggleCliReady={Boolean(availability?.kaggle)}
              onKaggleVerified={() => setKaggleVerified(true)}
              onStatusRefresh={refreshAvailability}
            />
          )}
          {execution === 'api' && (
            <div className="detect-api-grid">
              <div className="detect-field">
                <label htmlFor="hub-api-provider">Nhà cung cấp API</label>
                <select id="hub-api-provider" value={apiProvider} disabled={Boolean(busy)} onChange={(e) => onProviderChange(e.target.value)}>
                  {Object.values(API_PROVIDER_PRESETS).map((preset) => (
                    <option key={preset.provider} value={preset.provider}>{preset.label}</option>
                  ))}
                </select>
              </div>
              <div className="detect-field">
                <label htmlFor="hub-api-model">Model ID</label>
                <input id="hub-api-model" type="text" value={apiModel} disabled={Boolean(busy)}
                  placeholder={providerMeta.model} onChange={(e) => setApiModel(e.target.value)} />
              </div>
              <div className="detect-field">
                <label htmlFor="hub-api-base-url">API Base URL</label>
                <input id="hub-api-base-url" type="url" value={apiBaseUrl} disabled={Boolean(busy)}
                  placeholder={providerMeta.base_url} onChange={(e) => setApiBaseUrl(e.target.value)} />
              </div>
              <div className="detect-field">
                <label htmlFor="hub-api-key">API Key {availability?.api_key_configured ? '(đã có trong .env)' : '(không lưu DB/Git)'}</label>
                <input id="hub-api-key" type="password" value={apiKey} disabled={Boolean(busy)} autoComplete="off"
                  placeholder={availability?.api_key_configured ? 'Đang dùng GEMINI_API_KEY / MMHAL_API_KEY' : providerMeta.key_placeholder}
                  onChange={(e) => setApiKey(e.target.value)} />
              </div>
            </div>
          )}
          {phiLocalUnavailable && <p className="panel-help">Chọn GPU Cloud (Colab/Kaggle) hoặc cài môi trường Python dành cho Phi-4 theo README.</p>}
          {availability?.local === false && <p className="panel-help">Backend chưa sẵn sàng để chạy nguồn Hub.</p>}
          {!validStart && <p className="field-error" role="alert">Vị trí bắt đầu phải nằm trong split.</p>}
          <p className="panel-help">
            {result.total != null && `Split có ${result.total.toLocaleString('vi-VN')} mẫu. `}
            {configuredLimit && `Giới hạn hệ thống mỗi lượt là ${configuredLimit.toLocaleString('vi-VN')} mẫu.`}
          </p>
          {!validCount && <p className="field-error" role="alert">{countError}</p>}
          <div className="hub-actions">
            <button type="button" className="primary" disabled={Boolean(busy) || !executionReady || phiLocalUnavailable || !validStart || !validCount}
              onClick={start}>Bắt đầu chạy</button>
            {result.total != null && result.total <= configuredLimit && (
            <button type="button" className="secondary" disabled={Boolean(busy)}
              onClick={() => { setStartRow('1'); setCount(String(result.total)); }}>
              Chọn toàn bộ split ({result.total} mẫu)
            </button>
            )}
          </div>
        </fieldset>
      )}
      {result && !result.compatible && (
        <div className="notice notice-error" role="alert">
          <strong>Cấu hình chưa hợp lệ</strong>
          <ul>{result.errors.map((reason) => <li key={reason}>{reason}</li>)}</ul>
        </div>
      )}
    </form>
  );
}
