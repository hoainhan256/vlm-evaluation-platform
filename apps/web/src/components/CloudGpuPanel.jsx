import { useRef, useState } from 'react';
import { CLOUD_PLATFORMS, KAGGLE_GPU_OPTIONS } from '../../../../shared/tasks.mjs';
import { UiIcon } from './UiIcon.jsx';
import { HelpTooltip } from './HelpTooltip.jsx';
import { TOOLTIPS } from '../lib/tooltips.js';

export function CloudGpuPanel({
  idPrefix = 'cloud',
  platform,
  onPlatformChange,
  gpu = 'NvidiaTeslaT4',
  onGpuChange,
  kaggleUsername = '',
  onKaggleUsernameChange,
  kaggleKey = '',
  onKaggleKeyChange,
  url,
  onUrlChange,
  token,
  onTokenChange,
  status = null,
  disabled = false,
  allowKaggleCli = true,
  kaggleCliReady = false,
  onKaggleVerified,
  onStatusRefresh,
}) {
  const [pinging, setPinging] = useState(false);
  const [pingResult, setPingResult] = useState(null);
  const [pingError, setPingError] = useState('');

  const [verifyingKaggle, setVerifyingKaggle] = useState(false);
  const [kaggleResult, setKaggleResult] = useState(null);
  const [kaggleError, setKaggleError] = useState('');
  const [kaggleFileNotice, setKaggleFileNotice] = useState('');
  const [saveToHome, setSaveToHome] = useState(true);
  const fileInputRef = useRef(null);

  const platforms = allowKaggleCli
    ? CLOUD_PLATFORMS
    : CLOUD_PLATFORMS.filter((item) => item.id !== 'kaggle_cli');
  const effectiveUrl = (url || status?.cloud_url_default || '').trim();
  const isKaggleApi = platform === 'kaggle_api';
  const isLiveTunnel = platform === 'colab' || platform === 'kaggle_live';
  const colabDirectUrl = status?.colab_direct_url || 'https://colab.research.google.com/#create=true';

  const savedKaggleReady = Boolean(status?.kaggle_api_configured) || Boolean(kaggleResult?.saved);
  const knownKaggleUser = kaggleUsername.trim() || kaggleResult?.username || status?.kaggle_username || '';
  const savedKaggleUser = kaggleResult?.username || status?.kaggle_username || '';
  const hasTypedKaggleCreds = Boolean(knownKaggleUser && kaggleKey.trim());
  const canVerifyKaggle = hasTypedKaggleCreds || savedKaggleReady;

  async function testConnection() {
    if (pinging || !effectiveUrl) return;
    setPinging(true);
    setPingError('');
    setPingResult(null);
    try {
      const response = await fetch('/api/cloud-gpu/ping', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          url: effectiveUrl,
          ...(token.trim() ? { token: token.trim() } : {}),
        }),
      });
      const data = await response.json();
      if (!response.ok || !data.ok) {
        throw new Error(data.error || `Không kết nối được tới GPU Cloud (HTTP ${response.status}).`);
      }
      setPingResult(data);
    } catch (err) {
      setPingError(err.message);
    } finally {
      setPinging(false);
    }
  }

  async function handleKaggleJsonFile(event) {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    setKaggleError('');
    setKaggleResult(null);
    setKaggleFileNotice('');
    try {
      const raw = await file.text();
      const parsed = JSON.parse(raw);
      const user = String(parsed?.username || '').trim();
      const key = String(parsed?.key || '').trim();
      if (!user || !key) {
        throw new Error('File JSON không chứa đủ trường "username" và "key" của kaggle.json.');
      }
      onKaggleUsernameChange?.(user);
      onKaggleKeyChange?.(key);
      setKaggleFileNotice(`Đã nạp tài khoản "${user}" từ file ${file.name}. Bấm "Kiểm tra & Lưu kết nối Kaggle" hoặc chạy ngay.`);
    } catch (err) {
      setKaggleError(err instanceof SyntaxError ? 'Không đọc được định dạng JSON của file kaggle.json.' : err.message);
    }
  }

  async function verifyKaggle() {
    if (verifyingKaggle || !canVerifyKaggle) return;
    setVerifyingKaggle(true);
    setKaggleError('');
    setKaggleResult(null);
    try {
      const response = await fetch('/api/cloud-gpu/kaggle/verify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          ...(kaggleUsername.trim() ? { username: kaggleUsername.trim() } : {}),
          ...(kaggleKey.trim() ? { key: kaggleKey.trim() } : {}),
          save: Boolean(saveToHome && hasTypedKaggleCreds),
        }),
      });
      const data = await response.json();
      if (!response.ok || !data.ok) {
        throw new Error(data.error || `Không xác thực được tài khoản Kaggle (HTTP ${response.status}).`);
      }
      setKaggleResult(data);
      setKaggleFileNotice('');
      onKaggleVerified?.(data);
      onStatusRefresh?.();
    } catch (err) {
      setKaggleError(err.message);
    } finally {
      setVerifyingKaggle(false);
    }
  }

  return (
    <div className="cloud-gpu-panel">
      <div className="cloud-gpu-head">
        <div className="cloud-gpu-title">
          <UiIcon name="cloud" size={18} />
          <strong>Kết nối GPU Cloud (Kaggle 1-Click / Google Colab)</strong>
          <HelpTooltip {...TOOLTIPS.cloudPlatform} />
        </div>
        <div className="cloud-notebook-links">
          {isKaggleApi && (
            <a
              className="secondary cloud-dl-btn"
              href="https://www.kaggle.com/settings"
              target="_blank"
              rel="noopener noreferrer"
            >
              <UiIcon name="externalLink" size={16} />Mở Kaggle Settings lấy kaggle.json
            </a>
          )}
          {platform === 'colab' && (
            <>
              <a
                className="colab-open-btn"
                href={colabDirectUrl}
                target="_blank"
                rel="noopener noreferrer"
              >
                <UiIcon name="externalLink" size={16} />Mở thẳng trên Google Colab
              </a>
              <a
                className="secondary cloud-dl-btn"
                href="/api/cloud-gpu/notebook?platform=colab"
                download="vlm-cloud-gpu-colab.ipynb"
              >
                <UiIcon name="download" size={16} />Tải .ipynb
              </a>
            </>
          )}
          {platform === 'kaggle_live' && (
            <a
              className="secondary cloud-dl-btn"
              href="/api/cloud-gpu/notebook?platform=kaggle"
              download="vlm-cloud-gpu-kaggle.ipynb"
            >
              <UiIcon name="download" size={16} />Tải Notebook Kaggle (.ipynb)
            </a>
          )}
        </div>
      </div>

      <div className="detect-api-grid">
        <div className={`detect-field${isKaggleApi ? '' : ' detect-field-wide'}`}>
          <span className="field-label-row">
            <label htmlFor={`${idPrefix}-cloud-platform`}>Nền tảng GPU Cloud</label>
          </span>
          <select
            id={`${idPrefix}-cloud-platform`}
            value={platform}
            disabled={disabled}
            onChange={(event) => {
              setPingResult(null);
              setPingError('');
              setKaggleResult(null);
              setKaggleError('');
              setKaggleFileNotice('');
              onPlatformChange(event.target.value);
            }}
          >
            {platforms.map((item) => (
              <option
                key={item.id}
                value={item.id}
                disabled={item.id === 'kaggle_cli' && !kaggleCliReady}
              >
                {item.label}{item.id === 'kaggle_cli' && !kaggleCliReady ? ' (cần cấu hình Kaggle CLI)' : ''}
              </option>
            ))}
          </select>
        </div>

        {isKaggleApi && (
          <div className="detect-field">
            <span className="field-label-row">
              <label htmlFor={`${idPrefix}-kaggle-gpu`}>Loại GPU trên Kaggle</label>
              <HelpTooltip {...TOOLTIPS.kaggleGpu} />
            </span>
            <select
              id={`${idPrefix}-kaggle-gpu`}
              value={gpu}
              disabled={disabled}
              onChange={(event) => onGpuChange?.(event.target.value)}
            >
              {KAGGLE_GPU_OPTIONS.map((item) => (
                <option key={item.id} value={item.id}>{item.label}</option>
              ))}
            </select>
          </div>
        )}

        {isKaggleApi && (
          <>
            {savedKaggleReady && (
              <div className="kaggle-saved-banner detect-field-wide" role="status">
                <UiIcon name="check" size={16} />
                <span>
                  Đã lưu sẵn tài khoản Kaggle: <strong>{savedKaggleUser}</strong>
                  {status?.kaggle_source === 'credentials_json'
                    ? ' (đã đăng nhập sẵn qua ~/.kaggle/credentials.json)'
                    : status?.kaggle_source === 'kaggle_json'
                      ? ' (từ ~/.kaggle/kaggle.json)'
                      : status?.kaggle_source === 'env'
                        ? ' (từ .env)'
                        : ''}
                  {' — '}Chỉ cần chọn loại GPU ở trên rồi bấm chạy ngay bằng 1 nút! (Hoặc nhập tài khoản khác bên dưới nếu muốn đổi.)
                </span>
              </div>
            )}

            <div className="detect-field">
              <span className="field-label-row">
                <label htmlFor={`${idPrefix}-kaggle-user`}>
                  Kaggle Username {savedKaggleReady ? '(đã lưu sẵn, có thể để trống)' : status?.kaggle_username ? `(đã nhận từ .env: ${status.kaggle_username})` : ''}
                </label>
              </span>
              <input
                id={`${idPrefix}-kaggle-user`}
                type="text"
                value={kaggleUsername}
                disabled={disabled}
                autoComplete="username"
                placeholder={knownKaggleUser ? `Đang dùng: ${knownKaggleUser}` : 'username-kaggle'}
                onChange={(event) => {
                  setKaggleResult(null);
                  setKaggleError('');
                  onKaggleUsernameChange?.(event.target.value);
                }}
              />
            </div>

            <div className="detect-field">
              <span className="field-label-row">
                <label htmlFor={`${idPrefix}-kaggle-key`}>
                  Kaggle API Key {savedKaggleReady ? '(đã lưu sẵn)' : '(từ file kaggle.json — không lưu vào DB/Git)'}
                </label>
              </span>
              <input
                id={`${idPrefix}-kaggle-key`}
                type="password"
                value={kaggleKey}
                disabled={disabled}
                autoComplete="off"
                placeholder={savedKaggleReady ? 'Đang dùng API key đã lưu trên máy' : 'API key hoặc token KGAT_...'}
                onChange={(event) => {
                  setKaggleResult(null);
                  setKaggleError('');
                  onKaggleKeyChange?.(event.target.value);
                }}
              />
            </div>
          </>
        )}

        {isLiveTunnel && (
          <>
            <div className="detect-field">
              <span className="field-label-row">
                <label htmlFor={`${idPrefix}-cloud-url`}>
                  Cloud GPU Worker URL {status?.cloud_url_configured ? '(đã có trong .env)' : ''}
                </label>
                <HelpTooltip {...TOOLTIPS.cloudWorkerUrl} />
              </span>
              <input
                id={`${idPrefix}-cloud-url`}
                type="url"
                value={url}
                disabled={disabled}
                placeholder={status?.cloud_url_default || 'https://xxxx-xxxx.trycloudflare.com'}
                onChange={(event) => {
                  setPingResult(null);
                  setPingError('');
                  onUrlChange(event.target.value);
                }}
              />
            </div>
            <div className="detect-field">
              <span className="field-label-row">
                <label htmlFor={`${idPrefix}-cloud-token`}>
                  Cloud Auth Token {status?.cloud_token_configured ? '(đã cấu hình trong .env)' : '(không lưu vào DB/Git)'}
                </label>
                <HelpTooltip {...TOOLTIPS.cloudAuthToken} />
              </span>
              <input
                id={`${idPrefix}-cloud-token`}
                type="password"
                value={token}
                disabled={disabled}
                autoComplete="off"
                placeholder={status?.cloud_token_configured ? 'Đang dùng VLM_CLOUD_GPU_TOKEN trong .env' : 'vlm-cloud-...'}
                onChange={(event) => {
                  setPingResult(null);
                  setPingError('');
                  onTokenChange(event.target.value);
                }}
              />
            </div>
          </>
        )}

        {platform === 'kaggle_cli' && (
          <p className="field-hint detect-field-wide">
            {kaggleCliReady
              ? `Kaggle CLI sẵn sàng (tài khoản: ${status?.kaggle_username ?? 'đã cấu hình'}). Backend sẽ tự đẩy notebook GPU T4 lên Kaggle và tải kết quả về.`
              : 'Kaggle CLI tự động cần MongoDB và VLM_KAGGLE_USERNAME trong .env. Hãy chuyển sang "Kaggle 1-Click Tự động" ở trên để chạy ngay mà không cần cài CLI hay MongoDB.'}
          </p>
        )}
      </div>

      {isKaggleApi && (
        <>
          <div className="kaggle-actions-row">
            <input
              ref={fileInputRef}
              type="file"
              accept=".json,application/json"
              style={{ display: 'none' }}
              disabled={disabled}
              onChange={handleKaggleJsonFile}
            />
            <button
              type="button"
              className="secondary kaggle-file-btn"
              disabled={disabled}
              onClick={() => fileInputRef.current?.click()}
            >
              <UiIcon name="upload" size={16} />Chọn file kaggle.json
            </button>
            <button
              type="button"
              className="secondary"
              disabled={disabled || verifyingKaggle || !canVerifyKaggle}
              onClick={verifyKaggle}
            >
              <UiIcon name={verifyingKaggle ? 'activity' : 'check'} size={16} />
              {verifyingKaggle
                ? 'Đang xác thực Kaggle…'
                : hasTypedKaggleCreds && saveToHome
                  ? 'Kiểm tra & Lưu kết nối Kaggle'
                  : 'Kiểm tra kết nối Kaggle'}
            </button>
            <label className="kaggle-save-check">
              <input
                type="checkbox"
                checked={saveToHome}
                disabled={disabled}
                onChange={(event) => setSaveToHome(event.target.checked)}
              />
              <span>Lưu vào <code>~/.kaggle/kaggle.json</code> trên máy để các lần sau bấm 1 nút là chạy ngay</span>
            </label>
          </div>
          <p className="field-hint" style={{ marginTop: 8, marginBottom: 0 }}>
            Chỉ cần thiết lập <strong>1 lần duy nhất</strong>: mở Kaggle Settings (đã đăng nhập sẵn) → bấm <em>Create New Token</em> để tải <code>kaggle.json</code> → chọn file tại đây → từ đó về sau chọn GPU và bấm chạy ngay trên web, tự đẩy bài và tự tải kết quả về!
          </p>
        </>
      )}

      {isLiveTunnel && (
        <div className="cloud-ping-row">
          <button
            type="button"
            className="secondary"
            disabled={disabled || pinging || !effectiveUrl}
            onClick={testConnection}
          >
            <UiIcon name={pinging ? 'activity' : 'cloud'} size={16} />
            {pinging ? 'Đang kiểm tra GPU Cloud…' : 'Kiểm tra kết nối GPU Cloud'}
          </button>
          <span className="field-hint">
            {platform === 'colab'
              ? 'Bấm "Mở thẳng trên Google Colab" ở góc trên → chọn GPU T4/L4/A100 → chạy 3 cell → dán URL & Token vào đây.'
              : 'Mở file .ipynb trên Kaggle Notebook → bật GPU T4 x2 & Internet ON → chạy 3 cell → dán URL & Token vào đây.'}
          </span>
        </div>
      )}

      {kaggleFileNotice && (
        <p className="notice cloud-ping-ok" role="status">
          <UiIcon name="check" size={16} />
          <span>{kaggleFileNotice}</span>
        </p>
      )}
      {kaggleResult && (
        <p className="notice cloud-ping-ok" role="status">
          <UiIcon name="check" size={16} />
          <span>
            Đã xác thực tài khoản Kaggle: <strong>{kaggleResult.username}</strong>
            {kaggleResult.saved ? ' · Đã lưu vào ~/.kaggle/kaggle.json để dùng 1-Click cho các lần sau.' : ' · Sẵn sàng chạy 1-Click.'}
          </span>
        </p>
      )}
      {kaggleError && (
        <p className="notice error" role="alert">{kaggleError}</p>
      )}

      {pingResult && (
        <p className="notice cloud-ping-ok" role="status">
          <UiIcon name="check" size={16} />
          <span>
            Đã kết nối <strong>{pingResult.platform === 'kaggle' ? 'Kaggle' : pingResult.platform === 'colab' ? 'Google Colab' : 'Cloud GPU'}</strong>
            {' · '}
            <strong>{pingResult.gpu}</strong>
            {pingResult.vram_gb > 0 ? ` (${pingResult.vram_gb} GB VRAM)` : ''}
            {pingResult.active_model ? ` · đang nạp ${pingResult.active_model}` : ' · sẵn sàng nhận lô'}.
          </span>
        </p>
      )}
      {pingError && (
        <p className="notice error" role="alert">{pingError}</p>
      )}
    </div>
  );
}
