import { useState } from 'react';
import { CLOUD_PLATFORMS } from '../../../../shared/tasks.mjs';
import { UiIcon } from './UiIcon.jsx';
import { HelpTooltip } from './HelpTooltip.jsx';
import { TOOLTIPS } from '../lib/tooltips.js';

export function CloudGpuPanel({
  idPrefix = 'cloud',
  platform,
  onPlatformChange,
  url,
  onUrlChange,
  token,
  onTokenChange,
  status = null,
  disabled = false,
  allowKaggleCli = true,
  kaggleCliReady = false,
}) {
  const [pinging, setPinging] = useState(false);
  const [pingResult, setPingResult] = useState(null);
  const [pingError, setPingError] = useState('');

  const platforms = allowKaggleCli
    ? CLOUD_PLATFORMS
    : CLOUD_PLATFORMS.filter((item) => item.id !== 'kaggle_cli');
  const effectiveUrl = (url || status?.cloud_url_default || '').trim();
  const isLiveTunnel = platform !== 'kaggle_cli';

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

  return (
    <div className="cloud-gpu-panel">
      <div className="cloud-gpu-head">
        <div className="cloud-gpu-title">
          <UiIcon name="cloud" size={18} />
          <strong>Kết nối GPU Cloud (Google Colab / Kaggle)</strong>
          <HelpTooltip {...TOOLTIPS.cloudPlatform} />
        </div>
        <div className="cloud-notebook-links">
          <a
            className="secondary cloud-dl-btn"
            href="/api/cloud-gpu/notebook?platform=colab"
            download="vlm-cloud-gpu-colab.ipynb"
          >
            <UiIcon name="download" size={16} />Tải Notebook Colab (.ipynb)
          </a>
          <a
            className="secondary cloud-dl-btn"
            href="/api/cloud-gpu/notebook?platform=kaggle"
            download="vlm-cloud-gpu-kaggle.ipynb"
          >
            <UiIcon name="download" size={16} />Tải Notebook Kaggle (.ipynb)
          </a>
        </div>
      </div>

      <div className="detect-api-grid">
        <div className="detect-field detect-field-wide">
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

        {isLiveTunnel ? (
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
        ) : (
          <p className="field-hint detect-field-wide">
            {kaggleCliReady
              ? `Kaggle CLI sẵn sàng (tài khoản: ${status?.kaggle_username ?? 'đã cấu hình'}). Backend sẽ tự đẩy notebook GPU T4 lên Kaggle và tải kết quả về.`
              : 'Kaggle CLI tự động cần MongoDB và VLM_KAGGLE_USERNAME trong .env. Nếu muốn chạy nhanh không cần CLI, chọn Google Colab hoặc Kaggle Live GPU ở trên.'}
          </p>
        )}
      </div>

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
            Mở file <code>.ipynb</code> trên Colab/Kaggle → bật GPU T4 → chạy 3 cell → dán URL &amp; Token vào đây.
          </span>
        </div>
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
