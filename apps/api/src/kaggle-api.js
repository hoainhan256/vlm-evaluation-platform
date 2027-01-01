import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { existsSync, readFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { normalizeKaggleGpu } from '../../../shared/tasks.mjs';

const KAGGLE_RPC_BASE = 'https://api.kaggle.com/v1/kernels.KernelsApiService';
const KAGGLE_USER_RE = /^[A-Za-z0-9_-]{1,64}$/;
const LEGACY_HEX_RE = /^[0-9a-f]{32}$/i;

export function kaggleConfigFilePath() {
  return join(homedir(), '.kaggle', 'kaggle.json');
}

export function kaggleOAuthFilePath() {
  return join(homedir(), '.kaggle', 'credentials.json');
}

export function readLocalOAuthFile() {
  try {
    const file = kaggleOAuthFilePath();
    if (!existsSync(file)) return null;
    const parsed = JSON.parse(readFileSync(file, 'utf8'));
    const username = String(parsed?.username || '').trim();
    const key = String(parsed?.access_token || '').trim();
    if (username && key) return { username, key };
  } catch {
    // Ignore unreadable ~/.kaggle/credentials.json
  }
  return null;
}

export function readLocalKaggleFile() {
  try {
    const file = kaggleConfigFilePath();
    if (!existsSync(file)) return null;
    const parsed = JSON.parse(readFileSync(file, 'utf8'));
    const username = String(parsed?.username || '').trim();
    const key = String(parsed?.key || '').trim();
    if (username && key) return { username, key };
  } catch {
    // Ignore unreadable ~/.kaggle/kaggle.json
  }
  return null;
}

export function resolveKaggleCredentials({ username = '', key = '', env = process.env } = {}) {
  let user = String(username || env.VLM_KAGGLE_USERNAME || env.KAGGLE_USERNAME || '').trim();
  let secret = String(key || env.VLM_KAGGLE_KEY || env.KAGGLE_KEY || env.KAGGLE_API_TOKEN || '').trim();
  let source = user && secret ? (username || key ? 'request' : 'env') : null;
  if (!user || !secret) {
    const oauth = readLocalOAuthFile();
    if (oauth) {
      if (!user) user = oauth.username;
      if (!secret) secret = oauth.key;
      source = source || 'credentials_json';
    }
  }
  if (!user || !secret) {
    const local = readLocalKaggleFile();
    if (local) {
      if (!user) user = local.username;
      if (!secret) secret = local.key;
      source = source || 'kaggle_json';
    }
  }
  return { username: user, key: secret, configured: Boolean(user && secret), source };
}

export function resolveKaggleApiStatus(env = process.env) {
  const creds = resolveKaggleCredentials({ env });
  return {
    kaggle_api_configured: creds.configured,
    kaggle_username: creds.username || null,
    kaggle_source: creds.source,
  };
}

export async function saveKaggleCredentials({ username, key }) {
  const user = String(username || '').trim();
  const secret = String(key || '').trim();
  if (!KAGGLE_USER_RE.test(user) || !secret) {
    const err = new Error('Kaggle Username hoặc API Key không hợp lệ.');
    err.status = 400;
    throw err;
  }
  const dir = join(homedir(), '.kaggle');
  await mkdir(dir, { recursive: true });
  await writeFile(join(dir, 'kaggle.json'), JSON.stringify({ username: user, key: secret }) + '\n', { mode: 0o600 });
  return { username: user, saved: true };
}

export function kaggleAuthHeader(username, key) {
  const secret = String(key || '');
  if (secret.startsWith('KGAT_') || secret.startsWith('CfDJ') || (secret.length > 48 && !LEGACY_HEX_RE.test(secret))) {
    return `Bearer ${secret}`;
  }
  return `Basic ${Buffer.from(`${username}:${secret}`, 'utf8').toString('base64')}`;
}

export async function verifyKaggleCredentials({
  username = '',
  key = '',
  env = process.env,
  fetchImpl = (...args) => fetch(...args),
  timeoutMs = 15_000,
} = {}) {
  const creds = resolveKaggleCredentials({ username, key, env });
  if (!creds.configured || !KAGGLE_USER_RE.test(creds.username)) {
    const err = new Error('Nhập Kaggle Username và API Key (hoặc chọn file kaggle.json từ kaggle.com/settings).');
    err.status = 400;
    throw err;
  }
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  timer.unref?.();
  try {
    const response = await fetchImpl(`${KAGGLE_RPC_BASE}/ListKernels`, {
      method: 'POST',
      headers: {
        Authorization: kaggleAuthHeader(creds.username, creds.key),
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify({ group: 'PROFILE', pageSize: 1 }),
      signal: controller.signal,
    });
    if (response.status === 401 || response.status === 403) {
      const err = new Error('Kaggle Username hoặc API Key/Token không đúng hoặc đã hết hạn (HTTP 401/403).');
      err.status = 401;
      throw err;
    }
    if (!response.ok) {
      const err = new Error(`Kaggle API trả về lỗi HTTP ${response.status}.`);
      err.status = 502;
      throw err;
    }
    return { ok: true, username: creds.username };
  } catch (error) {
    if (error.status) throw error;
    const err = new Error(
      error.name === 'AbortError'
        ? 'Hết thời gian kiểm tra tài khoản Kaggle (15 giây).'
        : 'Không kết nối được tới Kaggle API. Kiểm tra kết nối Internet.',
    );
    err.status = 502;
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

export async function runHubNotebookOnKaggleRest({
  job,
  notebookObj,
  directory,
  outputName = 'benchmark-result.json',
  gpuType = 'NvidiaTeslaT4',
  username = '',
  key = '',
  env = process.env,
  setPhase,
  setRemote,
  signal,
  fetchImpl = (...args) => fetch(...args),
  pollMs = 15_000,
  timeoutMs = 60 * 60 * 1000,
}) {
  const creds = resolveKaggleCredentials({ username, key, env });
  if (!creds.configured) {
    throw new Error('Thiếu Kaggle Username & API Key/OAuth. Nhập trên web hoặc đăng nhập Kaggle.');
  }
  const shape = normalizeKaggleGpu(gpuType, 'NvidiaTeslaT4');
  const enableGpu = shape !== 'None';
  const auth = kaggleAuthHeader(creds.username, creds.key);
  const slugShort = `vlm-${job.run_id.slice(4)}`;
  const fullSlug = job.kaggle_run?.notebook ?? `${creds.username}/${slugShort}`;
  const [owner, kernelSlug] = fullSlug.split('/');

  if (!job.kaggle_run) {
    await setPhase('kaggle_submitting');
    const pushPayload = {
      slug: fullSlug,
      newTitle: slugShort,
      text: JSON.stringify(notebookObj),
      language: 'python',
      kernelType: 'notebook',
      isPrivate: true,
      enableGpu,
      enableInternet: true,
      ...(enableGpu ? { machineShape: shape } : {}),
      datasetDataSources: [],
      competitionDataSources: [],
      kernelDataSources: [],
      modelDataSources: [],
      categoryIds: [],
    };
    await setRemote({ notebook: fullSlug, version: null, gpu: shape, transport: 'kaggle_rest' });
    const pushRes = await fetchImpl(`${KAGGLE_RPC_BASE}/SaveKernel`, {
      method: 'POST',
      headers: { Authorization: auth, 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(pushPayload),
      signal,
    });
    const pushText = await pushRes.text();
    if (!pushRes.ok) {
      throw new Error(`Không đẩy được notebook lên Kaggle (HTTP ${pushRes.status}): ${pushText.slice(0, 220)}`);
    }
    let version = 1;
    try {
      const parsed = JSON.parse(pushText);
      if (parsed?.error) throw new Error(`Kaggle báo lỗi: ${parsed.error}`);
      version = Number(parsed?.versionNumber) || 1;
    } catch (err) {
      if (err.message?.startsWith('Kaggle báo lỗi')) throw err;
    }
    await setRemote({ notebook: fullSlug, version, gpu: shape, transport: 'kaggle_rest' });
  }

  let phase = 'kaggle_waiting_status';
  await setPhase(phase);
  const statusUrl = `${KAGGLE_RPC_BASE}/GetKernelSessionStatus`;
  const outputUrl = `${KAGGLE_RPC_BASE}/ListKernelSessionOutput`;
  const deadline = Date.now() + timeoutMs;
  let failures = 0;

  while (Date.now() < deadline) {
    signal?.throwIfAborted();
    let state = '';
    let failureMessage = '';
    try {
      const res = await fetchImpl(statusUrl, {
        method: 'POST',
        headers: { Authorization: auth, 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify({ userName: owner, kernelSlug }),
        signal,
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state = String(data?.status || '').toLowerCase().split('.').at(-1);
      failureMessage = String(data?.failureMessage || '').trim();
      failures = 0;
    } catch {
      failures += 1;
      if (failures >= 5) {
        throw new Error('Không đọc được trạng thái Kaggle API. Kiểm tra lại kết nối và tài khoản Kaggle.');
      }
    }
    const nextPhase = ['queued', 'pending'].includes(state) ? 'kaggle_queued'
      : ['running', 'in_progress'].includes(state) ? 'kaggle_running' : phase;
    if (nextPhase !== phase) {
      phase = nextPhase;
      await setPhase(phase);
    }
    if (['error', 'failed', 'cancelled', 'canceled', 'cancelacknowledged', 'cancel_acknowledged'].includes(state)) {
      throw new Error(
        `Notebook Kaggle thất bại${failureMessage ? `: ${failureMessage}` : '. Kiểm tra quota GPU 30h/tuần và xác minh số điện thoại Kaggle.'}`,
      );
    }
    if (['complete', 'completed', 'succeeded'].includes(state)) {
      await setPhase('kaggle_downloading');
      const outRes = await fetchImpl(outputUrl, {
        method: 'POST',
        headers: { Authorization: auth, 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify({ userName: owner, kernelSlug, pageSize: 100 }),
        signal,
      });
      if (!outRes.ok) throw new Error(`Không lấy được danh sách tệp kết quả từ Kaggle (HTTP ${outRes.status}).`);
      const outJson = await outRes.json();
      const files = Array.isArray(outJson?.files) ? outJson.files : [];
      const wanted = files.filter((file) => /^(benchmark-result\.json|hf-[0-9]{4,8}\.png)$/.test(String(file?.fileName || '')));
      if (!wanted.some((file) => file.fileName === outputName)) {
        throw new Error(`Kaggle đã chạy xong nhưng không có tệp ${outputName}.`);
      }
      for (const file of wanted) {
        let isKaggleHost = false;
        try {
          const host = new URL(file.url).hostname.toLowerCase();
          isKaggleHost = host === 'kaggle.com' || host.endsWith('.kaggle.com');
        } catch {
          isKaggleHost = false;
        }
        const dlRes = await fetchImpl(file.url, {
          method: 'GET',
          headers: isKaggleHost ? { Authorization: auth } : {},
          signal,
        });
        if (!dlRes.ok) throw new Error(`Không tải được tệp ${file.fileName} từ Kaggle (HTTP ${dlRes.status}).`);
        const bytes = Buffer.from(await dlRes.arrayBuffer());
        await writeFile(join(directory, file.fileName), bytes, { mode: 0o600 });
      }
      const resultPath = join(directory, outputName);
      await readFile(resultPath);
      return resultPath;
    }
    await sleep(pollMs, undefined, { signal });
  }
  throw new Error('Hết thời gian chờ Kaggle API.');
}
