import express from 'express';
import { KAGGLE_GPU_OPTIONS } from '../../../shared/tasks.mjs';
import {
  resolveKaggleApiStatus,
  saveKaggleCredentials,
  verifyKaggleCredentials,
} from './kaggle-api.js';

const DEFAULT_REPO_URL = 'https://github.com/hoainhan256/vlm-evaluation-platform.git';
const DEFAULT_BRANCH = 'main';
const DEFAULT_PORT = 8765;

export function buildColabDirectUrl(env = process.env) {
  const custom = String(env.VLM_COLAB_NOTEBOOK_URL || '').trim();
  if (custom) return custom;
  const repo = String(env.VLM_CLOUD_REPO_URL || DEFAULT_REPO_URL).trim().replace(/\.git$/, '');
  const branch = String(env.VLM_CLOUD_REPO_BRANCH || DEFAULT_BRANCH).trim() || DEFAULT_BRANCH;
  const match = repo.match(/github\.com\/([^/]+)\/([^/]+)$/i);
  if (match) {
    return `https://colab.research.google.com/github/${match[1]}/${match[2]}/blob/${branch}/notebooks/vlm-cloud-gpu-colab.ipynb`;
  }
  return 'https://colab.research.google.com/#create=true';
}

export function normalizeCloudUrl(url, env = process.env) {
  const raw = String(url || env.VLM_CLOUD_GPU_URL || '').trim().replace(/\/+$/, '');
  if (!raw) return '';
  return /^https?:\/\/[^/\s]+/i.test(raw) ? raw : '';
}

export function resolveCloudStatus(env = process.env) {
  const defaultUrl = normalizeCloudUrl('', env);
  const kaggleOwner = String(env.VLM_KAGGLE_USERNAME || '').trim();
  const kaggleCliConfigured = /^[a-z0-9_-]+$/i.test(kaggleOwner);
  const kaggleApi = resolveKaggleApiStatus(env);
  return {
    cloud_url_configured: Boolean(defaultUrl),
    cloud_url_default: defaultUrl,
    cloud_token_configured: Boolean(String(env.VLM_CLOUD_GPU_TOKEN || '').trim()),
    kaggle_cli_configured: kaggleCliConfigured,
    kaggle_api_configured: kaggleApi.kaggle_api_configured,
    kaggle_username: kaggleApi.kaggle_username || (kaggleCliConfigured ? kaggleOwner : null),
    kaggle_source: kaggleApi.kaggle_source,
    kaggle_gpu_options: KAGGLE_GPU_OPTIONS,
    colab_direct_url: buildColabDirectUrl(env),
  };
}

export async function pingCloudGpuWorker({
  url,
  token = '',
  env = process.env,
  fetchImpl = (...args) => fetch(...args),
  timeoutMs = 15_000,
}) {
  const resolvedUrl = normalizeCloudUrl(url, env);
  if (!resolvedUrl) {
    const err = new Error('Nhập Cloud GPU Worker URL hợp lệ (bắt đầu bằng https:// hoặc http://).');
    err.status = 400;
    throw err;
  }
  const resolvedToken = String(token || env.VLM_CLOUD_GPU_TOKEN || '').trim();
  const headers = { Accept: 'application/json' };
  if (resolvedToken) headers.Authorization = `Bearer ${resolvedToken}`;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  timer.unref?.();
  try {
    const response = await fetchImpl(`${resolvedUrl}/health`, {
      method: 'GET',
      headers,
      signal: controller.signal,
    });
    const text = await response.text();
    let data = null;
    try {
      data = JSON.parse(text);
    } catch {
      // Handled below
    }
    if (response.status === 401 || response.status === 403) {
      const err = new Error('Sai Cloud Auth Token (HTTP 401/403). Kiểm tra lại token in ra ở Cell 3 trên Colab/Kaggle.');
      err.status = 401;
      throw err;
    }
    if (!response.ok || !data || data.ok !== true) {
      const err = new Error(data?.error || `GPU Cloud Worker trả về lỗi HTTP ${response.status}.`);
      err.status = 502;
      throw err;
    }
    return {
      ok: true,
      url: resolvedUrl,
      platform: data.platform || 'cloud',
      cuda: Boolean(data.cuda),
      gpu: data.gpu || 'CPU',
      vram_gb: typeof data.vram_gb === 'number' ? data.vram_gb : 0,
      vram_allocated_gb: typeof data.vram_allocated_gb === 'number' ? data.vram_allocated_gb : 0,
      active_model: data.active_model || null,
      capabilities: Array.isArray(data.capabilities) ? data.capabilities : ['detect_slot', 'judge_mmhal', 'infer_batch'],
    };
  } catch (error) {
    if (error.status) throw error;
    const err = new Error(
      error.name === 'AbortError'
        ? 'Hết thời gian chờ kết nối tới GPU Cloud Worker (15 giây). Kiểm tra Notebook Colab/Kaggle còn chạy không.'
        : 'Không kết nối được tới GPU Cloud Worker. Kiểm tra lại URL tunnel và kết nối mạng.',
    );
    err.status = 502;
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

export function buildCloudNotebook(platform = 'colab', {
  repoUrl = DEFAULT_REPO_URL,
  branch = DEFAULT_BRANCH,
  port = DEFAULT_PORT,
} = {}) {
  const plat = String(platform || 'colab').toLowerCase().startsWith('kaggle') ? 'kaggle' : 'colab';
  const title = plat === 'kaggle' ? 'Kaggle GPU' : 'Google Colab GPU';
  const workdir = plat === 'kaggle'
    ? '/kaggle/working/vlm-evaluation-platform'
    : '/content/vlm-evaluation-platform';

  const introMd = [
    `# VLM Evaluation Platform — ${title} Cloud Worker`,
    '',
    'Notebook này biến GPU trên cloud (T4 / P100 / L4 / A100) thành **GPU Cloud Worker** cho web cục bộ:',
    '- Hỗ trợ **Detector Tri-Jury v1** (chọn riêng từng bước Slot 1 / Slot 2 / Slot 3 hoặc cả 3 bước).',
    '- Hỗ trợ **Chấm điểm MMHal (B06)** bằng mô hình giám khảo GPU.',
    '- Hỗ trợ **Suy luận Benchmark** không chiếm GPU máy cá nhân.',
    '',
    '**Hướng dẫn 3 bước:**',
    plat === 'kaggle'
      ? '1. Trong Kaggle: mở **Settings → Accelerator → GPU T4 x2 (hoặc P100)** và bật **Internet ON**.'
      : '1. Trong Google Colab: mở **Runtime → Change runtime type → T4 GPU (hoặc L4 / A100)**.',
    '2. Chạy lần lượt 3 cell bên dưới (**Run All**).',
    '3. Sao chép **Cloud GPU Worker URL** và **Cloud Auth Token** in ra ở Cell 3 rồi dán vào Web UI (bấm *Kiểm tra kết nối GPU*).',
  ].join('\n');

  const cell1 = [
    '# Cell 1: Kiểm tra GPU và cài đặt gói cần thiết',
    'import os, stat, subprocess, sys, urllib.request',
    "subprocess.run(['nvidia-smi'], check=False)",
    "pkgs = ['transformers>=5.20.0,<5.30', 'accelerate>=1.10', 'bitsandbytes>=0.49', 'huggingface_hub>=0.30', 'hf_transfer', 'num2words', 'timm', 'einops', 'sentencepiece', 'pillow']",
    "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *pkgs], check=True)",
    "cf = '/usr/local/bin/cloudflared' if os.access('/usr/local/bin', os.W_OK) else './cloudflared'",
    'if not os.path.exists(cf):',
    "    urllib.request.urlretrieve('https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64', cf)",
    '    os.chmod(cf, os.stat(cf).st_mode | stat.S_IEXEC)',
    "print('Cài đặt hoàn tất:', cf)",
  ].join('\n');

  const cell2 = [
    '# Cell 2: Tải mã nguồn dự án',
    'import os, subprocess',
    `REPO_URL = ${JSON.stringify(repoUrl)}  # Đổi sang link repo GitHub của bạn nếu dùng fork riêng`,
    `BRANCH = ${JSON.stringify(branch)}`,
    `WORKDIR = ${JSON.stringify(workdir)}`,
    'if not os.path.isdir(WORKDIR):',
    "    subprocess.run(['git', 'clone', '--depth', '1', '-b', BRANCH, REPO_URL, WORKDIR], check=True)",
    'else:',
    "    subprocess.run(['git', '-C', WORKDIR, 'pull', '--ff-only'], check=False)",
    'os.chdir(WORKDIR)',
    "print('Thư mục làm việc:', os.getcwd())",
  ].join('\n');

  const cell3 = [
    '# Cell 3: Khởi động GPU Cloud Worker + mở HTTPS Tunnel',
    'import os, re, secrets, subprocess, sys, threading, time',
    "os.environ['HF_HUB_OFFLINE'] = '0'",
    `os.environ['VLM_CLOUD_PLATFORM'] = ${JSON.stringify(plat)}`,
    "TOKEN = os.environ.get('VLM_CLOUD_GPU_TOKEN') or ('vlm-cloud-' + secrets.token_urlsafe(24))",
    "os.environ['VLM_CLOUD_GPU_TOKEN'] = TOKEN",
    `PORT = ${Number(port)}`,
    "worker_proc = subprocess.Popen([sys.executable, '-m', 'worker.cloud_gpu_worker', '--host', '127.0.0.1', '--port', str(PORT), '--token', TOKEN])",
    'time.sleep(2)',
    "cf = '/usr/local/bin/cloudflared' if os.path.exists('/usr/local/bin/cloudflared') else './cloudflared'",
    "tunnel = subprocess.Popen([cf, 'tunnel', '--url', f'http://127.0.0.1:{PORT}', '--no-autoupdate'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)",
    'for line in tunnel.stdout:',
    "    m = re.search(r'(https://[a-z0-9-]+\\.trycloudflare\\.com)', line)",
    '    if m:',
    "        print('=' * 72, flush=True)",
    `        print('GPU CLOUD WORKER (${title}) ĐÃ SẴN SÀNG!', flush=True)`,
    "        print('Cloud GPU Worker URL :', m.group(1), flush=True)",
    "        print('Cloud Auth Token     :', TOKEN, flush=True)",
    "        print('=' * 72, flush=True)",
    "        print('Giữ cell này đang chạy trong suốt quá trình Detect / Judge / Inference.', flush=True)",
    '        break',
    'threading.Thread(target=lambda: [None for _ in tunnel.stdout], daemon=True).start()',
    'try:',
    '    worker_proc.wait()',
    'except KeyboardInterrupt:',
    '    tunnel.terminate()',
    '    worker_proc.terminate()',
  ].join('\n');

  return {
    nbformat: 4,
    nbformat_minor: 5,
    metadata: {
      kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' },
      language_info: { name: 'python' },
      ...(plat === 'colab' ? { accelerator: 'GPU', colab: { provenance: [], gpuType: 'T4' } } : {}),
    },
    cells: [
      { cell_type: 'markdown', id: 'intro', metadata: {}, source: introMd },
      { cell_type: 'code', id: 'setup', execution_count: null, metadata: {}, outputs: [], source: cell1 },
      { cell_type: 'code', id: 'repo', execution_count: null, metadata: {}, outputs: [], source: cell2 },
      { cell_type: 'code', id: 'serve', execution_count: null, metadata: {}, outputs: [], source: cell3 },
    ],
  };
}

export function createCloudGpuRouter({ env = process.env, fetchImpl } = {}) {
  const router = express.Router();

  router.get('/status', (_request, response) => {
    response.set('Cache-Control', 'no-store');
    return response.json(resolveCloudStatus(env));
  });

  router.post('/ping', async (request, response) => {
    const body = request.body ?? {};
    try {
      const info = await pingCloudGpuWorker({
        url: typeof body.url === 'string' ? body.url : '',
        token: typeof body.token === 'string' ? body.token : '',
        env,
        fetchImpl,
      });
      response.set('Cache-Control', 'no-store');
      return response.json(info);
    } catch (error) {
      return response.status(error.status || 502).json({ ok: false, error: error.message });
    }
  });

  router.post('/kaggle/verify', async (request, response) => {
    const body = request.body ?? {};
    const username = typeof body.username === 'string' ? body.username.trim() : '';
    const key = typeof body.key === 'string' ? body.key.trim() : '';
    const save = Boolean(body.save);
    try {
      const verified = await verifyKaggleCredentials({ username, key, env, fetchImpl });
      let saved = false;
      const effectiveUser = username || verified.username || '';
      if (save && effectiveUser && key) {
        await saveKaggleCredentials({ username: effectiveUser, key });
        saved = true;
      }
      response.set('Cache-Control', 'no-store');
      return response.json({ ...verified, saved });
    } catch (error) {
      return response.status(error.status || 502).json({ ok: false, error: error.message });
    }
  });

  router.get('/notebook', (request, response) => {
    const rawPlatform = String(request.query.platform || 'colab').toLowerCase();
    const plat = rawPlatform.startsWith('kaggle') ? 'kaggle' : 'colab';
    const repoUrl = String(env.VLM_CLOUD_REPO_URL || DEFAULT_REPO_URL).trim() || DEFAULT_REPO_URL;
    const branch = String(env.VLM_CLOUD_REPO_BRANCH || DEFAULT_BRANCH).trim() || DEFAULT_BRANCH;
    const notebook = buildCloudNotebook(plat, { repoUrl, branch });
    const filename = plat === 'kaggle' ? 'vlm-cloud-gpu-kaggle.ipynb' : 'vlm-cloud-gpu-colab.ipynb';
    response
      .set('Content-Type', 'application/x-ipynb+json; charset=utf-8')
      .set('Content-Disposition', `attachment; filename="${filename}"`)
      .set('Cache-Control', 'no-store')
      .send(JSON.stringify(notebook, null, 2) + '\n');
  });

  return router;
}
