export const ACTIVITY_REFRESH_EVENT = 'vlm:activity-refresh';

export function notifyActivityChanged() {
  if (typeof window !== 'undefined' && typeof window.dispatchEvent === 'function') {
    window.dispatchEvent(new window.Event(ACTIVITY_REFRESH_EVENT));
  }
}

export function formatElapsed(startedAt, nowMs = Date.now()) {
  if (!startedAt) return '';
  const startMs = typeof startedAt === 'number' ? startedAt : Date.parse(startedAt);
  if (!Number.isFinite(startMs)) return '';
  const totalSec = Math.max(0, Math.floor((nowMs - startMs) / 1000));
  const hours = Math.floor(totalSec / 3600);
  const minutes = Math.floor((totalSec % 3600) / 60);
  const seconds = totalSec % 60;
  const pad = (n) => String(n).padStart(2, '0');
  if (hours > 0) return `${hours} giờ ${pad(minutes)} phút`;
  if (minutes > 0) return `${minutes} phút ${pad(seconds)} giây`;
  return `${seconds} giây`;
}

export function formatEta(remainingMs) {
  if (!Number.isFinite(remainingMs)) return '';
  if (remainingMs <= 0) return 'sắp xong';
  if (remainingMs < 10_000) return '< 10 giây';
  const totalSec = Math.round(remainingMs / 1000);
  if (totalSec < 60) return `~${totalSec} giây`;
  const totalMin = Math.floor(totalSec / 60);
  const remSec = totalSec % 60;
  if (totalMin < 10) {
    return remSec >= 10 ? `~${totalMin} phút ${remSec} giây` : `~${totalMin} phút`;
  }
  if (totalMin < 60) return `~${Math.round(totalSec / 60)} phút`;
  const hours = Math.floor(totalMin / 60);
  const minutes = Math.round((totalSec - hours * 3600) / 60);
  if (minutes === 60) return `~${hours + 1} giờ 00 phút`;
  return `~${hours} giờ ${String(minutes).padStart(2, '0')} phút`;
}

export function formatClockTime(targetMs) {
  if (!Number.isFinite(targetMs)) return '';
  const d = new Date(targetMs);
  return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

export function formatSpeed(msPerSample) {
  if (!Number.isFinite(msPerSample) || msPerSample <= 0) return '';
  if (msPerSample < 1000) {
    return `~${Math.max(1, Math.round(60_000 / msPerSample))} mẫu/phút`;
  }
  if (msPerSample < 60_000) {
    return `~${(msPerSample / 1000).toFixed(1).replace('.', ',')} giây/mẫu`;
  }
  return `~${(msPerSample / 60_000).toFixed(1).replace('.', ',')} phút/mẫu`;
}

const _etaHistory = new Map();
const MAX_ETA_POINTS = 20;

export function resetEtaHistory() {
  _etaHistory.clear();
}

export function recordProgressCheckpoint(taskKey, completed, nowMs = Date.now()) {
  if (!taskKey || !Number.isFinite(completed) || completed <= 0 || !Number.isFinite(nowMs)) return [];
  let points = _etaHistory.get(taskKey);
  if (!points) {
    points = [];
    _etaHistory.set(taskKey, points);
  }
  const last = points[points.length - 1];
  if (last && completed < last.completed) {
    points.length = 0;
  }
  if (!points.length || completed > points[points.length - 1].completed) {
    points.push({ completed, atMs: nowMs });
    if (points.length > MAX_ETA_POINTS) points.shift();
  }
  return points;
}

const WAITING_PHASES = new Set([
  'queued',
  'kaggle_submitting',
  'kaggle_pushing',
  'kaggle_queued',
  'kaggle_waiting_status',
]);

export function estimateTaskEta({
  taskKey = '',
  completed = 0,
  total = 0,
  startedAt = null,
  nowMs = Date.now(),
  phase = '',
  status = 'running',
  cloudLive = null,
} = {}) {
  const safeTotal = Math.max(0, Number(total) || 0);
  const safeDone = Math.min(safeTotal, Math.max(0, Number(completed) || 0));
  if (safeTotal <= 0 || ['completed', 'failed', 'paused'].includes(status)) return null;

  const effectivePhase = String(cloudLive?.phase || phase || '').toLowerCase();
  if (status === 'queued' || (WAITING_PHASES.has(effectivePhase) && safeDone === 0)) {
    return {
      state: 'waiting',
      short: 'Đang chờ GPU',
      etaText: '',
      finishAtText: '',
      speedText: '',
      preliminary: false,
      detail: 'Chưa ước tính thời gian khi đang xếp hàng chờ cấp GPU.',
    };
  }
  if (safeDone <= 0) {
    return {
      state: 'calibrating',
      short: 'Đang đo tốc độ…',
      etaText: '',
      finishAtText: '',
      speedText: '',
      preliminary: true,
      detail: 'Sẽ hiện thời gian dự kiến ngay khi hoàn tất mẫu/lô đầu tiên.',
    };
  }
  if (safeDone >= safeTotal) {
    return {
      state: 'finishing',
      short: 'Đang hoàn tất…',
      etaText: 'sắp xong',
      finishAtText: formatClockTime(nowMs),
      speedText: '',
      preliminary: false,
      detail: 'Đã xử lý xong toàn bộ mẫu, đang tổng hợp và lưu kết quả…',
    };
  }

  const points = taskKey ? recordProgressCheckpoint(taskKey, safeDone, nowMs) : [];
  let msPerSample = null;
  let lastCheckpointAt = nowMs;
  let preliminary = false;

  if (points.length >= 2) {
    const anchor = points[0];
    const latest = points[points.length - 1];
    const deltaSamples = latest.completed - anchor.completed;
    const deltaMs = latest.atMs - anchor.atMs;
    if (deltaSamples > 0 && deltaMs >= 1000) {
      msPerSample = deltaMs / deltaSamples;
      lastCheckpointAt = latest.atMs;
    }
  }

  if (msPerSample === null) {
    const startMs = typeof startedAt === 'number' ? startedAt : (startedAt ? Date.parse(startedAt) : NaN);
    if (!Number.isFinite(startMs) || nowMs <= startMs) {
      return {
        state: 'calibrating',
        short: 'Đang đo tốc độ…',
        etaText: '',
        finishAtText: '',
        speedText: '',
        preliminary: true,
        detail: 'Đang đo tốc độ xử lý thực tế…',
      };
    }
    const elapsedMs = nowMs - startMs;
    msPerSample = elapsedMs / safeDone;
    lastCheckpointAt = points[points.length - 1]?.atMs ?? nowMs;
    preliminary = safeDone <= 12 && elapsedMs > 45_000;
  }

  const remainingSamples = safeTotal - safeDone;
  const sinceLastMs = Math.max(0, nowMs - lastCheckpointAt);
  const rawRemainingMs = remainingSamples * msPerSample;
  const smoothedRemainingMs = Math.max(
    1000,
    Math.round(rawRemainingMs - Math.min(msPerSample * 0.85, sinceLastMs)),
  );
  const etaText = formatEta(smoothedRemainingMs);
  const finishAtText = formatClockTime(nowMs + smoothedRemainingMs);
  const speedText = formatSpeed(msPerSample);

  return {
    state: 'ready',
    remainingMs: smoothedRemainingMs,
    msPerSample,
    preliminary,
    short: `Còn ${etaText}`,
    etaText,
    finishAtText,
    speedText,
    detail: `Dự kiến còn ${etaText} (xong ~${finishAtText}) · ${speedText}${preliminary ? ' (sơ bộ, đang tinh chỉnh sau nạp model)' : ''}`,
  };
}

export function getActivityProgress(task) {
  const total = Math.max(0, Number(task?.total) || 0);
  const completed = Math.min(total, Math.max(0, Number(task?.completed) || 0));
  const percent = total > 0 ? Math.round((completed / total) * 100) : 0;
  const indeterminate = task?.status !== 'paused' && (total === 0 || completed === 0);
  return { total, completed, percent, indeterminate };
}

export function getKagglePhaseBadge(phase, cloudLive = null) {
  const effectivePhase = cloudLive?.phase || phase || '';
  const gpuRaw = String(cloudLive?.gpu || '');
  const gpuShort = gpuRaw.includes('P100') ? 'Tesla P100' : gpuRaw === 'None' ? 'CPU' : 'Tesla T4';
  const chunkSuffix = cloudLive?.chunk_total > 1
    ? ` (lô ${cloudLive.chunk_index || 1}/${cloudLive.chunk_total})`
    : '';
  if (effectivePhase === 'kaggle_submitting' || effectivePhase === 'kaggle_pushing') {
    return {
      tone: 'submitting',
      badge: `Đang gửi lên Kaggle${chunkSuffix}`,
      detail: `Đang đóng gói và gửi bài lên Kaggle ${gpuShort}…`,
      kernelSlug: cloudLive?.kernel_slug || null,
      kernelUrl: cloudLive?.kernel_url || null,
    };
  }
  if (effectivePhase === 'kaggle_queued' || effectivePhase === 'kaggle_waiting_status') {
    return {
      tone: 'queued',
      badge: `Đang chờ Kaggle cấp GPU (QUEUED)${chunkSuffix}`,
      detail: `Đang xếp hàng chờ Kaggle cấp phát GPU ${gpuShort} (chưa bắt đầu tính toán)…`,
      kernelSlug: cloudLive?.kernel_slug || null,
      kernelUrl: cloudLive?.kernel_url || null,
    };
  }
  if (effectivePhase === 'kaggle_running') {
    return {
      tone: 'running',
      badge: `Đang chạy thật trên Kaggle GPU (RUNNING)${chunkSuffix}`,
      detail: `Kaggle đã cấp GPU ${gpuShort} và đang chạy trực tiếp trên cloud (0% GPU máy cục bộ).`,
      kernelSlug: cloudLive?.kernel_slug || null,
      kernelUrl: cloudLive?.kernel_url || null,
    };
  }
  if (effectivePhase === 'kaggle_downloading' || effectivePhase === 'kaggle_collecting') {
    return {
      tone: 'downloading',
      badge: `Kaggle đã chạy xong · Đang tải kết quả${chunkSuffix}`,
      detail: 'Đang tải tệp kết quả từ Kaggle về máy chủ web…',
      kernelSlug: cloudLive?.kernel_slug || null,
      kernelUrl: cloudLive?.kernel_url || null,
    };
  }
  return null;
}

export function getActivityPhaseLabel(task) {
  if (!task) return 'Đang xử lý…';
  if (task.status === 'paused') return 'Đã tạm ngưng — dữ liệu đã lưu vẫn được giữ nguyên';
  if (task.status === 'queued') return 'Đang xếp hàng chờ worker…';
  const kaggleInfo = getKagglePhaseBadge(task.phase, task.cloud_live);
  if (kaggleInfo) return kaggleInfo.detail;
  const { completed } = getActivityProgress(task);
  if (task.kind === 'detect') {
    if (completed === 0) return 'Đang nạp mô hình và xử lý lô đầu…';
    return 'Đang kiểm tra các mẫu còn lại…';
  }
  if (task.kind === 'judge') {
    if (completed === 0) return 'Đang khởi động giám khảo chấm rubric 0–6…';
    return 'Đang chấm điểm theo rubric 0–6…';
  }
  if (task.phase === 'cloud_inference') return 'Đang suy luận trên GPU Cloud (Kaggle/Colab)…';
  if (task.phase === 'api_inference') return 'Đang suy luận qua Mô hình API…';
  if (task.phase === 'loading_model') return 'Đang nạp mô hình lên GPU…';
  return 'Đang chạy suy luận…';
}

export function getActivityTargetHref(task) {
  if (!task) return '#/monitor';
  if (task.route === 'detect') {
    const params = new URLSearchParams();
    if (task.run_id) params.set('run', task.run_id);
    const qs = params.toString();
    return `${qs ? `?${qs}` : ''}#/detect`;
  }
  const targetJobId = task.monitor_job_id || task.job_id || '';
  return targetJobId ? `#/monitor/${encodeURIComponent(targetJobId)}` : '#/monitor';
}

export function isViewingActivityTask(task, { currentView, currentParam, currentRunId } = {}) {
  if (!task) return false;
  if (task.route === 'detect') {
    return currentView === 'detect' && Boolean(task.run_id) && currentRunId === task.run_id;
  }
  return currentView === 'monitor'
    && (!task.monitor_job_id || currentParam === task.monitor_job_id || (!currentParam && currentRunId === task.run_id));
}

export function getActivityControlTargetId(taskOrKind, maybeId) {
  if (typeof taskOrKind === 'string') return maybeId;
  return taskOrKind?.kind === 'judge' ? taskOrKind.run_id : taskOrKind?.job_id;
}

export function getActivityStopUrl(kind, id) {
  return `/api/activity/${encodeURIComponent(kind)}/${encodeURIComponent(id)}/stop`;
}

export function getActivityResumeUrl(kind, id) {
  return `/api/activity/${encodeURIComponent(kind)}/${encodeURIComponent(id)}/resume`;
}

export async function requestStopTask(kind, id) {
  const response = await fetch(getActivityStopUrl(kind, id), { method: 'POST' });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const err = new Error(data.error ?? `Không thể ngưng tác vụ (HTTP ${response.status}).`);
    err.status = response.status;
    throw err;
  }
  notifyActivityChanged();
  return data;
}

export async function requestResumeTask(kind, id, { apiKey, cloudToken, kaggleUsername, kaggleKey } = {}) {
  const body = {
    ...(apiKey ? { api_key: apiKey } : {}),
    ...(cloudToken ? { cloud_token: cloudToken } : {}),
    ...(kaggleUsername ? { kaggle_username: kaggleUsername } : {}),
    ...(kaggleKey ? { kaggle_key: kaggleKey } : {}),
  };
  const response = await fetch(getActivityResumeUrl(kind, id), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const err = new Error(data.error ?? `Không thể tiếp tục tác vụ (HTTP ${response.status}).`);
    err.status = response.status;
    err.needsApiKey = Boolean(data.needs_api_key);
    throw err;
  }
  notifyActivityChanged();
  return data;
}
