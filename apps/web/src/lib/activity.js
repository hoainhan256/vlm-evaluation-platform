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
