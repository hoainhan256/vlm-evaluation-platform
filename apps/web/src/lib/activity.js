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
  const indeterminate = total === 0 || completed === 0;
  return { total, completed, percent, indeterminate };
}

export function getActivityPhaseLabel(task) {
  if (!task) return 'Đang xử lý…';
  if (task.status === 'queued') return 'Đang xếp hàng chờ worker…';
  const { completed } = getActivityProgress(task);
  if (task.kind === 'detect') {
    if (completed === 0) return 'Đang nạp mô hình và xử lý lô đầu…';
    return 'Đang kiểm tra các mẫu còn lại…';
  }
  if (task.kind === 'judge') {
    if (completed === 0) return 'Đang khởi động giám khảo chấm rubric 0–6…';
    return 'Đang chấm điểm theo rubric 0–6…';
  }
  if (task.phase === 'kaggle_queued') return 'Đang chờ GPU Kaggle…';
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
