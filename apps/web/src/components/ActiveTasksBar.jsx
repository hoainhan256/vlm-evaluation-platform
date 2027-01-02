import { UiIcon } from './UiIcon.jsx';
import {
  estimateTaskEta,
  formatElapsed,
  getActivityPhaseLabel,
  getActivityProgress,
  getActivityTargetHref,
  getKagglePhaseBadge,
  isViewingActivityTask,
} from '../lib/activity.js';

const KIND_ICONS = {
  detect: 'scanEye',
  infer: 'activity',
  judge: 'gauge',
};

const KIND_LABELS = {
  detect: 'Đang chạy Detect',
  infer: 'Đang chạy Benchmark',
  judge: 'Đang chấm điểm B06',
};

const PAUSED_LABELS = {
  detect: 'Đã tạm ngưng Detect',
  infer: 'Đã tạm ngưng Benchmark',
  judge: 'Đã tạm ngưng chấm B06',
};

export function ActiveTasksBar({
  tasks,
  pausedTasks = [],
  nowMs,
  busyTaskId = '',
  errorMessage = '',
  currentView,
  currentParam,
  currentRunId,
  onResume,
  onStopTask,
  onResumeTask,
  onDismissPaused,
  onClearError,
}) {
  if (!tasks?.length && !pausedTasks?.length && !errorMessage) return null;

  return (
    <aside className="active-tasks-bar" aria-label="Tác vụ đang chạy và tạm ngưng trên hệ thống">
      {errorMessage && (
        <div className="notice error activity-error-banner" role="alert">
          <span>{errorMessage}</span>
          {onClearError && (
            <button type="button" className="secondary active-task-mini-btn" onClick={onClearError}>
              Đóng
            </button>
          )}
        </div>
      )}

      {(tasks ?? []).map((task) => {
        const { total, completed, percent, indeterminate } = getActivityProgress(task);
        const viewingThis = isViewingActivityTask(task, { currentView, currentParam, currentRunId });
        const elapsed = formatElapsed(task.started_at, nowMs);
        const eta = estimateTaskEta({
          taskKey: task.id,
          completed,
          total,
          startedAt: task.started_at,
          nowMs,
          phase: task.phase,
          status: task.status,
          cloudLive: task.cloud_live,
        });
        const kaggleInfo = getKagglePhaseBadge(task.phase, task.cloud_live);
        const phaseLabel = getActivityPhaseLabel(task);
        const href = getActivityTargetHref(task);
        const stopping = busyTaskId === task.id;
        const batchHint = !kaggleInfo && task.kind === 'detect' && completed === 0 && task.status !== 'queued'
          ? 'Số mẫu cập nhật sau mỗi lô 4 mẫu với MMHal.'
          : null;

        return (
          <div className={`active-task-card${viewingThis ? ' is-current' : ''}`} key={task.id} role="status" aria-live="polite">
            <a
              href={href}
              className="active-task-link"
              onClick={(event) => {
                if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
                event.preventDefault();
                onResume(task, { scrollOnly: viewingThis });
              }}
            >
              <div className="active-task-main">
                <div className="active-task-head">
                  <span className="active-task-pill">
                    <span className="activity-spinner" aria-hidden="true" />
                    <UiIcon name={KIND_ICONS[task.kind] ?? 'activity'} size={16} />
                    {task.status === 'queued' ? 'Đang xếp hàng' : (KIND_LABELS[task.kind] ?? 'Đang chạy')}
                  </span>
                  {kaggleInfo && (
                    <span className={`kaggle-live-pill is-${kaggleInfo.tone} is-dark`}>
                      <span className="kaggle-live-dot" aria-hidden="true" />
                      {kaggleInfo.badge}
                    </span>
                  )}
                  <strong>{task.title}</strong>
                  {elapsed && (
                    <span className="active-task-elapsed" title="Thời gian đã chạy">
                      <UiIcon name="clock" size={16} />
                      {elapsed}
                    </span>
                  )}
                  {eta && (
                    <span
                      className={`active-task-eta is-${eta.state}`}
                      title={eta.detail}
                    >
                      {eta.short}
                      {eta.state === 'ready' && eta.finishAtText ? ` (xong ~${eta.finishAtText})` : ''}
                    </span>
                  )}
                </div>
                <p className="active-task-sub">{task.subtitle}</p>
                <p className="active-task-phase">
                  <span>{phaseLabel}</span>
                  {eta?.state === 'ready' && eta.speedText && (
                    <span className="active-task-batch-hint"> · Tốc độ {eta.speedText}</span>
                  )}
                  {batchHint && <span className="active-task-batch-hint"> · {batchHint}</span>}
                </p>
              </div>

              <div className="active-task-progress">
                <div className="active-task-counts">
                  <span><strong>{completed}/{total}</strong> mẫu</span>
                  <span>{indeterminate ? 'Đang chạy…' : `${percent}%`}</span>
                </div>
                <div
                  className={`active-task-meter${indeterminate ? ' is-indeterminate' : ' is-active'}`}
                  role="progressbar"
                  aria-label={`Tiến độ ${task.title}`}
                  aria-valuemin={0}
                  aria-valuemax={total}
                  aria-valuenow={indeterminate ? undefined : completed}
                >
                  <span style={indeterminate ? undefined : { width: `${Math.max(percent, 3)}%` }} />
                </div>
              </div>
            </a>

            <div className="active-task-actions">
              {kaggleInfo?.kernelUrl && (
                <a
                  href={kaggleInfo.kernelUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="kaggle-kernel-link is-dark"
                >
                  <UiIcon name="externalLink" size={16} />Xem Kaggle
                </a>
              )}
              {task.can_stop !== false && onStopTask && (
                <button
                  type="button"
                  className="active-task-stop"
                  disabled={stopping}
                  onClick={() => onStopTask(task)}
                >
                  {stopping ? 'Đang ngưng…' : 'Ngưng'}
                </button>
              )}
              <a
                href={href}
                className={`active-task-cta${viewingThis ? ' is-viewing' : ''}`}
                onClick={(event) => {
                  if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
                  event.preventDefault();
                  onResume(task, { scrollOnly: viewingThis });
                }}
              >
                {viewingThis ? 'Đang xem' : 'Mở trang →'}
              </a>
            </div>
          </div>
        );
      })}

      {(pausedTasks ?? []).map((task) => {
        const { total, completed, percent } = getActivityProgress(task);
        const href = getActivityTargetHref(task);
        const resuming = busyTaskId === task.id;
        return (
          <div className="active-task-card is-paused" key={`paused-${task.id}-${task.updated_at || ''}`} role="status">
            <a
              href={href}
              className="active-task-link"
              onClick={(event) => {
                if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
                event.preventDefault();
                onResume(task);
              }}
            >
              <div className="active-task-main">
                <div className="active-task-head">
                  <span className="active-task-pill is-paused">
                    <UiIcon name="clock" size={16} />
                    {PAUSED_LABELS[task.kind] ?? 'Đã tạm ngưng'}
                  </span>
                  <strong>{task.title}</strong>
                </div>
                <p className="active-task-sub">{task.subtitle}</p>
                <p className="active-task-phase is-paused">
                  {task.needs_api_key
                    ? 'Cần nhập lại API key trên trang lượt chạy để tiếp tục.'
                    : 'Dữ liệu đã lưu vẫn còn nguyên. Bấm Tiếp tục để chạy nốt.'}
                </p>
              </div>

              <div className="active-task-progress">
                <div className="active-task-counts">
                  <span><strong>{completed}/{total}</strong> mẫu</span>
                  <span>{percent}%</span>
                </div>
                <div
                  className="active-task-meter is-paused"
                  role="progressbar"
                  aria-label={`Tiến độ tạm ngưng ${task.title}`}
                  aria-valuemin={0}
                  aria-valuemax={total}
                  aria-valuenow={completed}
                >
                  <span style={{ width: `${Math.max(percent, completed > 0 ? 3 : 0)}%` }} />
                </div>
              </div>
            </a>

            <div className="active-task-actions">
              {task.can_resume !== false && onResumeTask && (
                <button
                  type="button"
                  className="active-task-resume"
                  disabled={resuming}
                  onClick={() => onResumeTask(task)}
                >
                  {resuming ? 'Đang nối lại…' : (task.needs_api_key ? 'Nhập key & tiếp tục' : 'Tiếp tục')}
                </button>
              )}
              {onDismissPaused && (
                <button
                  type="button"
                  className="active-task-dismiss"
                  aria-label={`Ẩn thông báo tạm ngưng ${task.title}`}
                  onClick={() => onDismissPaused(task)}
                >
                  Ẩn
                </button>
              )}
            </div>
          </div>
        );
      })}
    </aside>
  );
}
