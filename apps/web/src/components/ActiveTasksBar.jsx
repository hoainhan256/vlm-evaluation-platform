import { UiIcon } from './UiIcon.jsx';
import {
  formatElapsed,
  getActivityPhaseLabel,
  getActivityProgress,
  getActivityTargetHref,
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

export function ActiveTasksBar({
  tasks,
  nowMs,
  currentView,
  currentParam,
  currentRunId,
  onResume,
}) {
  if (!tasks?.length) return null;

  return (
    <aside className="active-tasks-bar" aria-label="Tác vụ đang chạy trên hệ thống">
      {tasks.map((task) => {
        const { total, completed, percent, indeterminate } = getActivityProgress(task);
        const viewingThis = isViewingActivityTask(task, { currentView, currentParam, currentRunId });
        const elapsed = formatElapsed(task.started_at, nowMs);
        const phaseLabel = getActivityPhaseLabel(task);
        const href = getActivityTargetHref(task);
        const batchHint = task.kind === 'detect' && completed === 0 && task.status !== 'queued'
          ? 'Số mẫu cập nhật sau khi xong từng lô (8 mẫu/lô với MMHal).'
          : null;

        return (
          <a
            key={task.id}
            href={href}
            className={`active-task-card${viewingThis ? ' is-current' : ''}`}
            role="status"
            aria-live="polite"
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
                <strong>{task.title}</strong>
                {elapsed && (
                  <span className="active-task-elapsed" title="Thời gian đã chạy">
                    <UiIcon name="clock" size={16} />
                    {elapsed}
                  </span>
                )}
              </div>
              <p className="active-task-sub">{task.subtitle}</p>
              <p className="active-task-phase">
                <span>{phaseLabel}</span>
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

            <div className="active-task-action">
              <span className={`active-task-cta${viewingThis ? ' is-viewing' : ''}`}>
                {viewingThis ? 'Đang xem · Cuộn tới tiến độ' : 'Mở lượt đang chạy →'}
              </span>
            </div>
          </a>
        );
      })}
    </aside>
  );
}
