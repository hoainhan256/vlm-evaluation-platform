import { UiIcon } from './UiIcon.jsx';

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
  currentView,
  currentParam,
  currentRunId,
  onResume,
}) {
  if (!tasks?.length) return null;

  return (
    <aside className="active-tasks-bar" aria-label="Tác vụ đang chạy trên hệ thống">
      {tasks.map((task) => {
        const total = Math.max(0, Number(task.total) || 0);
        const completed = Math.min(total, Math.max(0, Number(task.completed) || 0));
        const percent = total > 0 ? Math.round((completed / total) * 100) : 0;
        const viewingThis = task.route === 'detect'
          ? currentView === 'detect' && currentRunId === task.run_id
          : currentView === 'monitor' && (!task.monitor_job_id || currentParam === task.monitor_job_id || !currentParam);

        return (
          <div className="active-task-card" key={task.id} role="status">
            <div className="active-task-main">
              <div className="active-task-head">
                <span className="active-task-pill">
                  <span className="active-pulse-dot" aria-hidden="true" />
                  <UiIcon name={KIND_ICONS[task.kind] ?? 'activity'} size={16} />
                  {task.status === 'queued' ? 'Đang xếp hàng' : (KIND_LABELS[task.kind] ?? 'Đang chạy')}
                </span>
                <strong>{task.title}</strong>
              </div>
              <p className="active-task-sub">{task.subtitle}</p>
            </div>

            <div className="active-task-progress">
              <div className="active-task-counts">
                <span><strong>{completed}/{total}</strong> mẫu</span>
                <span>{percent}%</span>
              </div>
              <div
                className="active-task-meter"
                role="progressbar"
                aria-label={`Tiến độ ${task.title}`}
                aria-valuemin={0}
                aria-valuemax={total}
                aria-valuenow={completed}
              >
                <span style={{ width: `${Math.max(percent, completed === 0 ? 4 : percent)}%` }} />
              </div>
            </div>

            <div className="active-task-action">
              {viewingThis ? (
                <button
                  type="button"
                  className="secondary active-task-btn"
                  onClick={() => onResume(task, { scrollOnly: true })}
                >
                  Đang xem tiến độ
                </button>
              ) : (
                <button
                  type="button"
                  className="primary active-task-btn"
                  onClick={() => onResume(task)}
                >
                  Quay về giao diện đang chạy
                </button>
              )}
            </div>
          </div>
        );
      })}
    </aside>
  );
}
