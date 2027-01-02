import { useCallback, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { App as ResultsView } from './App';
import './benchmark/benchmark.css';
import './styles.css';
import { CreateBenchmarkView } from './benchmark/CreateBenchmarkView.jsx';
import { MonitorView } from './benchmark/MonitorView.jsx';
import { createBackend } from './benchmark/client.js';
import { DetectorEvaluation } from './components/DetectorEvaluation.jsx';
import { ActiveTasksBar } from './components/ActiveTasksBar.jsx';
import { UiIcon } from './components/UiIcon.jsx';
import {
  ACTIVITY_REFRESH_EVENT,
  estimateTaskEta,
  formatElapsed,
  getActivityControlTargetId,
  getActivityProgress,
  getActivityTargetHref,
  requestResumeTask,
  requestStopTask,
} from './lib/activity.js';

const BASE_TITLE = 'VLM Evaluation Lab';
const backend = createBackend();
const VIEWS = [
  { id: 'results', label: 'Kết quả', icon: 'chart' },
  { id: 'create', label: 'Tạo benchmark', icon: 'plusCircle' },
  { id: 'monitor', label: 'Theo dõi', icon: 'activity' },
  { id: 'detect', label: 'Detect ảo giác', icon: 'scanEye' },
  { id: 'detector-evaluation', label: 'Kiểm thử detector', icon: 'shield' },
];

function readRoute() {
  const [view = '', param = ''] = window.location.hash.replace(/^#\/?/, '').split('/');
  return { view: VIEWS.some((item) => item.id === view) ? view : 'results', param: decodeURIComponent(param) };
}

function useHashRoute() {
  const [route, setRoute] = useState(readRoute);
  useEffect(() => {
    const update = () => setRoute(readRoute());
    window.addEventListener('hashchange', update);
    return () => window.removeEventListener('hashchange', update);
  }, []);
  const go = useCallback((view, param = '') => {
    const nextHash = param ? `#/${view}/${encodeURIComponent(param)}` : `#/${view}`;
    if (window.location.hash !== nextHash) {
      window.location.hash = nextHash.slice(1);
    }
    setRoute({ view, param });
  }, []);
  return [route, go];
}

function useActivityFeed() {
  const [feed, setFeed] = useState({ active: [], paused: [] });
  useEffect(() => {
    if (backend.mode !== 'http') return undefined;
    let mounted = true;
    async function poll() {
      try {
        const res = await fetch('/api/activity', { cache: 'no-store' });
        if (!res.ok) return;
        const data = await res.json();
        if (!mounted) return;
        setFeed({
          active: Array.isArray(data.active) ? data.active : [],
          paused: Array.isArray(data.paused) ? data.paused : [],
        });
      } catch {
        // Keep last state silently during brief dev restarts.
      }
    }
    const onRefresh = () => { poll(); };
    poll();
    const timer = window.setInterval(poll, 3000);
    window.addEventListener(ACTIVITY_REFRESH_EVENT, onRefresh);
    return () => {
      mounted = false;
      window.clearInterval(timer);
      window.removeEventListener(ACTIVITY_REFRESH_EVENT, onRefresh);
    };
  }, []);
  return feed;
}

function useNowTick(enabled) {
  const [nowMs, setNowMs] = useState(() => Date.now());
  useEffect(() => {
    if (!enabled) return undefined;
    setNowMs(Date.now());
    const timer = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [enabled]);
  return nowMs;
}

function App() {
  const [route, go] = useHashRoute();
  const { active: activeTasks, paused: rawPausedTasks } = useActivityFeed();
  const [dismissedKeys, setDismissedKeys] = useState(() => new Set());
  const [busyTaskId, setBusyTaskId] = useState('');
  const [activityError, setActivityError] = useState('');
  const nowMs = useNowTick(activeTasks.length > 0);
  const [currentRunId, setCurrentRunId] = useState('');
  const [detectFocus, setDetectFocus] = useState(null);

  const pausedTasks = rawPausedTasks.filter(
    (task) => !dismissedKeys.has(`${task.id}:${task.updated_at || ''}`),
  );

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'auto' });
  }, [route.view]);

  useEffect(() => {
    if (activeTasks.length > 0) {
      const primary = activeTasks[0];
      const { completed, total } = getActivityProgress(primary);
      document.title = `(${activeTasks.length} đang chạy · ${completed}/${total}) ${BASE_TITLE}`;
      return;
    }
    if (pausedTasks.length > 0) {
      document.title = `(${pausedTasks.length} tạm ngưng) ${BASE_TITLE}`;
      return;
    }
    document.title = BASE_TITLE;
  }, [activeTasks, pausedTasks]);

  const openRunInDetect = useCallback((targetRunId, backendName = null) => {
    if (!targetRunId) return;
    const url = new URL(window.location.href);
    url.searchParams.set('run', targetRunId);
    url.searchParams.delete('case');
    url.searchParams.delete('filter');
    window.history.replaceState(null, '', url);
    setDetectFocus({ runId: targetRunId, backend: backendName, token: Date.now() });
    go('detect');
    window.setTimeout(() => {
      document.getElementById('detect-controls-heading')?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 140);
  }, [go]);

  const resumeTask = useCallback((task, { scrollOnly = false } = {}) => {
    if (!task) return;
    if (task.route === 'detect') {
      if (!scrollOnly) {
        openRunInDetect(task.run_id, task.backend ?? null);
        return;
      }
      window.setTimeout(() => {
        document.getElementById('detect-controls-heading')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }, 100);
      return;
    }
    const targetJobId = task.monitor_job_id || task.job_id || '';
    if (!scrollOnly) go('monitor', targetJobId);
    window.setTimeout(() => {
      const targetEl = task.kind === 'judge'
        ? document.getElementById('mmhal-judging-heading')
        : document.querySelector('.job-detail');
      targetEl?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }, 100);
  }, [go, openRunInDetect]);

  const handleStopTask = useCallback(async (task) => {
    setBusyTaskId(task.id);
    setActivityError('');
    try {
      await requestStopTask(task.kind, getActivityControlTargetId(task));
    } catch (err) {
      setActivityError(err.message);
    } finally {
      setBusyTaskId('');
    }
  }, []);

  const handleResumeTask = useCallback(async (task) => {
    if (task.needs_api_key) {
      setActivityError('Cần nhập lại API key trên trang lượt chạy để tiếp tục.');
      resumeTask(task);
      return;
    }
    setBusyTaskId(task.id);
    setActivityError('');
    try {
      await requestResumeTask(task.kind, getActivityControlTargetId(task));
      setDismissedKeys((prev) => {
        const next = new Set(prev);
        next.delete(`${task.id}:${task.updated_at || ''}`);
        return next;
      });
    } catch (err) {
      setActivityError(err.message);
      if (err.needsApiKey) resumeTask(task);
    } finally {
      setBusyTaskId('');
    }
  }, [resumeTask]);

  const handleDismissPaused = useCallback((task) => {
    setDismissedKeys((prev) => {
      const next = new Set(prev);
      next.add(`${task.id}:${task.updated_at || ''}`);
      return next;
    });
  }, []);

  const activeByRoute = new Set(activeTasks.map((task) => task.route));
  const pausedByRoute = new Set(pausedTasks.map((task) => task.route));
  const primaryTask = activeTasks[0] ?? pausedTasks[0] ?? null;
  const primaryIsPaused = primaryTask?.status === 'paused';
  const primaryElapsed = primaryTask && !primaryIsPaused ? formatElapsed(primaryTask.started_at, nowMs) : '';
  const primaryEta = primaryTask && !primaryIsPaused
    ? estimateTaskEta({
      taskKey: primaryTask.id,
      completed: primaryTask.completed,
      total: primaryTask.total,
      startedAt: primaryTask.started_at,
      nowMs,
      phase: primaryTask.phase,
      status: primaryTask.status,
      cloudLive: primaryTask.cloud_live,
    })
    : null;
  const primaryHref = primaryTask ? getActivityTargetHref(primaryTask) : '#';
  const showRail = activeTasks.length > 0 || pausedTasks.length > 0 || Boolean(activityError);

  return (
    <div className={`app-shell app-shell-${route.view}${showRail ? ' has-active-tasks' : ''}`}>
      <header>
        <div className="masthead">
          <strong><UiIcon name="brain" size={20} className="brand-icon" />VLM Evaluation Lab</strong>
          <nav className="main-tabs" aria-label="Chức năng chính">
            {VIEWS.map((item) => (
              <a key={item.id} href={`#/${item.id}`} aria-current={route.view === item.id ? 'page' : undefined}>
                <UiIcon name={item.icon} size={18} />
                <span>{item.label}</span>
                {activeByRoute.has(item.id) ? (
                  <span className="nav-live-spinner" title="Đang có lượt chạy hoạt động" aria-label="Đang chạy" />
                ) : pausedByRoute.has(item.id) ? (
                  <span className="nav-paused-dot" title="Có lượt đang tạm ngưng" aria-label="Tạm ngưng" />
                ) : null}
              </a>
            ))}
          </nav>
          {primaryTask && (
            <a
              href={primaryHref}
              className={`sidebar-active-card${primaryIsPaused ? ' is-paused' : ''}`}
              onClick={(event) => {
                if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
                event.preventDefault();
                resumeTask(primaryTask);
              }}
            >
              <span className="sidebar-active-top">
                {primaryIsPaused ? (
                  <UiIcon name="clock" size={16} />
                ) : (
                  <span className="activity-spinner is-sm" aria-hidden="true" />
                )}
                <span>{primaryIsPaused ? `Tạm ngưng (${pausedTasks.length})` : `Đang chạy (${activeTasks.length})`}</span>
              </span>
              <strong className="sidebar-active-title">{primaryTask.title}</strong>
              <span className="sidebar-active-meta">
                {primaryTask.completed}/{primaryTask.total} mẫu
                {primaryElapsed ? ` · ${primaryElapsed}` : ''}
                {primaryEta?.state === 'ready' ? ` · ${primaryEta.short}` : ''}
              </span>
              <span className="sidebar-active-cta">
                {primaryIsPaused ? 'Mở để tiếp tục →' : 'Mở trang lượt đang chạy →'}
              </span>
            </a>
          )}
        </div>
      </header>
      {showRail && (
        <div className="app-active-rail">
          <ActiveTasksBar
            tasks={activeTasks}
            pausedTasks={pausedTasks}
            nowMs={nowMs}
            busyTaskId={busyTaskId}
            errorMessage={activityError}
            currentView={route.view}
            currentParam={route.param}
            currentRunId={currentRunId}
            onResume={resumeTask}
            onStopTask={handleStopTask}
            onResumeTask={handleResumeTask}
            onDismissPaused={handleDismissPaused}
            onClearError={() => setActivityError('')}
          />
        </div>
      )}
      {route.view === 'results' && (
        <ResultsView
          onActiveRunChange={setCurrentRunId}
          onOpenDetect={openRunInDetect}
        />
      )}
      {route.view === 'detect' && (
        <ResultsView
          detectMode
          focusTarget={detectFocus}
          activeTasks={activeTasks}
          onActiveRunChange={setCurrentRunId}
          onOpenDetect={openRunInDetect}
        />
      )}
      {route.view === 'create' && <CreateBenchmarkView backend={backend} onCreated={(job) => go('monitor', job.job_id)} />}
      {route.view === 'monitor' && (
        <MonitorView
          backend={backend}
          jobId={route.param}
          onSelect={(id) => go('monitor', id)}
          onOpenDetect={openRunInDetect}
        />
      )}
      {route.view === 'detector-evaluation' && <DetectorEvaluation />}
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);
