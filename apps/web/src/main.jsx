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
    window.location.hash = param ? `/${view}/${encodeURIComponent(param)}` : `/${view}`;
  }, []);
  return [route, go];
}

function useActiveTasks() {
  const [tasks, setTasks] = useState([]);
  useEffect(() => {
    if (backend.mode !== 'http') return undefined;
    let active = true;
    async function poll() {
      try {
        const res = await fetch('/api/activity', { cache: 'no-store' });
        if (!res.ok) return;
        const data = await res.json();
        if (active && Array.isArray(data.active)) setTasks(data.active);
      } catch {
        // Keep last state silently during brief dev restarts.
      }
    }
    poll();
    const timer = window.setInterval(poll, 3000);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, []);
  return tasks;
}

function App() {
  const [route, go] = useHashRoute();
  const activeTasks = useActiveTasks();
  const [currentRunId, setCurrentRunId] = useState('');
  const [detectFocus, setDetectFocus] = useState(null);

  const resumeTask = useCallback((task, { scrollOnly = false } = {}) => {
    if (!task) return;
    if (task.route === 'detect') {
      if (!scrollOnly) {
        const url = new URL(window.location.href);
        url.searchParams.set('run', task.run_id);
        url.searchParams.delete('case');
        url.searchParams.delete('filter');
        url.hash = '#/detect';
        window.history.replaceState(null, '', url);
        setDetectFocus({ runId: task.run_id, backend: task.backend ?? null, token: Date.now() });
        if (route.view !== 'detect') go('detect');
      }
      window.requestAnimationFrame(() => {
        document.getElementById('detect-controls-heading')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      });
      return;
    }
    const targetJobId = task.monitor_job_id || task.job_id || '';
    if (!scrollOnly) go('monitor', targetJobId);
    window.requestAnimationFrame(() => {
      const targetEl = task.kind === 'judge'
        ? document.getElementById('mmhal-judging-heading')
        : document.querySelector('.job-detail');
      targetEl?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  }, [go, route.view]);

  const activeByRoute = new Set(activeTasks.map((task) => task.route));
  const primaryTask = activeTasks[0] ?? null;

  return (
    <div className={`app-shell app-shell-${route.view}${activeTasks.length ? ' has-active-tasks' : ''}`}>
      <header>
        <div className="masthead">
          <strong><UiIcon name="brain" size={20} className="brand-icon" />VLM Evaluation Lab</strong>
          <nav className="main-tabs" aria-label="Chức năng chính">
            {VIEWS.map((item) => (
              <a key={item.id} href={`#/${item.id}`} aria-current={route.view === item.id ? 'page' : undefined}>
                <UiIcon name={item.icon} size={18} />
                <span>{item.label}</span>
                {activeByRoute.has(item.id) && <span className="nav-live-dot" title="Đang có tác vụ chạy" aria-label="Đang chạy" />}
              </a>
            ))}
          </nav>
          {primaryTask && (
            <button
              type="button"
              className="sidebar-active-card"
              onClick={() => resumeTask(primaryTask)}
            >
              <span className="sidebar-active-top">
                <span className="active-pulse-dot" aria-hidden="true" />
                <span>Hệ thống đang chạy ({activeTasks.length})</span>
              </span>
              <strong className="sidebar-active-title">{primaryTask.title}</strong>
              <span className="sidebar-active-meta">
                {primaryTask.completed}/{primaryTask.total} mẫu · Bấm để quay về
              </span>
            </button>
          )}
        </div>
      </header>
      {activeTasks.length > 0 && (
        <div className="app-active-rail">
          <ActiveTasksBar
            tasks={activeTasks}
            currentView={route.view}
            currentParam={route.param}
            currentRunId={currentRunId}
            onResume={resumeTask}
          />
        </div>
      )}
      {route.view === 'results' && (
        <ResultsView onActiveRunChange={setCurrentRunId} />
      )}
      {route.view === 'detect' && (
        <ResultsView
          detectMode
          focusTarget={detectFocus}
          activeTasks={activeTasks}
          onActiveRunChange={setCurrentRunId}
        />
      )}
      {route.view === 'create' && <CreateBenchmarkView backend={backend} onCreated={(job) => go('monitor', job.job_id)} />}
      {route.view === 'monitor' && <MonitorView backend={backend} jobId={route.param} onSelect={(id) => go('monitor', id)} />}
      {route.view === 'detector-evaluation' && <DetectorEvaluation />}
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);
