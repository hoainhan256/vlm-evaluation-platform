import { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { App as ResultsView } from './App';
import './benchmark/benchmark.css';
import './styles.css';
import { CreateBenchmarkView } from './benchmark/CreateBenchmarkView.jsx';
import { MonitorView } from './benchmark/MonitorView.jsx';
import { createBackend } from './benchmark/client.js';
import { DetectorEvaluation } from './components/DetectorEvaluation.jsx';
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
  const go = (view, param = '') => { window.location.hash = param ? `/${view}/${encodeURIComponent(param)}` : `/${view}`; };
  return [route, go];
}

function App() {
  const [route, go] = useHashRoute();
  return (
    <div className={`app-shell app-shell-${route.view}`}>
      <header>
        <div className="masthead">
          <strong><UiIcon name="brain" size={20} className="brand-icon" />VLM Evaluation Lab</strong>
          <nav className="main-tabs" aria-label="Chức năng chính">
            {VIEWS.map((item) => (
              <a key={item.id} href={`#/${item.id}`} aria-current={route.view === item.id ? 'page' : undefined}>
                <UiIcon name={item.icon} size={18} />
                <span>{item.label}</span>
              </a>
            ))}
          </nav>
        </div>
      </header>
      {route.view === 'results' && <ResultsView />}
      {route.view === 'detect' && <ResultsView detectMode />}
      {route.view === 'create' && <CreateBenchmarkView backend={backend} onCreated={(job) => go('monitor', job.job_id)} />}
      {route.view === 'monitor' && <MonitorView backend={backend} jobId={route.param} onSelect={(id) => go('monitor', id)} />}
      {route.view === 'detector-evaluation' && <DetectorEvaluation />}
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);
