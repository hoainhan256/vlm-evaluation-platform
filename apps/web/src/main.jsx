import { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { App as ResultsView } from './App';
import './styles.css';
import './benchmark/benchmark.css';
import { CreateBenchmarkView } from './benchmark/CreateBenchmarkView.jsx';
import { MonitorView } from './benchmark/MonitorView.jsx';
import { createBackend } from './benchmark/client.js';
import { DetectorEvaluation } from './components/DetectorEvaluation.jsx';

const backend = createBackend();
const VIEWS = [
  { id: 'results', label: 'Kết quả' },
  { id: 'create', label: 'Tạo benchmark' },
  { id: 'monitor', label: 'Theo dõi' },
  { id: 'detect', label: 'Detect ảo giác' },
  { id: 'detector-evaluation', label: 'Kiểm thử detector' },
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
    <>
      <header>
        <div className="masthead">
          <strong>VLM Evaluation Lab</strong>
          <nav className="main-tabs" aria-label="Chức năng chính">
            {VIEWS.map((item) => (
              <a key={item.id} href={`#/${item.id}`} aria-current={route.view === item.id ? 'page' : undefined}>{item.label}</a>
            ))}
          </nav>
        </div>
      </header>
      {route.view === 'results' && <ResultsView />}
      {route.view === 'detect' && <ResultsView detectMode />}
      {route.view === 'create' && <CreateBenchmarkView backend={backend} onCreated={(job) => go('monitor', job.job_id)} />}
      {route.view === 'monitor' && <MonitorView backend={backend} jobId={route.param} onSelect={(id) => go('monitor', id)} />}
      {route.view === 'detector-evaluation' && <DetectorEvaluation />}
    </>
  );
}

createRoot(document.getElementById('root')).render(<App />);
