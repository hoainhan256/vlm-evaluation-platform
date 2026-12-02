import { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import './styles.css';

async function getJson(path, signal) {
  const response = await fetch(path, { signal });
  if (!response.ok) throw new Error(`Không thể đọc kết quả (HTTP ${response.status}).`);
  return response.json();
}

const labels = { supported: 'Có bằng chứng hỗ trợ', contradicted: 'Mâu thuẫn với ảnh', uncertain: 'Chưa kết luận' };
const statusLabels = { queued: 'Đang chờ', running: 'Đang chạy', completed: 'Hoàn tất', failed: 'Thất bại' };

function formatMetric(metric) {
  const value = metric.value.toLocaleString('vi-VN', { maximumFractionDigits: 2 });
  if (metric.unit === 'ratio') return metric.value.toLocaleString('vi-VN', { style: 'percent', maximumFractionDigits: 2 });
  return metric.maximum ? `${value} / ${metric.maximum}` : value;
}

function Details({ sample }) {
  const visual = sample.image_ref;
  const renderImage = visual?.startsWith('/demo/');
  return (
    <article className="detail">
      <div className="detail-title"><kbd>{sample.sample_id}</kbd><span>{statusLabels[sample.status]}</span></div>
      <h2>{sample.question}</h2>
      <div className="sample-body">
        {renderImage ? <img src={visual} alt="Hình minh họa của mẫu" /> : <div className="image-placeholder">Ảnh chưa có bản xem trước</div>}
        <div>
          <h3>Câu trả lời mô hình</h3>
          <p>{sample.response ?? 'Chưa có đầu ra.'}</p>
          <h3>Tham chiếu</h3>
          <p>{sample.reference ?? 'Chưa có tham chiếu.'}</p>
          {sample.evaluation && (
            <>
              <h3>Kết quả chấm</h3>
              {typeof sample.evaluation.result.score === 'number'
                ? <p>{sample.evaluation.result.score}{sample.evaluation.result.maximum ? ` / ${sample.evaluation.result.maximum}` : ''}</p>
                : <pre>{JSON.stringify(sample.evaluation.result, null, 2)}</pre>}
            </>
          )}
        </div>
      </div>
      <h3>Phát hiện theo mẫu</h3>
      {sample.findings.length === 0 && <p>Chưa có kết quả kiểm tra.</p>}
      {sample.findings.map((finding, index) => (
        <section className="finding" key={`${finding.detector_id}-${index}`}>
          <span className={`badge ${finding.verdict}`}>{labels[finding.verdict]}</span>
          <p><strong>{finding.claim}</strong></p>
          <p>{finding.evidence}</p>
        </section>
      ))}
    </article>
  );
}

function App() {
  const [index, setIndex] = useState(null);
  const [runId, setRunId] = useState('');
  const [run, setRun] = useState(null);
  const [sampleId, setSampleId] = useState('');
  const [error, setError] = useState('');
  useEffect(() => {
    const request = new AbortController();
    getJson('/api/runs', request.signal).then(({ runs }) => {
      setIndex(runs);
      setRunId(runs[0]?.run_id ?? '');
    }).catch((err) => { if (!request.signal.aborted) setError(err.message); });
    return () => request.abort();
  }, []);
  useEffect(() => {
    if (!runId) return;
    const request = new AbortController();
    getJson(`/api/runs/${encodeURIComponent(runId)}`, request.signal).then((data) => {
      setRun(data);
      setSampleId(data.samples[0]?.sample_id ?? '');
    }).catch((err) => { if (!request.signal.aborted) setError(err.message); });
    return () => request.abort();
  }, [runId]);

  const sample = run?.samples.find((item) => item.sample_id === sampleId);
  return (
    <>
      <header><div className="masthead"><strong>VLM Evaluation Lab</strong><span>Benchmark &amp; phát hiện lỗi</span></div></header>
      <main>
        <section className="intro">
          <h1>Kết quả đánh giá mô hình</h1>
          <p>Xem điểm benchmark và đối chiếu từng câu trả lời với bằng chứng.</p>
        </section>
        {error && <p className="notice" role="alert">{error}</p>}
        {!error && (!index || (runId && !run)) && <p role="status">Đang tải kết quả…</p>}
        {index?.length === 0 && <p>Chưa có lượt chạy. Hãy nạp dữ liệu mẫu theo README.</p>}
        {index?.length > 0 && (
          <label className="run-select">Lượt chạy
            <select value={runId} onChange={(event) => { setError(''); setRun(null); setRunId(event.target.value); }}>
              {index.map((item) => <option key={item.run_id} value={item.run_id}>{item.run_id} · {item.model.label}</option>)}
            </select>
          </label>
        )}
        {run && (
          <>
            {run.source === 'synthetic_demo' && <p className="notice">Dữ liệu giả lập dùng để thử giao diện. Điểm và nhận xét bên dưới là ví dụ minh họa.</p>}
            <div className="metrics">
              <div><span>Số mẫu có đầu ra</span><strong>{run.progress.outputs} / {run.progress.requested}</strong></div>
              {(run.benchmark?.metrics ?? []).map((metric) => (
                <div key={metric.key}><span>{metric.label}</span><strong>{formatMetric(metric)}</strong></div>
              ))}
            </div>
            {run.benchmark && <p className="protocol">Giao thức: <code>{run.benchmark.protocol}</code> · {run.benchmark.evaluated_samples} mẫu được chấm</p>}
            <div className="workspace">
              <nav aria-label="Danh sách mẫu">
                <h2>Mẫu đánh giá</h2>
                {run.samples.map((item) => (
                  <button type="button" key={item.sample_id} onClick={() => setSampleId(item.sample_id)} aria-pressed={item.sample_id === sampleId}>
                    <strong>{item.sample_id}</strong><span>{item.question}</span>
                  </button>
                ))}
              </nav>
              {sample ? <Details sample={sample} /> : <p>Chưa có mẫu để hiển thị.</p>}
            </div>
          </>
        )}
      </main>
    </>
  );
}

createRoot(document.getElementById('root')).render(<App />);
