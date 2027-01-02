import { useEffect, useMemo, useState } from 'react';
import { BackendNotice } from './BackendNotice.jsx';
import { MMHalJudging } from './MMHalJudging.jsx';
import { formatDateTime, formatDuration, formatMetric, toMs } from './format.js';
import { PHASE_LABELS, STATUS_LABELS, bucketStatuses, buildRetryPayload, isActive, summarizeProgress } from './jobs.js';
import { describeSelection } from './selection.js';
import { usePolling } from './usePolling.js';
import { UiIcon } from '../components/UiIcon.jsx';
import { estimateTaskEta, formatElapsed, requestResumeTask, requestStopTask } from '../lib/activity.js';

const FAST_MS = 1000;
const IDLE_MS = 5000;
const PAGE_SIZE = 50;

function formatExecutionLabel(execution, phase = '') {
  const exec = String(execution || '').toLowerCase();
  if (exec === 'colab') return 'Google Colab (GPU Cloud)';
  if (exec === 'kaggle_api') return 'Kaggle 1-Click (GPU Cloud)';
  if (exec === 'kaggle_live') return 'Kaggle Live GPU (Tunnel)';
  if (exec === 'kaggle') return 'Kaggle (GPU Cloud)';
  if (exec === 'cloud') return 'GPU Cloud (Colab / Kaggle)';
  if (exec === 'api') return 'Mô hình API';
  if (phase === 'cloud_inference') return 'GPU Cloud (Colab / Kaggle)';
  if (phase === 'api_inference') return 'Mô hình API';
  return 'GPU cục bộ (Local)';
}

function formatExecutionBadge(execution, phase = '') {
  const exec = String(execution || '').toLowerCase();
  if (exec === 'colab') return 'Benchmark · Colab';
  if (exec === 'kaggle' || exec === 'kaggle_api' || exec === 'kaggle_live') return 'Benchmark · Kaggle';
  if (exec === 'cloud' || phase === 'cloud_inference') return 'Benchmark · Cloud';
  if (exec === 'api' || phase === 'api_inference') return 'Benchmark · API';
  return 'Benchmark · Cục bộ';
}

function StatusBadge({ status, phase }) {
  const iconName = status === 'completed' ? 'check' : status === 'failed' ? 'xCircle' : status === 'running' ? 'activity' : 'clock';
  if (status === 'running' && phase === 'kaggle_queued') {
    return <span className="status status-queued"><UiIcon name="clock" size={16} />Chờ GPU Kaggle</span>;
  }
  return <span className={`status status-${status}`}><UiIcon name={iconName} size={16} />{STATUS_LABELS[status] ?? status}</span>;
}

function Meter({ progress, label }) {
  const { requested, outputs, failed, finished } = summarizeProgress(progress);
  const width = (value) => `${requested ? (value / requested) * 100 : 0}%`;
  return (
    <div className="meter" role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={requested} aria-valuenow={finished}>
      <span className="meter-ok" style={{ width: width(outputs) }} />
      <span className="meter-fail" style={{ width: width(failed) }} />
    </div>
  );
}

function JobList({ jobs, selectedId, onSelect, nowMs }) {
  return (
    <section className="job-list" aria-label="Danh sách job">
      <h2>Job</h2>
      {jobs.map((job) => {
        const { requested, outputs, failed, finished } = summarizeProgress(job.progress);
        const eta = isActive(job.status)
          ? estimateTaskEta({
            taskKey: job.job_id,
            completed: finished,
            total: requested,
            startedAt: job.started_at ?? job.created_at,
            nowMs,
            phase: job.phase,
            status: job.status,
          })
          : null;
        return (
          <button type="button" key={job.job_id} aria-pressed={job.job_id === selectedId} onClick={() => onSelect(job.job_id)}>
            <span className="job-line">
              <strong>{job.job_id}</strong>
              <StatusBadge status={job.status} phase={job.phase} />
            </span>
            <span className="job-model">{job.model.label}</span>
            <span className="job-meta-row">
              <span className="job-dataset">{job.dataset.label}, {requested.toLocaleString('vi-VN')} mẫu</span>
              <span className="arch-badge is-compact is-legacy">
                {formatExecutionBadge(job.execution, job.phase)}
              </span>
            </span>
            <Meter progress={job.progress} label={`Tiến độ ${job.job_id}`} />
            <span className="job-counts">
              {outputs} có đầu ra{failed > 0 ? `, ${failed} lỗi` : ''}
              {eta && <span className={`job-eta-chip is-${eta.state}`}> · {eta.short}</span>}
            </span>
          </button>
        );
      })}
    </section>
  );
}

function SampleStrip({ samples }) {
  const cells = useMemo(() => bucketStatuses(samples.map((sample) => sample.status)), [samples]);
  const count = (status) => samples.filter((sample) => sample.status === status).length;
  const summary = `${count('completed')} hoàn tất, ${count('running')} đang chạy, ${count('queued')} đang chờ, ${count('failed')} lỗi`;
  return (
    <div className="strip-wrap">
      <div className="strip" role="img" aria-label={`Trạng thái từng mẫu: ${summary}`}>
        {cells.map((cell) => (
          <span
            key={cell.from}
            className={`cell cell-${cell.status}`}
            title={cell.count === 1 ? `Mẫu ${cell.from}: ${STATUS_LABELS[cell.status]}` : `Mẫu ${cell.from}–${cell.to}: ${STATUS_LABELS[cell.status]}`}
          />
        ))}
      </div>
      <ul className="legend" aria-hidden="true">
        {['completed', 'running', 'queued', 'failed'].map((status) => (
          <li key={status}><span className={`cell cell-${status}`} />{STATUS_LABELS[status]}</li>
        ))}
      </ul>
    </div>
  );
}

function Tiles({ counts }) {
  const items = [
    [STATUS_LABELS.completed, counts.completed, 'completed'],
    [STATUS_LABELS.running, counts.running, 'running'],
    [STATUS_LABELS.queued, counts.queued, 'queued'],
    [STATUS_LABELS.failed, counts.failed, 'failed'],
  ];
  return (
    <dl className="tiles">
      {items.map(([label, value, tone]) => (
        <div key={label} className={`tile tile-${tone}`}><dt>{label}</dt><dd>{value.toLocaleString('vi-VN')}</dd></div>
      ))}
    </dl>
  );
}

const FILTERS = [
  ['all', 'Tất cả'],
  ['completed', 'Hoàn tất'],
  ['failed', 'Lỗi'],
  ['pending', 'Đang chạy hoặc chờ'],
  ['below-threshold', 'Điểm MMHal dưới 3'],
  ['incorrect-answer', 'Trả lời sai đáp án'],
  ['wrong-format', 'Sai định dạng đầu ra'],
];

function SampleTable({ samples }) {
  const [filter, setFilter] = useState('all');
  const [limit, setLimit] = useState(PAGE_SIZE);
  const hasMMHalScores = samples.some((sample) => sample.evaluation?.result?.maximum === 6);
  const binaryFormatError = (sample) => sample.evaluation?.result?.error_type === 'format_violation'
    || (sample.evaluation?.protocol === 'hub-yes-no-v1' && sample.evaluation.result.prediction === null);
  const hasBinaryScores = samples.some((sample) => Object.hasOwn(sample.evaluation?.result ?? {}, 'is_correct'));
  const rows = samples.filter((sample) => {
    if (filter === 'all') return true;
    if (filter === 'pending') return sample.status === 'running' || sample.status === 'queued';
    if (filter === 'below-threshold') return sample.evaluation?.result?.below_threshold === true;
    if (filter === 'incorrect-answer') return sample.evaluation?.result?.is_correct === false && !binaryFormatError(sample);
    if (filter === 'wrong-format') return binaryFormatError(sample);
    return sample.status === filter;
  });
  return (
    <div className="sample-table">
      <div className="table-head">
        <h3>Mẫu của lượt chạy</h3>
        <label>Lọc theo trạng thái
          <select value={filter} onChange={(event) => { setFilter(event.target.value); setLimit(PAGE_SIZE); }}>
            {FILTERS.filter(([value]) => (hasMMHalScores || value !== 'below-threshold')
                && (hasBinaryScores || !['incorrect-answer', 'wrong-format'].includes(value)))
              .map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select>
        </label>
      </div>
      {rows.length === 0 ? <p className="muted">Không có mẫu nào ở trạng thái này.</p> : (
        <div className="table-scroll">
          <table>
            <thead><tr><th scope="col">Mã mẫu</th><th scope="col">Trạng thái</th><th scope="col">Đầu ra hoặc lỗi</th>
              {hasMMHalScores && <th scope="col">Điểm và lý do</th>}
              {hasBinaryScores && <th scope="col">Đối chiếu đáp án</th>}
            </tr></thead>
            <tbody>
              {rows.slice(0, limit).map((sample) => (
                <tr key={sample.sample_id}>
                  <th scope="row"><code>{sample.sample_id}</code></th>
                  <td><StatusBadge status={sample.status} /></td>
                  <td className={sample.status === 'failed' ? 'cell-error' : undefined}>
                    {sample.status === 'failed' ? (sample.error ?? 'Không rõ nguyên nhân.') : (sample.response ?? <span className="muted">Chưa có đầu ra.</span>)}
                  </td>
                  {hasMMHalScores && (
                    <td>
                      {sample.evaluation?.result?.maximum === 6 ? (
                        <>
                          <strong className={sample.evaluation.result.below_threshold ? 'text-fail' : undefined}>{sample.evaluation.result.score} / 6</strong>
                          {sample.evaluation.result.below_threshold && ' · Dưới ngưỡng 3'}
                          <p>{sample.evaluation.result.judge_explanation}</p>
                        </>
                      ) : 'Chưa chấm'}
                    </td>
                  )}
                  {hasBinaryScores && <td>
                    {sample.evaluation
                      ? <><strong>{binaryFormatError(sample) ? 'Sai định dạng'
                        : (sample.evaluation.result.is_correct ? 'Đúng' : 'Sai')}</strong>
                        <p>Đáp án chuẩn · {sample.evaluation.result.reference_answer ?? sample.evaluation.result.reference}</p></>
                      : 'Chưa chấm'}
                  </td>}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {rows.length > limit && (
        <button type="button" className="secondary" onClick={() => setLimit((value) => value + PAGE_SIZE)}>
          Hiện thêm {Math.min(PAGE_SIZE, rows.length - limit)} mẫu (còn {(rows.length - limit).toLocaleString('vi-VN')})
        </button>
      )}
    </div>
  );
}

function Results({ run }) {
  const benchmark = run?.benchmark;
  if (benchmark) {
    const isMMHalJudge = [
      'mmhal-gpt6-chat-import-v1',
      'mmhal-api-judge-v1',
      'mmhal-local-judge-v1',
    ].includes(benchmark.protocol);
    const judgeName = run?.samples?.find((sample) => sample.evaluation?.result?.judge)?.evaluation?.result?.judge;
    const mmhalLabels = {
      score_total: 'Tổng điểm',
      average_score: 'Điểm trung bình',
      below_threshold_count: 'Số mẫu dưới 3',
      hallucination_rate: 'Tỷ lệ dưới 3',
    };
    const protocolNote = benchmark.protocol === 'mmhal-gpt6-chat-import-v1'
      ? 'Điểm nhập thủ công từ GPT-6 theo rubric MMHal. '
      : benchmark.protocol === 'mmhal-api-judge-v1'
        ? `Chấm tự động bằng giám khảo API (${judgeName || 'API'}). `
        : benchmark.protocol === 'mmhal-local-judge-v1'
          ? `Chấm tự động bằng mô hình cục bộ (${judgeName || 'Local'}). `
          : <>Giao thức <code>{benchmark.protocol}</code>. </>;
    return (
      <div className="results">
        <h3>Điểm benchmark</h3>
        <dl className="tiles">
          {benchmark.metrics.map((metric) => (
              <div className="tile" key={metric.key}>
                <dt>{(isMMHalJudge && mmhalLabels[metric.key]) || metric.label}</dt><dd>{formatMetric(metric)}</dd>
              </div>
          ))}
        </dl>
        <p className="muted">
          {protocolNote}
          {benchmark.evaluated_samples} mẫu được chấm.
        </p>
      </div>
    );
  }
  return (
    <div className="results">
      <h3>Điểm benchmark</h3>
      <p className="muted">Chưa có điểm. Chọn giám khảo API hoặc mô hình cục bộ bên trên để chấm các mẫu đã có đầu ra.</p>
    </div>
  );
}

function JobDetail({ backend, job, run, runMissing, canRetry, onRetry, retrying, retryError, onScored, onJobsChanged, onOpenDetect, nowMs }) {
  const [controlling, setControlling] = useState(false);
  const [controlError, setControlError] = useState('');
  const progress = summarizeProgress(job.progress);
  const canControl = backend.mode === 'http' && job.execution !== 'kaggle';
  const isPaused = job.status === 'failed' && Boolean(job.paused);

  async function handleStop() {
    setControlling(true);
    setControlError('');
    try {
      await requestStopTask('infer', job.job_id);
      onJobsChanged?.();
    } catch (err) {
      setControlError(err.message);
    } finally {
      setControlling(false);
    }
  }

  async function handleResume() {
    setControlling(true);
    setControlError('');
    try {
      await requestResumeTask('infer', job.job_id);
      onJobsChanged?.();
    } catch (err) {
      setControlError(err.message);
    } finally {
      setControlling(false);
    }
  }
  const runSamples = run?.samples ?? [];
  const counts = {
    completed: runSamples.filter((s) => s.status === 'completed').length,
    running: runSamples.filter((s) => s.status === 'running').length,
    queued: runSamples.filter((s) => s.status === 'queued').length,
    failed: runSamples.filter((s) => s.status === 'failed').length,
  };
  const failedCount = counts.failed;
  const startedAt = toMs(job.started_at);
  const finishedAt = toMs(job.finished_at);
  const duration = startedAt !== null && finishedAt !== null ? finishedAt - startedAt : null;
  return (
    <article className="job-detail">
      <div className="job-detail-head">
        <div>
          <h2>{job.job_id}</h2>
          <p className="muted">
            Lượt chạy <code>{job.run_id}</code>{job.retry_of ? `, chạy lại từ ${job.retry_of}` : ''}
            {' · '}
            <span className="arch-badge is-compact is-legacy">
              Lượt Benchmark ({job.dataset.label})
            </span>
          </p>
        </div>
        <div role="status"><StatusBadge status={job.status} phase={job.phase} /></div>
      </div>

      {job.phase && isActive(job.status) && <p className="phase">{PHASE_LABELS[job.phase] ?? job.phase}</p>}

      {canControl && isActive(job.status) && (
        <div className="retry">
          <button type="button" className="inline-stop-btn" onClick={handleStop} disabled={controlling}>
            {controlling ? 'Đang ngưng…' : 'Ngưng lượt chạy'}
          </button>
          <span className="muted">Dừng ngay tiến trình trên máy và giữ lại các mẫu đã có đầu ra.</span>
        </div>
      )}
      {canControl && isPaused && (
        <div className="retry">
          <button type="button" className="primary inline-resume-btn" onClick={handleResume} disabled={controlling}>
            {controlling ? 'Đang nối lại…' : 'Tiếp tục chạy phần còn lại'}
          </button>
          <span className="muted">Chạy tiếp từ các mẫu chưa hoàn tất.</span>
        </div>
      )}
      {controlError && <p className="notice notice-error" role="alert">{controlError}</p>}

      <Meter progress={job.progress} label={`Tiến độ ${job.job_id}`} />
      <p className="meter-text">
        <strong>{progress.outputs.toLocaleString('vi-VN')} / {progress.requested.toLocaleString('vi-VN')}</strong>
        {job.execution === 'kaggle' ? ' mẫu đã nhập về web' : ' mẫu có đầu ra'}
        {progress.failed > 0 && <>, <span className="text-fail">{progress.failed.toLocaleString('vi-VN')} mẫu lỗi</span></>}
      </p>
      {isActive(job.status) && (() => {
        const elapsed = formatElapsed(job.started_at ?? job.created_at, nowMs);
        const eta = estimateTaskEta({
          taskKey: job.job_id,
          completed: progress.finished,
          total: progress.requested,
          startedAt: job.started_at ?? job.created_at,
          nowMs,
          phase: job.phase,
          status: job.status,
        });
        return (
          <div className="eta-strip" role="status" aria-live="polite">
            {elapsed && (
              <div className="eta-item">
                <span>Đã chạy</span>
                <strong>{elapsed}</strong>
              </div>
            )}
            {eta && (
              <div className="eta-item is-primary">
                <span>Dự kiến hoàn tất lượt chạy</span>
                <strong>
                  {eta.state === 'ready'
                    ? `${eta.short} (xong lúc ~${eta.finishAtText})`
                    : eta.short}
                </strong>
              </div>
            )}
            {eta?.state === 'ready' && eta.speedText && (
              <div className="eta-item">
                <span>Tốc độ hiện tại</span>
                <strong>{eta.speedText}</strong>
              </div>
            )}
            {eta && eta.state !== 'ready' && (
              <p className="eta-note">{eta.detail}</p>
            )}
            {eta?.preliminary && eta.state === 'ready' && (
              <p className="eta-note">Ước tính sơ bộ (đang loại trừ thời gian nạp model sau lô kế tiếp).</p>
            )}
          </div>
        );
      })()}

      {job.error && <p className="notice notice-error" role="alert">{job.error}</p>}
      {job.kaggle_run?.notebook && (
        <p><a href={`https://www.kaggle.com/code/${job.kaggle_run.notebook}`} target="_blank" rel="noreferrer">Mở notebook Kaggle</a></p>
      )}
      {job.status === 'failed' && !run && job.kaggle_run && backend.collectHubJob && (
        <button type="button" className="secondary" disabled={retrying} onClick={onRetry}>Tải lại kết quả Kaggle</button>
      )}

      {canRetry && failedCount > 0 && job.retry_supported !== false && (
        <div className="retry">
          <button type="button" className="primary" onClick={onRetry} disabled={retrying}>
            {retrying ? 'Đang tạo job…' : `Chạy lại ${failedCount.toLocaleString('vi-VN')} mẫu lỗi`}
          </button>
          <span className="muted">Chỉ chạy các mẫu chưa có đầu ra. Mẫu đã hoàn tất không bị tính lại.</span>
        </div>
      )}
      {retryError && <p className="notice notice-error" role="alert">{retryError}</p>}

      <h3>Trạng thái từng mẫu</h3>
      {runMissing && <p className="muted">{job.execution === 'kaggle'
        ? 'Chi tiết từng mẫu hiện sau khi web tải và xác minh kết quả từ Kaggle.'
        : 'Chưa có dữ liệu cho từng mẫu.'}</p>}
      {!runMissing && run && <><SampleStrip samples={runSamples} /><Tiles counts={counts} /></>}

      <dl className="facts">
        <div><dt>Model</dt><dd>{job.model.label}{job.model.revision ? `, revision ${job.model.revision}` : ', revision chưa ghim'}</dd></div>
        <div><dt>Dataset</dt><dd>{job.dataset.label}</dd></div>
        {job.execution && <div><dt>Nơi chạy</dt><dd>{formatExecutionLabel(job.execution, job.phase)}</dd></div>}
        {job.selection && <div><dt>Phạm vi</dt><dd>{describeSelection(job.selection, job.progress.requested)}</dd></div>}
        <div><dt>Tạo lúc</dt><dd>{formatDateTime(job.created_at)}</dd></div>
        <div><dt>{job.execution === 'kaggle' ? 'Worker nhận lượt' : 'Bắt đầu'}</dt><dd>{formatDateTime(job.started_at)}</dd></div>
        <div><dt>Kết thúc</dt><dd>{formatDateTime(job.finished_at)}</dd></div>
        {duration != null && <div><dt>Thời lượng</dt><dd>{formatDuration(duration)}</dd></div>}
      </dl>

      {backend.importMMHalScores && run?.source === 'worker'
        && (run.dataset.id === 'mmhal' || runSamples.every((sample) => sample.metadata.hub_protocol === 'mmhal'))
        && canRetry && counts.completed > 0 && !counts.queued && !counts.running
        && <MMHalJudging key={`mmhal-judge-${run.run_id}`} run={run} backend={backend} onSaved={onScored} />}
      <Results run={run} />
      {run?.source === 'worker' && counts.completed > 0 && (
        <div className="monitor-handoff-actions">
          {(run.dataset.id === 'mmhal' || runSamples.some((sample) => sample.metadata.hub_protocol && sample.image_ref)) && (
            <a className="secondary" href={`?run=${encodeURIComponent(run.run_id)}#/results`}>
              {run.benchmark?.protocol === 'mmmu-pro-direct-v1'
                ? 'Xem ảnh và đáp án từng mẫu' : 'Mở ảnh và kết quả benchmark'}
            </a>
          )}
          {onOpenDetect && (
            <button type="button" className="primary" onClick={() => onOpenDetect(run.run_id)}>
              <UiIcon name="scanEye" size={16} />Chuyển sang Detect ảo giác →
            </button>
          )}
        </div>
      )}
      {run && runSamples.length > 0 && <SampleTable key={`sample-table-${run.run_id}`} samples={runSamples} />}
    </article>
  );
}

function ResetControl({ backend, onDone }) {
  const [confirming, setConfirming] = useState(false);
  if (!backend.reset) return null;
  if (!confirming) {
    return <button type="button" className="secondary" onClick={() => setConfirming(true)}>Xóa dữ liệu giả lập</button>;
  }
  return (
    <span className="reset-confirm" role="group" aria-label="Xác nhận xóa dữ liệu giả lập">
      Xóa toàn bộ job giả lập trên máy này?
      <button type="button" className="danger" onClick={async () => { await backend.reset(); setConfirming(false); onDone(); }}>Xóa</button>
      <button type="button" className="secondary" onClick={() => setConfirming(false)}>Hủy</button>
    </span>
  );
}

export function MonitorView({ backend, jobId, onSelect, onOpenDetect = null }) {
  const [interval, setIntervalMs] = useState(FAST_MS);
  const [retrying, setRetrying] = useState(false);
  const [retryError, setRetryError] = useState('');

  const jobsPoll = usePolling(() => backend.listJobs(), interval, [backend]);
  const jobs = jobsPoll.data?.jobs ?? [];
  const anyActive = jobs.some((job) => isActive(job.status));
  const [nowMs, setNowMs] = useState(() => Date.now());
  useEffect(() => {
    setIntervalMs(anyActive ? FAST_MS : IDLE_MS);
  }, [anyActive]);
  useEffect(() => {
    if (!anyActive) return undefined;
    setNowMs(Date.now());
    const timer = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [anyActive]);

  const selected = jobs.find((job) => job.job_id === jobId) ?? (jobId ? null : jobs[0] ?? null);
  const selectedActive = selected ? isActive(selected.status) : false;
  const runPoll = usePolling(
    () => (selected ? backend.getRun(selected.run_id) : Promise.resolve(null)),
    selectedActive ? FAST_MS : 0,
    [backend, selected?.job_id, selected?.status],
  );
  const run = runPoll.data && selected && runPoll.data.run_id === selected.run_id ? runPoll.data : null;
  const runMissing = runPoll.error?.status === 404;

  useEffect(() => { setRetryError(''); }, [selected?.job_id]);

  const latestOfRun = selected
    ? jobs.filter((job) => job.run_id === selected.run_id).sort((a, b) => (toMs(b.created_at) ?? 0) - (toMs(a.created_at) ?? 0))[0]
    : null;
  const canRetry = Boolean(selected) && !isActive(selected.status) && latestOfRun?.job_id === selected.job_id;

  async function retry() {
    setRetrying(true);
    setRetryError('');
    try {
      const created = run
        ? await backend.createJob(buildRetryPayload({
          runId: run.run_id, sampleIds: run.samples.filter((sample) => sample.status === 'failed').map((sample) => sample.sample_id),
        }))
        : await backend.collectHubJob(selected.job_id);
      jobsPoll.refresh();
      onSelect(created.job_id);
    } catch (error) {
      setRetryError(error.message);
    } finally {
      setRetrying(false);
    }
  }

  return (
    <main className="benchmark">
      <section className="intro">
        <h1><UiIcon name="activity" size={32} />Theo dõi tiến độ</h1>
        <p>Theo dõi trạng thái từng lượt chạy và xem nhanh các mẫu bị lỗi.</p>
      </section>
      <BackendNotice backend={backend} />
      <div className="toolbar"><ResetControl backend={backend} onDone={() => { onSelect(''); jobsPoll.refresh(); }} /></div>

      {jobsPoll.error && !jobsPoll.data && <p className="notice notice-error" role="alert">{jobsPoll.error.message}</p>}
      {jobsPoll.error && jobsPoll.data && <p className="notice" role="status">Mất kết nối với backend, đang thử lại: {jobsPoll.error.message}</p>}
      {jobsPoll.loading && !jobsPoll.data && !jobsPoll.error && <p role="status">Đang tải danh sách job…</p>}

      {jobsPoll.data && jobs.length === 0 && (
        <section className="empty monitor-empty-state" aria-labelledby="monitor-empty-title">
          <span className="monitor-empty-icon"><UiIcon name="clock" size={32} /></span>
          <div className="empty-copy">
            <h2 id="monitor-empty-title">Chưa có job nào</h2>
            <p>Lượt benchmark mới tạo sẽ hiện ở đây kèm tiến độ và trạng thái từng mẫu.</p>
            <a className="empty-action primary" href="#/create"><UiIcon name="plusCircle" size={18} />Tạo benchmark</a>
          </div>
        </section>
      )}

      {jobs.length > 0 && (
        <div className="monitor-layout">
          <JobList jobs={jobs} selectedId={selected?.job_id} onSelect={onSelect} nowMs={nowMs} />
          {selected
            ? <JobDetail backend={backend} job={selected} run={run} runMissing={runMissing} canRetry={canRetry} onRetry={retry} retrying={retrying} retryError={retryError} onScored={runPoll.refresh} onJobsChanged={() => { jobsPoll.refresh(); runPoll.refresh(); }} onOpenDetect={onOpenDetect} nowMs={nowMs} />
            : <p className="notice notice-error" role="alert">Không tìm thấy job <code>{jobId}</code>. Chọn một job trong danh sách.</p>}
        </div>
      )}
    </main>
  );
}
