import { planFor, labels } from '../../../../shared/tasks.mjs';
import { useEffect, useRef, useState } from 'react';
import { usePolling } from '../benchmark/usePolling';

async function requestDetection(runId, selection) {
  const response = await fetch(`/api/runs/${encodeURIComponent(runId)}/detect`, selection === undefined ? undefined : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(selection),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ?? `Không thể kiểm tra lượt chạy (HTTP ${response.status}).`);
  return data;
}

export function MMHalDetect({ run, selected, onState, onComplete }) {
  const [submitting, setSubmitting] = useState(false);
  const [pendingJob, setPendingJob] = useState(null);
  const [count, setCount] = useState('');
  const [error, setError] = useState('');
  const seenResult = useRef('');
  const { data, error: pollError, refresh } = usePolling(
    () => requestDetection(run.run_id), pendingJob ? 1000 : 4000, [run.run_id],
  );
  const job = data?.job;
  const waiting = job?.status === 'queued' || job?.status === 'running';
  const busy = submitting || waiting || Boolean(pendingJob);
  const plans = run.samples.filter((s) => s.status === 'completed').map(planFor);
  const visual = plans.filter((p) => p.mode === 'visual').length;
  const canInspect = (sample) => planFor(sample).mode !== 'visual' || Boolean(sample.image_ref);
  const remainingCount = data?.remaining_count ?? 0;
  const requestedCount = count === '' ? Math.min(10, remainingCount) : Number(count);
  const validCount = Number.isInteger(requestedCount) && requestedCount > 0 && requestedCount <= remainingCount;
  const canInspectSelected = selected && canInspect(selected) && (selected.status === 'completed'
    || (selected.status === 'failed' && !selected.metadata.hub_protocol));

  useEffect(() => {
    if (pendingJob === job?.job_id) setPendingJob(null);
    if (data) onState({ runId: run.run_id, errors: data.errors });
    const resultKey = job && `${job.job_id}:${job.result?.attempted_count ?? 0}:${waiting}`;
    if (job && (!waiting || job.result) && seenResult.current !== resultKey) {
      seenResult.current = resultKey;
      onComplete(run.run_id);
    }
  }, [data, job, waiting, pendingJob, onState, onComplete, run.run_id]);

  async function start(selection) {
    setSubmitting(true);
    setError('');
    try {
      const next = await requestDetection(run.run_id, selection);
      setPendingJob(next.job_id);
      refresh();
    } catch (error) {
      setError(error.message);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <section className="notice detect-controls">
      <h2>Kiểm tra câu trả lời</h2>
      <p>Tự chọn phép kiểm tra theo từng câu hỏi. Trong {plans.length} đầu ra, {plans.length - visual} mẫu dùng nhãn đã lưu và {visual} mẫu cần đọc ảnh.</p>
      {visual > 0 && <p>SmolVLM2 kiểm tra chi tiết trên ảnh. Thiếu tham chiếu độc lập sẽ giữ trạng thái chưa kết luận.</p>}
      {selected && <p>Mẫu {selected.sample_id} · {planFor(selected).tasks.map((id) => labels[id]).join(' · ')}</p>}
      {data && <p>Còn {remainingCount} mẫu đủ điều kiện chưa kiểm tra.</p>}
      <div className="detect-actions">
        <label className="detect-count">
          Số mẫu cần kiểm tra
          <input type="number" min={1} max={remainingCount} step={1} value={count}
            placeholder={String(requestedCount)}
            disabled={busy || !remainingCount} onChange={(event) => setCount(event.target.value)} />
        </label>
        <button type="button" className="primary" disabled={busy || !validCount}
          onClick={() => start({ scope: 'next', count: requestedCount })}>
          Kiểm tra theo số lượng
        </button>
        <button type="button" className="secondary" disabled={busy || !remainingCount}
          onClick={() => start({ scope: 'all' })}>
          Kiểm tra toàn bộ mẫu còn lại ({remainingCount})
        </button>
        {canInspectSelected && (
          <button type="button" className="secondary" disabled={busy} onClick={() => start({ sample_ids: [selected.sample_id] })}>
            {selected.status === 'failed' ? 'Suy luận lại và kiểm tra mẫu này' : 'Chỉ kiểm tra mẫu đang xem'}
          </button>
        )}
      </div>
      {remainingCount > 0 && !validCount && <p>Nhập số nguyên từ 1 đến {remainingCount}.</p>}
      {busy && <p role="status">{waiting && job.depends_on && job.status === 'queued'
        ? 'Đang chờ suy luận những mẫu còn thiếu đầu ra…' : 'Đang kiểm tra dữ liệu…'}</p>}
      {waiting && <p>Đã xử lý {job.result?.attempted_count ?? 0}/{job.sample_ids.length} mẫu trong lượt Detect này.</p>}
      {job?.status === 'completed' && <p role="status">
        Đã kiểm tra {job.result.processed_sample_ids.length} mẫu.
        {job.result.technical_error_count > 0 && ` Lỗi kỹ thuật ở ${job.result.technical_error_count} mẫu.`}
        {job.result.missing_inference_sample_ids.length > 0 && ` Còn ${job.result.missing_inference_sample_ids.length} mẫu thiếu đầu ra.`}
      </p>}
      {(error || job?.error || pollError) && <p role="alert">{error || job?.error || pollError.message}</p>}
    </section>
  );
}
