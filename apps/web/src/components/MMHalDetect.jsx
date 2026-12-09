import { useEffect, useRef, useState } from 'react';
import { usePolling } from '../benchmark/usePolling';

async function requestDetection(runId, sampleIds) {
  const response = await fetch(`/api/runs/${encodeURIComponent(runId)}/detect`, sampleIds === undefined ? undefined : {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(sampleIds.length ? { sample_ids: sampleIds } : {}),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ?? `Không thể kiểm tra lượt chạy (HTTP ${response.status}).`);
  return data;
}

export function MMHalDetect({ run, selected, onState, onComplete }) {
  const [submitting, setSubmitting] = useState(false);
  const [activeJob, setActiveJob] = useState(false);
  const [error, setError] = useState('');
  const seenResult = useRef('');
  const { data, error: pollError, refresh } = usePolling(
    () => requestDetection(run.run_id), activeJob ? 1000 : 4000, [run.run_id],
  );
  const job = data?.job;
  const waiting = job?.status === 'queued' || job?.status === 'running';
  const canInspect = (sample) => !sample.metadata.hub_protocol || Boolean(sample.image_ref);
  const availableCount = run.samples.filter((sample) => sample.status === 'completed' && canInspect(sample)).length;
  const canInspectSelected = selected && canInspect(selected) && (selected.status === 'completed'
    || (selected.status === 'failed' && !selected.metadata.hub_protocol));

  useEffect(() => {
    setActiveJob(waiting);
    if (data) onState({ runId: run.run_id, errors: data.errors });
    if (job && !waiting && seenResult.current !== job.job_id) {
      seenResult.current = job.job_id;
      onComplete(run.run_id);
    }
  }, [data, job, waiting, onState, onComplete, run.run_id]);

  async function start(sampleIds) {
    setSubmitting(true);
    setError('');
    try {
      await requestDetection(run.run_id, sampleIds);
      setActiveJob(true);
      refresh();
    } catch (error) {
      setError(error.message);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <section className="notice detect-controls">
      <h2>Kiểm tra câu trả lời theo ảnh</h2>
      <p>D03 đọc lại ảnh gốc bằng SmolVLM2 và đối chiếu chi tiết quan sát được với câu trả lời đã lưu.</p>
      <div className="detect-actions">
        <button type="button" className="primary" disabled={submitting || waiting || !availableCount} onClick={() => start([])}>
          {availableCount > 100 ? 'Kiểm tra 100 mẫu đầu có ảnh và đầu ra' : 'Kiểm tra các mẫu đã có đầu ra'}
        </button>
        {canInspectSelected && (
          <button type="button" className="secondary" disabled={submitting || waiting} onClick={() => start([selected.sample_id])}>
            {selected.status === 'failed' ? 'Suy luận lại và kiểm tra mẫu này' : 'Chỉ kiểm tra mẫu đang xem'}
          </button>
        )}
      </div>
      {(waiting || submitting) && <p role="status">{waiting && job.depends_on && job.status === 'queued'
        ? 'Đang chờ suy luận những mẫu còn thiếu đầu ra…' : 'Đang chuẩn bị hoặc kiểm tra ảnh…'}</p>}
      {job?.status === 'completed' && <p role="status">
        Đã kiểm tra {job.result.processed_sample_ids.length} mẫu.
        {job.result.technical_error_count > 0 && ` Lỗi kỹ thuật ở ${job.result.technical_error_count} mẫu.`}
        {job.result.missing_inference_sample_ids.length > 0 && ` Còn ${job.result.missing_inference_sample_ids.length} mẫu thiếu đầu ra.`}
      </p>}
      {(error || job?.error || pollError) && <p role="alert">{error || job?.error || pollError.message}</p>}
    </section>
  );
}
