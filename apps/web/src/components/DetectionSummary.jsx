import { planFor, labels } from '../../../../shared/tasks.mjs';
import { summarizeCases } from '../lib/cases';
import { UiIcon } from './UiIcon.jsx';

export function DetectionSummary({ cases, errors, onInspect }) {
  const failedIds = new Set(errors.map((item) => item.sample_id));
  const reviewed = cases.filter((sample) => !failedIds.has(sample.sample_id));
  const counts = summarizeCases(reviewed);
  const flagged = reviewed.filter((sample) => sample.verdict === 'contradicted');

  const byTask = new Map();
  for (const sample of reviewed) {
    if (!sample.verdict) continue;
    for (const task of planFor(sample).tasks) {
      if (!byTask.has(task)) byTask.set(task, []);
      byTask.get(task).push(sample);
    }
  }
  const groups = new Map();
  for (const sample of reviewed) {
    if (sample.verdict !== 'uncertain') continue;
    const issue = sample.findings.find((item) => /\/(omission|invalid|mismatch|choice)$/.test(item.detector_id));
    if (!issue) continue;
    if (!groups.has(issue.claim)) groups.set(issue.claim, []);
    groups.get(issue.claim).push(sample);
  }

  function list(samples) {
    return <ul className="detection-findings">
      {samples.map((sample) => (
        <li key={sample.sample_id}>
          <button type="button" className="secondary" onClick={() => onInspect(sample.sample_id)}>
            <strong>{sample.sample_id}</strong> {sample.question}
          </button>
        </li>
      ))}
    </ul>;
  }

  return (
    <section className="detection-summary" aria-labelledby="detection-summary-heading">
      <h2 id="detection-summary-heading"><UiIcon name="scanEye" size={24} />Tổng hợp phát hiện</h2>
      <div className="metrics">
        {[
          ['Nghi có ảo giác', counts.contradicted],
          ['Có bằng chứng hỗ trợ', counts.supported],
          ['Chưa kết luận', counts.uncertain],
          ['Chưa kiểm tra', counts.unchecked],
          ['Lỗi kỹ thuật', counts.failed + failedIds.size],
        ].map(([label, value], index) => (
          <div key={label}>
            <UiIcon className="kpi-icon" name={['triangleAlert', 'check', 'clock', 'layers', 'xCircle'][index]} size={24} />
            <span>{label}</span><strong>{value}</strong>
          </div>
        ))}
      </div>
      {byTask.size > 0 && <>
        <h3>Theo nhiệm vụ</h3>
        <p>Mỗi dòng đếm các mẫu đã kiểm tra thuộc nhóm đó. Một mẫu có thể thuộc nhiều nhóm. Cảnh báo tính theo toàn câu trả lời.</p>
        {[...byTask].map(([task, rows]) => {
          const summary = summarizeCases(rows);
          return <details key={task}>
            <summary>{labels[task]} · {rows.length} mẫu · {summary.contradicted} mẫu có cảnh báo · {summary.uncertain} chưa kết luận</summary>
            {list(rows)}
          </details>;
        })}
      </>}
      <h3>Mẫu cần xác minh ảo giác ({flagged.length})</h3>
      {flagged.length ? list(flagged) : <p>Chưa có mẫu nào được đánh dấu mâu thuẫn.</p>}
      {groups.size > 0 && <h3>Lỗi khác trong nhóm chưa kết luận</h3>}
      {[...groups].map(([title, samples]) => (
        <details key={title}>
          <summary>{title} ({samples.length})</summary>
          {list(samples)}
        </details>
      ))}
    </section>
  );
}
