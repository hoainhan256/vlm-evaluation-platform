import { useEffect, useState } from 'react';
import { VerdictBadge } from './VerdictBadge';
import { UiIcon } from './UiIcon.jsx';
import { HelpTooltip } from './HelpTooltip.jsx';
import { TOOLTIPS } from '../lib/tooltips.js';

const LABELS = {
  false_premise: 'Có lỗi',
  correct: 'Đúng',
  unclear: 'Chưa rõ',
};
const NUMBER = new Intl.NumberFormat('vi-VN');
const PERCENT = new Intl.NumberFormat('vi-VN', { style: 'percent', maximumFractionDigits: 1 });
const OUTCOMES = [
  ['true_positive', 'Bắt đúng lỗi'],
  ['false_negative', 'Bỏ sót lỗi'],
  ['false_positive', 'Báo nhầm lỗi'],
  ['uncertain_total', 'Chưa kết luận'],
  ['true_negative', 'Nhận đúng ca đúng'],
  ['technical_error', 'Lỗi kỹ thuật'],
  ['missing_prediction', 'Thiếu dự đoán'],
];

function outcomeIcon(id) {
  if (id === 'true_positive' || id === 'true_negative') return 'check';
  if (id === 'false_negative' || id === 'false_positive') return 'triangleAlert';
  if (id === 'uncertain_total') return 'clock';
  if (id === 'technical_error' || id === 'missing_prediction') return 'xCircle';
  return 'gauge';
}

function EvaluationMatrix({ matrix }) {
  const labels = Object.keys(LABELS);
  return (
    <table className="evaluation-matrix">
      <caption>Ma trận nhãn review và kết luận detector</caption>
      <thead><tr><th scope="col">Nhãn review ↓</th>{labels.map((label) => <th scope="col" key={label}>{LABELS[label]}</th>)}</tr></thead>
      <tbody>{labels.map((actual) => (
        <tr key={actual}>
          <th scope="row">{LABELS[actual]}</th>
          {labels.map((predicted) => <td key={predicted} className={actual === predicted ? 'matching' : undefined}>{matrix[actual][predicted]}</td>)}
        </tr>
      ))}</tbody>
    </table>
  );
}

function SampleEvidence({ sample }) {
  return (
    <details>
      <summary>Xem bằng chứng</summary>
      <dl className="evaluation-evidence">
        <dt>Câu hỏi</dt><dd>{sample.question}</dd>
        <dt>Câu trả lời đã review</dt><dd>{sample.response}</dd>
        <dt>Đáp án tham chiếu</dt><dd>{sample.reference || '—'}</dd>
        <dt>Lý do và bằng chứng D02</dt><dd>{sample.gt_reason || '—'}{sample.gt_evidence && <p>{sample.gt_evidence}</p>}</dd>
        <dt>Bằng chứng Detector</dt>
        <dd>{sample.detector_error || (sample.detector_evidence.length
          ? sample.detector_evidence.map((evidence, index) => <p key={index}>{evidence}</p>)
          : '—')}</dd>
      </dl>
    </details>
  );
}

function EvaluationReport({ report, baseline }) {
  const [filter, setFilter] = useState('all');
  const { experiment, overall, per_sample_rows: samples } = report;
  const counts = overall.counts;
  const oldRows = new Map((baseline?.per_sample_rows ?? []).map((sample) => [sample.record_uid, sample]));
  const filtered = samples.filter((sample) => filter === 'all'
    || (filter === 'uncertain_total' ? sample.pred_label === 'unclear' : sample.outcome === filter));
  const percent = (value) => value == null ? '—' : PERCENT.format(value);
  return (
    <>
      <p className="protocol">Đáp án được kiểm tra: <strong>{experiment.answer_model_ids?.join(', ') || '—'}</strong>
        {' · '}Model đọc ảnh: <strong>{experiment.detector_model_id || '—'}</strong></p>
      <p className="muted">{counts.total_ground_truth} mẫu có nhãn D02 · {counts.evaluated_samples} mẫu có kết quả
        {' · '}{experiment.verified_images ?? '—'} ảnh đã đối chiếu SHA-256.</p>
      {experiment.review_visibility === 'previously-public' && (
        <p className="notice">Đánh giá hồi cứu trên tập đã công bố. Nhãn từ {experiment.distinct_annotators} người gán,
          {' '}{experiment.draft_reasons} lý do còn dạng nháp và {experiment.unidentified_reviewers} mẫu thiếu định danh người duyệt.</p>
      )}
      <section className="metrics" aria-label="Thống kê đánh giá detector">
        {OUTCOMES.map(([id, label]) => <div key={id}><UiIcon className="kpi-icon" name={outcomeIcon(id)} size={24} /><span>{label}</span><strong>{NUMBER.format(counts[id])}</strong></div>)}
      </section>
      <p className="muted"><strong>{overall.ground_truth_distribution.false_premise - counts.true_positive}
        {' / '}{overall.ground_truth_distribution.false_premise} ca có lỗi chưa được phát hiện.</strong>
        {' '}Ô Bỏ sót lỗi đếm ca bị detector gắn nhãn Đúng.
        {' '}{counts.uncertain_on_false_premise} ca có lỗi được để riêng ở nhóm Chưa kết luận.</p>
      <p>Recall trên tất cả ca có lỗi <strong>{percent(overall.metrics.recall_strict)}</strong>
        {' · '}Tỷ lệ có kết luận <strong>{percent(overall.metrics.coverage)}</strong></p>
      <div className="evaluation-table-wrap"><EvaluationMatrix matrix={overall.confusion_matrix} /></div>
      <section className="evaluation-samples" aria-label="Kết quả từng mẫu">
        <h2>Kết quả từng mẫu</h2>
        <div className="eval-control-row">
          <label htmlFor="d05-outcome">Lọc theo kết quả</label>
          <HelpTooltip {...TOOLTIPS.evaluationFilter} />
          <select id="d05-outcome" value={filter} onChange={(event) => setFilter(event.target.value)}>
            <option value="all">Tất cả</option>
            {OUTCOMES.map(([id, label]) => <option value={id} key={id}>{label}</option>)}
          </select>
        </div>
        <p className="muted" role="status">{filtered.length} / {samples.length} mẫu</p>
        {filtered.length > 0 ? <div className="evaluation-table-wrap">
          <table className="evaluation-cases">
            <thead><tr>
              <th scope="col">Mã mẫu</th><th scope="col">Nhãn D02</th>
              <th scope="col">Detector</th><th scope="col">Đối chiếu</th><th scope="col">Chi tiết</th>
            </tr></thead>
            <tbody>{filtered.map((sample) => (
              <tr key={sample.record_uid}>
                <th scope="row"><code>{sample.sample_id}</code></th>
                <td>{LABELS[sample.gt_label]}</td>
                <td>{sample.pred_verdict ? <VerdictBadge verdict={sample.pred_verdict} /> : '—'}</td>
                <td>{sample.outcome_vi}{oldRows.has(sample.record_uid) && (
                  <p className="muted">D03 v1 · {oldRows.get(sample.record_uid).outcome_vi}</p>
                )}</td>
                <td><SampleEvidence sample={sample} /></td>
              </tr>
            ))}</tbody>
          </table>
        </div> : <p>Không có mẫu thuộc nhóm này.</p>}
      </section>
    </>
  );
}

function PairedEvaluation({ baseline }) {
  const [version, setVersion] = useState('after');
  const after = baseline.after;
  const report = version === 'after' ? after : baseline;
  return (
    <>
      <div className="evaluation-table-wrap">
        <table className="evaluation-matrix">
          <caption>So sánh D03 trên cùng các mẫu đã review</caption>
          <thead><tr><th scope="col">Kết quả</th><th scope="col">D03 v1</th><th scope="col">D03 v2</th></tr></thead>
          <tbody>{OUTCOMES.map(([id, label]) => <tr key={id}>
            <th scope="row">{label}</th><td>{baseline.overall.counts[id]}</td><td>{after.overall.counts[id]}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <p className="muted">Hai phiên bản detector kiểm tra cùng các câu trả lời đã lưu và được đối chiếu với cùng một bộ nhãn.</p>
      <div className="eval-control-row">
        <label htmlFor="d05-version">Chi tiết phiên bản</label>
        <HelpTooltip {...TOOLTIPS.d05Version} />
        <select id="d05-version" value={version} onChange={(event) => setVersion(event.target.value)}>
          <option value="after">D03 v2</option>
          <option value="before">D03 v1</option>
        </select>
      </div>
      <EvaluationReport key={version} report={report} baseline={version === 'after' ? baseline : null} />
    </>
  );
}

export function DetectorEvaluation() {
  const [report, setReport] = useState(null);
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/detector-evaluation', { signal: controller.signal })
      .then(async (response) => {
        const data = await response.json();
        if (!response.ok) throw new Error(data.error ?? `Không đọc được kết quả (HTTP ${response.status}).`);
        return data;
      })
      .then(setReport)
      .catch((err) => { if (!controller.signal.aborted) setError(err.message); });
    return () => controller.abort();
  }, []);

  return (
    <main className="detector-evaluation-page">
      <section className="intro">
        <h1><UiIcon name="shield" size={32} />Kiểm thử detector</h1>
        <p>Xem báo cáo D05 về độ chính xác của detector trên tập mẫu đã rà soát.</p>
      </section>
      {report ? (report.after ? <PairedEvaluation baseline={report} /> : <EvaluationReport report={report} />) : error
        ? (error.startsWith('Chưa có kết quả D05 cục bộ') ? (
          <section className="route-empty detector-empty-state" aria-labelledby="detector-empty-title">
            <span className="route-empty-icon"><UiIcon name="shield" size={32} /></span>
            <div className="route-empty-copy">
              <span className="route-empty-eyebrow">Báo cáo D05</span>
              <h2 id="detector-empty-title">Chưa có báo cáo kiểm thử</h2>
              <p>D05 đo độ chính xác của detector trên các mẫu đã được review và có kết quả Detect tương ứng.</p>
              <p>Để tạo báo cáo, cần có tập mẫu đã review cùng đầu ra detector được lưu từ lượt benchmark phù hợp.</p>
              <a className="primary route-empty-action" href="#/detect">Mở Detect ảo giác</a>
            </div>
          </section>
        ) : <p className="notice notice-error" role="alert">{error}</p>)
        : <p role="status">Đang đọc kết quả D05…</p>}
    </main>
  );
}
