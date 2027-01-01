import {
  HALLUSION_RISK_ZONES,
  planFor,
  labels,
  mainLabels,
  auditLabels,
  mmhalType,
} from '../../../../shared/tasks.mjs';
import { isTriJuryCases, summarizeCases } from '../lib/cases';
import { UiIcon } from './UiIcon.jsx';

const JURY_ROUTE_LABELS = {
  agree_flag: 'Đồng thuận 2/2 · Có ảo giác',
  tie_break_flag: 'Phân xử 2/3 · Có ảo giác',
  agree_clean: 'Đồng thuận 2/2 · Không ảo giác',
  tie_break_clean: 'Phân xử 2/3 · Không ảo giác',
};

const HALLUSION_BAND_LABELS = {
  high: 'Nguy cơ ảo giác cao (high)',
  medium: 'Nguy cơ trung bình (medium)',
  low: 'Nguy cơ thấp (low)',
  excluded: 'Loại trừ / v=0 chỉ văn bản (excluded)',
};

const HALLUSION_CAUSE_TITLES = {
  LH: 'Ảo giác thiên lệch ngôn ngữ (LH)',
  VI: 'Ảo giác thị giác (VI)',
  Mix: 'Hỗn hợp ngôn ngữ & thị giác (Mix)',
  Correct: 'Khớp bằng chứng (Correct)',
  uncertain: 'Chưa rõ nguyên nhân',
};

export function DetectionSummary({ cases, errors, hallusionSummary = null, onInspect }) {
  const binary = isTriJuryCases(cases);
  const failedIds = new Set([
    ...errors.map((item) => item.sample_id),
    ...cases.filter((sample) => Boolean(sample.detection_error)).map((sample) => sample.sample_id),
  ]);
  const reviewed = cases.filter((sample) => !failedIds.has(sample.sample_id));
  const counts = summarizeCases(reviewed);
  const flagged = reviewed.filter((sample) => sample.verdict === 'contradicted');

  const audits = reviewed.filter((s) => s.metadata?.mmhal_audit);
  const juryAudits = audits.filter((s) => s.metadata?.mmhal_audit?.jury);
  const hallusionAudits = reviewed.filter((s) => s.metadata?.hallusion_audit);
  const hallusionWithStage2 = hallusionAudits.filter((s) => s.metadata?.hallusion_audit?.stage2_mitigation?.risk_zone);
  const grounded = new Map();
  const byTask = new Map();
  for (const sample of reviewed) {
    if (!sample.verdict) continue;
    if (sample.metadata?.hallusion_audit) continue;
    if (sample.findings.some(mmhalType)) {
      const types = new Set(sample.findings.filter((item) => item.verdict === 'contradicted').map(mmhalType).filter(Boolean));
      for (const type of types) {
        if (!grounded.has(type)) grounded.set(type, []);
        grounded.get(type).push(sample);
      }
      continue;
    }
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

  const kpis = binary
    ? [
      ['Có ảo giác', counts.contradicted, 'triangleAlert'],
      ['Không ảo giác', counts.supported, 'check'],
      ...(counts.uncertain > 0 ? [['Chưa kết luận', counts.uncertain, 'clock']] : []),
      ['Chưa kiểm tra', counts.unchecked, 'layers'],
      ['Lỗi kỹ thuật', counts.failed + failedIds.size, 'xCircle'],
    ]
    : [
      ['Nghi có ảo giác', counts.contradicted, 'triangleAlert'],
      ['Có bằng chứng hỗ trợ', counts.supported, 'check'],
      [audits.length ? 'Thiếu dữ kiện hoặc từ chối' : 'Chưa kết luận', counts.uncertain, 'clock'],
      ['Chưa kiểm tra', counts.unchecked, 'layers'],
      ['Lỗi kỹ thuật', counts.failed + failedIds.size, 'xCircle'],
    ];

  return (
    <section className="detection-summary" aria-labelledby="detection-summary-heading">
      <h2 id="detection-summary-heading"><UiIcon name="scanEye" size={24} />Tổng hợp phát hiện</h2>
      <div className="metrics">
        {kpis.map(([label, value, icon]) => (
          <div key={label}>
            <UiIcon className="kpi-icon" name={icon} size={24} />
            <span>{label}</span><strong>{value}</strong>
          </div>
        ))}
      </div>
      {binary && juryAudits.length > 0 && <>
        <h3>Phân loại nhị phân Tri-Jury v1 theo nhánh bỏ phiếu</h3>
        <p>
          Phân loại dứt khoát trên {juryAudits.length} mẫu đã hoàn tất: <strong>{counts.contradicted} Có ảo giác</strong> ·{' '}
          <strong>{counts.supported} Không ảo giác</strong>
          {failedIds.size > 0 ? ` · ${failedIds.size} mẫu lỗi kỹ thuật cần chạy lại` : ''}.
        </p>
        {Object.entries(JURY_ROUTE_LABELS).map(([route, title]) => {
          const rows = juryAudits.filter((s) => s.metadata.mmhal_audit.jury.route === route);
          return rows.length > 0 && <details key={route}><summary>{title} · {rows.length} mẫu</summary>{list(rows)}</details>;
        })}
      </>}
      {hallusionAudits.length > 0 && <>
        <h3>Phân bổ phát hiện HallusionBench ({hallusionAudits.length} mẫu)</h3>
        <p>
          Phân loại rủi ro 0% dùng GT theo chế độ <code>{hallusionAudits[0]?.metadata?.hallusion_audit?.detector_mode ?? 'single_sample'}</code>
          {hallusionAudits.some((s) => s.metadata.hallusion_audit.degraded_mode) ? ' (chế độ rút gọn D1 + OCR)' : ' (D1 + D2 + OCR v2)'}.
        </p>
        {Object.entries(HALLUSION_BAND_LABELS).map(([band, title]) => {
          const rows = hallusionAudits.filter((s) => (s.metadata.hallusion_audit.risk_band || 'excluded') === band);
          return rows.length > 0 && <details key={band}><summary>{title} · {rows.length} mẫu</summary>{list(rows)}</details>;
        })}
        {Object.entries(HALLUSION_CAUSE_TITLES).some(([cause]) => hallusionAudits.some((s) => s.metadata.hallusion_audit.cause_prediction === cause)) && <>
          <h3>Phân loại nguyên nhân HallusionBench (LH / VI / Mix)</h3>
          {Object.entries(HALLUSION_CAUSE_TITLES).map(([cause, title]) => {
            const rows = hallusionAudits.filter((s) => s.metadata.hallusion_audit.cause_prediction === cause);
            return rows.length > 0 && <details key={cause}><summary>{title} · {rows.length} mẫu</summary>{list(rows)}</details>;
          })}
        </>}
        {hallusionWithStage2.length > 0 && <>
          <h3>Phân vùng quản trị rủi ro U5 (Stage 2 · {hallusionWithStage2.length} mẫu)</h3>
          {Object.entries(HALLUSION_RISK_ZONES).map(([zone, meta]) => {
            const rows = hallusionWithStage2.filter((s) => s.metadata.hallusion_audit.stage2_mitigation.risk_zone === zone);
            return rows.length > 0 && (
              <details key={zone}>
                <summary>
                  <span className={`u5-zone-badge is-${meta.tone}`}>{zone}</span> {meta.label} · {rows.length} mẫu
                </summary>
                {list(rows)}
              </details>
            );
          })}
        </>}
        {hallusionSummary && (hallusionSummary.vcd_report || hallusionSummary.selective_mitigation || hallusionSummary.stage2_mitigation) && (
          <details className="hallusion-summary-block">
            <summary>Tổng quan báo cáo thực nghiệm HallusionBench (VCD / Stage 1 / Stage 2)</summary>
            <div className="hallusion-summary-grid">
              {hallusionSummary.stage2_mitigation && (
                <div>
                  <strong>Stage 2 Mitigation</strong>
                  <pre>{JSON.stringify(hallusionSummary.stage2_mitigation, null, 2)}</pre>
                </div>
              )}
              {hallusionSummary.selective_mitigation && (
                <div>
                  <strong>Selective Mitigation (Stage 1)</strong>
                  <pre>{JSON.stringify(hallusionSummary.selective_mitigation, null, 2)}</pre>
                </div>
              )}
              {hallusionSummary.vcd_report && (
                <div>
                  <strong>VCD Report</strong>
                  <pre>{JSON.stringify(hallusionSummary.vcd_report, null, 2)}</pre>
                </div>
              )}
            </div>
          </details>
        )}
      </>}
      {!binary && audits.length > 0 && <>
        {Object.entries(auditLabels).map(([key, title]) => {
          const rows = audits.filter((s) => s.metadata.mmhal_audit.outcome === key);
          return rows.length > 0 && <details key={key}><summary>{title} · {rows.length} mẫu</summary>{list(rows)}</details>;
        })}
        <h3>MMHal · Ý chính và chi tiết trong ảnh</h3>
        <p>Nhận định tự động trên {audits.length} mẫu. Chưa đủ bằng chứng vẫn có thể có lỗi.</p>
        {Object.entries(mainLabels).map(([key, label]) => {
          const rows = audits.filter((s) => s.metadata.mmhal_audit.main === key);
          return rows.length > 0 && <details key={key}>
            <summary>{label} · {rows.length} mẫu · {rows.filter((s) => s.verdict === 'contradicted').length} nghi có ảo giác</summary>
            {Object.entries({ contradicted: 'Nghi có ảo giác', supported: 'Ảnh hỗ trợ', uncertain: 'Thiếu dữ kiện hoặc từ chối' }).map(([v, title]) => {
              const group = rows.filter((s) => s.verdict === v);
              return group.length > 0 && <div key={v}><strong>{title} ({group.length})</strong>{list(group)}</div>;
            })}
          </details>;
        })}
      </>}
      {grounded.size > 0 && <h3>{binary ? 'Phân loại ảo giác theo nhóm lỗi' : 'Cảnh báo MMHal theo loại khẳng định mâu thuẫn'}</h3>}
      {[...grounded].map(([type, rows]) => (
        <details key={type}><summary>{type} · {rows.length} mẫu</summary>{list(rows)}</details>
      ))}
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
      <h3>{binary ? `Danh sách mẫu Có ảo giác (${flagged.length})` : `Mẫu cần xác minh ảo giác (${flagged.length})`}</h3>
      {flagged.length ? list(flagged) : <p>{binary ? 'Chưa có mẫu nào bị gắn cờ Có ảo giác.' : 'Chưa có mẫu nào được đánh dấu mâu thuẫn.'}</p>}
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
