import { planFor, labels, mainLabels, auditLabels, mmhalType } from '../../../../shared/tasks.mjs';
import { useState } from 'react';
import { caseState } from '../lib/cases';
import { statusLabels } from '../labels';
import { CaseStateNotice } from './CaseStateNotice';
import { FindingCard } from './FindingCard';
import { UiIcon } from './UiIcon.jsx';

const STATUS_ICONS = { queued: 'clock', running: 'activity', completed: 'check', failed: 'xCircle' };

function SampleImage({ imageRef, imageUrl, question, unavailable }) {
  const [broken, setBroken] = useState(false);
  if (!imageRef) {
    return <div className="image-placeholder">{unavailable || 'Mẫu không có ảnh xem trước.'}</div>;
  }
  if (broken || (!imageUrl && !imageRef.startsWith('/demo/'))) {
    return <div className="image-placeholder">Ảnh chưa có bản xem trước.</div>;
  }
  return <img src={imageUrl || imageRef} onError={() => setBroken(true)} alt={`Ảnh cho câu hỏi: ${question}`} />;
}

function RegionEvidence({ audit, url }) {
  if (!url || !audit?.regions?.length) return null;
  const [w, h] = audit.size;
  return (
    <div className="region-evidence-list">
      {audit.regions.map(({ boxes, claim, evidence, conflict }, index) => (
        <details key={index} open={conflict} className={`region-evidence ${conflict ? 'is-conflict' : 'is-supported'}`}>
          <summary>
            <span className={`badge ${conflict ? 'contradicted' : 'supported'}`}>
              <UiIcon name={conflict ? 'triangleAlert' : 'check'} size={16} />
              {conflict ? 'Vùng mâu thuẫn' : 'Vùng hỗ trợ'}
            </span>
            <span className="region-claim">{claim}</span>
          </summary>
          <svg viewBox={`0 0 ${w} ${h}`} width="100%" role="img" aria-label={claim}>
            <image href={url} width={w} height={h} />
            {boxes.map(([x, y, right, bottom], i) => (
              <rect key={i} x={x} y={y} width={right - x} height={bottom - y} fill="none"
                stroke={conflict ? '#ff4928' : '#0cccbc'} vectorEffect="non-scaling-stroke" strokeWidth="3" />
            ))}
          </svg>
          {evidence && <p>{evidence}</p>}
        </details>
      ))}
    </div>
  );
}

export function CaseDetail({ sample, imageUrl, detectionError }) {
  if (!sample) {
    return <p>Chưa có ca để hiển thị.</p>;
  }

  const state = caseState(sample);
  const mmmu = Array.isArray(sample.metadata?.options);
  const { mmhal_audit: audit, ...metadata } = sample.metadata ?? {};
  const jury = audit?.jury ?? null;
  const effectiveDetectionError = detectionError || sample.detection_error || null;
  const score = sample.evaluation?.result;

  return (
    <article className="detail">
      <div className="detail-title">
        <kbd>{sample.sample_id}</kbd>
        <span className={`status status-${sample.status}`}><UiIcon name={STATUS_ICONS[sample.status] ?? 'clock'} size={16} />{statusLabels[sample.status]}</span>
      </div>

      <h2><UiIcon name="scanEye" size={24} />{sample.question}</h2>

      <div className="sample-body">
        <div>
          <SampleImage key={imageUrl || sample.image_ref} imageRef={sample.image_ref} imageUrl={imageUrl}
            question={sample.question} unavailable={sample.metadata?.image_unavailable} />
          <RegionEvidence audit={audit} url={imageUrl} />
          {mmmu && sample.metadata.image_count > 1 && <p>Ảnh xem trước ghép từ {sample.metadata.image_count} ảnh của câu hỏi.</p>}
        </div>
        <div className="sample-content">
          {mmmu && <section className="sample-field"><h3><UiIcon name="layers" size={16} />Các lựa chọn</h3><ol type="A">
            {sample.metadata.options.map((option, index) => <li key={index}>{option}</li>)}
          </ol></section>}

          <section className="sample-field">
            <h3><UiIcon name="activity" size={16} />Câu trả lời mô hình</h3>
            <p>{sample.response ?? 'Chưa có đầu ra.'}</p>
          </section>

          <section className="sample-field">
            <h3><UiIcon name="database" size={16} />Tham chiếu</h3>
            <p>{sample.reference ?? 'Chưa có tham chiếu.'}</p>
          </section>

          {sample.evaluation && (
            <section className="sample-field">
              <h3><UiIcon name="gauge" size={16} />Kết quả chấm</h3>
              {mmmu ? (
                <p>{score.prediction ? (score.is_correct ? 'Đúng' : 'Sai') : 'Đầu ra không đúng định dạng lựa chọn.'}</p>
              ) : typeof score?.score === 'number' ? (
                <p>
                  {score.score}
                  {score.maximum ? ` / ${score.maximum}` : ''}
                </p>
              ) : (
                <pre>{JSON.stringify(score, null, 2)}</pre>
              )}
            </section>
          )}

          {!mmmu && sample.metadata && Object.keys(metadata).length > 0 && (
            <section className="sample-field">
              <h3><UiIcon name="code" size={16} />Metadata</h3>
              <pre>{JSON.stringify(metadata, null, 2)}</pre>
            </section>
          )}
        </div>
      </div>

      <><h3><UiIcon name="scanEye" size={16} />Phát hiện theo mẫu</h3>
        {audit && (
          <div className="mmhal-audit">
            {jury && (
              <div className={`jury-verdict-banner ${effectiveDetectionError ? 'is-error' : sample.verdict === 'contradicted' ? 'is-hallucinated' : 'is-clean'}`}>
                <span className={`badge ${effectiveDetectionError ? 'failed' : sample.verdict === 'contradicted' ? 'contradicted' : 'supported'}`}>
                  <UiIcon name={effectiveDetectionError ? 'xCircle' : sample.verdict === 'contradicted' ? 'triangleAlert' : 'check'} size={16} />
                  {effectiveDetectionError
                    ? 'Lỗi giám khảo phân xử (cần chạy lại)'
                    : sample.verdict === 'contradicted'
                      ? 'Kết luận Tri-Jury v1: Có ảo giác'
                      : 'Kết luận Tri-Jury v1: Không ảo giác'}
                </span>
                <span className="jury-vote-summary">
                  Phiếu: {jury.slot_labels?.v10 || 'Qwen3-VL'}={jury.votes?.v10 ? 'Ảo giác' : 'Sạch'} · {jury.slot_labels?.internvl || 'InternVL3.5'}={jury.votes?.internvl ? 'Ảo giác' : 'Sạch'}
                  {jury.tiebreaker_invoked
                    ? ` · ${jury.tiebreaker_label || 'Phân xử'}=${effectiveDetectionError ? 'Lỗi kỹ thuật' : jury.votes?.tiebreaker ? 'Ảo giác' : 'Sạch'}`
                    : ' · Đồng thuận vòng 1'}
                </span>
              </div>
            )}
            {audit.partial && !effectiveDetectionError && <p className="notice">Chỉ kiểm tra được một phần câu trả lời.</p>}
            {audit.direct && <p><strong>Phần trả lời trực tiếp:</strong> <q>{audit.direct}</q></p>}
            <p><strong>Ý chính ({mainLabels[audit.main]}):</strong> {audit.reason}</p>
            <p><strong>Quan sát trước khi đọc câu trả lời:</strong> {audit.observation}</p>
            {jury?.dissent_note && <p className="notice"><strong>Ghi chú thiểu số (1/3 giám khảo):</strong> {jury.dissent_note}</p>}
            {audit.scope_notes?.map((note) => <p className="notice" key={note}>{note}</p>)}
            {audit.focus && <p><strong>Chi tiết kiểm tra thêm:</strong> <q>{audit.focus}</q></p>}
            {audit.second_read && <p><strong>SmolVLM2 đọc ảnh:</strong> {audit.second_read}</p>}
            {audit.focus_read && <p><strong>SmolVLM2 kiểm tra chi tiết:</strong> {audit.focus_read}</p>}
            {audit.focus_check && <p><strong>Qwen3-VL kiểm tra chi tiết:</strong> {audit.focus_check}</p>}
            {!jury && (
              <p><strong>Chi tiết thị giác:</strong> {auditLabels[audit.outcome] ?? (sample.verdict === 'contradicted' ? 'Nghi có ảo giác' :
                sample.verdict === 'supported' ? 'Các chi tiết đã kiểm tra được ảnh hỗ trợ' : 'Chưa đủ bằng chứng')}</p>
            )}
          </div>
        )}
        {sample.findings.length > 0 && <p className="finding-types">{([...new Set(sample.findings.map(mmhalType).filter(Boolean))].join(' · ') || planFor(sample).tasks.map((task) => labels[task]).join(' · '))}</p>}
        {effectiveDetectionError
          ? <p className="notice error" role="alert">Lỗi kỹ thuật khi detect: {effectiveDetectionError}</p>
          : <CaseStateNotice state={state} sample={sample} />}
      </>

      {!audit?.outcome && !jury && sample.verdict === 'uncertain' && (
        <p className="notice">
          Detector chưa đủ căn cứ để kết luận. Trạng thái này không có nghĩa là ca đúng.
        </p>
      )}

      {sample.findings.length > 0 &&
        sample.findings.map((finding, index) => (
          <FindingCard
            key={`${finding.detector_id}-${index}`}
            finding={finding}
          />
        ))}
    </article>
  );
}
