import {
  HALLUSION_RISK_ZONES,
  planFor,
  labels,
  mainLabels,
  auditLabels,
  mmhalType,
} from '../../../../shared/tasks.mjs';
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

const HALLUSION_RISK_LABELS = {
  high: { label: 'Nguy cơ ảo giác cao', badge: 'contradicted' },
  medium: { label: 'Nguy cơ trung bình', badge: 'uncertain' },
  low: { label: 'Nguy cơ thấp', badge: 'supported' },
  excluded: { label: 'Loại trừ / Không chấm xác suất', badge: 'neutral' },
};

const HALLUSION_CAUSE_LABELS = {
  LH: 'Ảo giác thiên lệch ngôn ngữ (LH)',
  VI: 'Ảo giác thị giác (VI)',
  Mix: 'Hỗn hợp ngôn ngữ & thị giác (Mix)',
  Correct: 'Phù hợp bằng chứng (Correct)',
  uncertain: 'Chưa xác định nguyên nhân',
};

function formatProb(value) {
  if (typeof value !== 'number' || Number.isNaN(value)) return '—';
  return `${(value * 100).toFixed(1)}%`;
}

function HallusionAuditCard({ audit }) {
  const riskMeta = HALLUSION_RISK_LABELS[audit.risk_band] ?? HALLUSION_RISK_LABELS.excluded;
  const prob = typeof audit.p_hallucination === 'number' ? audit.p_hallucination : null;
  const probPct = prob !== null ? Math.max(0, Math.min(100, Math.round(prob * 100))) : null;
  const s2 = audit.stage2_mitigation ?? null;
  const zoneMeta = s2?.risk_zone ? (HALLUSION_RISK_ZONES[s2.risk_zone] ?? { label: s2.risk_zone, tone: 'guard' }) : null;
  const signalEntries = Object.entries(audit.signals ?? {}).filter(([, v]) => v !== null && v !== undefined && v !== '');

  return (
    <div className="hallusion-audit">
      <div className={`hallusion-banner is-${audit.risk_band || 'excluded'}`}>
        <div className="hallusion-banner-main">
          <span className={`badge ${riskMeta.badge}`}>
            <UiIcon name={audit.risk_band === 'high' ? 'triangleAlert' : audit.risk_band === 'low' ? 'check' : 'scanEye'} size={16} />
            {riskMeta.label}
          </span>
          {zoneMeta && (
            <span className={`u5-zone-badge is-${zoneMeta.tone}`}>
              U5 · {zoneMeta.label}
            </span>
          )}
        </div>
        <div className="hallusion-pills">
          <span className="chip">{audit.detector_mode === 'paired_audit' ? 'Chế độ: paired_audit (D1+D2)' : 'Chế độ: single_sample (D2)'}</span>
          {audit.v0_text_only && <span className="chip">v=0 · Chỉ văn bản</span>}
          {audit.cause_prediction && (
            <span className="chip">{HALLUSION_CAUSE_LABELS[audit.cause_prediction] ?? audit.cause_prediction}</span>
          )}
        </div>
      </div>

      {audit.data_quality_flag && (
        <p className="notice hallusion-dq-alert">
          <UiIcon name="triangleAlert" size={16} />
          <strong>Cảnh báo chất lượng nguồn:</strong> <code>{audit.data_quality_flag}</code>
          {audit.data_quality_flag === 'source_label_conflict' ? ' (nhãn nguồn có dấu hiệu mâu thuẫn, cần đọc thận trọng).' : '.'}
        </p>
      )}

      {audit.degraded_mode && (
        <p className="notice">
          <strong>Chế độ rút gọn:</strong> {audit.degraded_reason || 'Không đủ tín hiệu nhiễu/xác suất nên chỉ chạy kiểm tra bất biến D1 & OCR (không bịa p_hallucination).'}
        </p>
      )}

      <div className="hallusion-prob-wrap">
        <div className="hallusion-prob-head">
          <span>Xác suất ảo giác (<code>p_hallucination</code>)</span>
          <strong>{prob !== null ? formatProb(prob) : (audit.v0_text_only ? 'Không áp dụng (v=0)' : 'Chưa chấm (rút gọn)')}</strong>
        </div>
        {probPct !== null && (
          <div className="hallusion-prob-bar" role="meter" aria-valuemin={0} aria-valuemax={100} aria-valuenow={probPct}>
            <span className={`is-${audit.risk_band || 'medium'}`} style={{ width: `${Math.max(probPct, 2)}%` }} />
          </div>
        )}
        {typeof audit.p_language_hallucination === 'number' && (
          <p className="hallusion-prob-sub">
            Xác suất thiên lệch ngôn ngữ (<code>p_language_hallucination</code>): <strong>{formatProb(audit.p_language_hallucination)}</strong>
          </p>
        )}
      </div>

      {signalEntries.length > 0 && (
        <div className="hallusion-subcard">
          <h4>Tín hiệu nhạy cảm thị giác (D2)</h4>
          <dl className="hallusion-signals">
            {signalEntries.map(([key, val]) => (
              <div key={key}>
                <dt><code>{key}</code></dt>
                <dd>{typeof val === 'number' ? val.toFixed(4) : String(val)}</dd>
              </div>
            ))}
          </dl>
        </div>
      )}

      {audit.d1_pair && (
        <div className="hallusion-subcard">
          <h4>Đối chứng cặp ảnh (D1 · <code>{audit.d1_pair.pair_key || 'pair'}</code>)</h4>
          <p>
            Trạng thái: <strong>{audit.d1_pair.verdict ?? audit.d1_pair.status ?? '—'}</strong>
            {typeof audit.d1_pair.invariant_flag === 'boolean' && (
              <> · Cờ bất biến cặp ảnh: <strong>{audit.d1_pair.invariant_flag ? 'Có bất biến đáng ngờ' : 'Không bất biến'}</strong></>
            )}
          </p>
          {audit.d1_pair.reasons?.length > 0 && (
            <ul className="hallusion-evidence-list">
              {audit.d1_pair.reasons.map((r, i) => <li key={i}>{r}</li>)}
            </ul>
          )}
        </div>
      )}

      {audit.ocr_evidence && (
        <div className="hallusion-subcard">
          <h4>Bằng chứng OCR v2</h4>
          <p>
            Trạng thái: <strong>{audit.ocr_evidence.status ?? '—'}</strong>
            {audit.ocr_evidence.verdict ? <> · Kết luận: <strong>{audit.ocr_evidence.verdict}</strong></> : null}
            {typeof audit.ocr_evidence.ocr_conflict_signal === 'number' ? (
              <> · Tín hiệu mâu thuẫn OCR: <strong>{audit.ocr_evidence.ocr_conflict_signal.toFixed(2)}</strong></>
            ) : null}
          </p>
          {audit.ocr_evidence.reasons?.length > 0 && (
            <ul className="hallusion-evidence-list">
              {audit.ocr_evidence.reasons.map((r, i) => <li key={i}>{r}</li>)}
            </ul>
          )}
          {audit.ocr_evidence.evidence_lines?.length > 0 && (
            <pre className="hallusion-ocr-lines">{audit.ocr_evidence.evidence_lines.join('\n')}</pre>
          )}
        </div>
      )}

      {s2 && (
        <div className="hallusion-subcard">
          <h4>Định tuyến giảm ảo giác Stage 2 (U5)</h4>
          <p>
            {s2.preset ? <>Preset: <code>{s2.preset}</code> · </> : null}
            Nguồn quyết định: <strong>{s2.action_source ?? '—'}</strong>
            {s2.baseline_pred || s2.verified_decision ? (
              <> · Dự đoán gốc <code>{s2.baseline_pred ?? '—'}</code> → Sau kiểm định <code>{s2.verified_decision ?? '—'}</code></>
            ) : null}
          </p>
          <p className="hallusion-s2-meta">
            {typeof s2.cal_score === 'number' && <span>Điểm hiệu chỉnh: <strong>{formatProb(s2.cal_score)}</strong></span>}
            <span>VCD: <strong>{s2.vcd_invoked ? 'Có gọi' : 'Không'}</strong></span>
            <span>PA2: <strong>{s2.pa2_invoked ? 'Có gọi' : 'Không'}</strong></span>
            {s2.ocr_evidence_tier && <span>Tầng OCR: <code>{s2.ocr_evidence_tier}</code></span>}
            {s2.guard_reason && <span>Lý do bảo vệ: <code>{s2.guard_reason}</code></span>}
          </p>
        </div>
      )}

      {audit.mitigation_routing && !s2 && (
        <div className="hallusion-subcard">
          <h4>Định tuyến Stage 1</h4>
          <pre>{JSON.stringify(audit.mitigation_routing, null, 2)}</pre>
        </div>
      )}
    </div>
  );
}

export function CaseDetail({ sample, imageUrl, detectionError }) {
  if (!sample) {
    return <p>Chưa có ca để hiển thị.</p>;
  }

  const state = caseState(sample);
  const mmmu = Array.isArray(sample.metadata?.options);
  const { mmhal_audit: audit, hallusion_audit: hallusionAudit, ...metadata } = sample.metadata ?? {};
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
            question={sample.question}
            unavailable={sample.metadata?.image_unavailable
              || ((hallusionAudit?.v0_text_only || sample.metadata?.visual_input === 0)
                ? 'Mẫu v=0 (chỉ văn bản — không có ảnh đầu vào).'
                : undefined)} />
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
        {hallusionAudit && <HallusionAuditCard audit={hallusionAudit} />}
        {sample.findings.length > 0 && <p className="finding-types">{(hallusionAudit ? labels.hallusion : ([...new Set(sample.findings.map(mmhalType).filter(Boolean))].join(' · ') || planFor(sample).tasks.map((task) => labels[task]).join(' · ')))}</p>}
        {effectiveDetectionError
          ? <p className="notice error" role="alert">Lỗi kỹ thuật khi detect: {effectiveDetectionError}</p>
          : <CaseStateNotice state={state} sample={sample} />}
      </>

      {!audit?.outcome && !jury && !hallusionAudit && sample.verdict === 'uncertain' && (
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
