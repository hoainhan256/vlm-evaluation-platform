import { VerdictBadge } from './VerdictBadge';

const TRI_JURY_IDS = new Set(['mmhal-tri-jury-v1', 'mmhal-tri-jury-api-v1']);

export function FindingCard({ finding }) {
  const isTriJury = TRI_JURY_IDS.has(finding.detector_id);
  return (
    <section className="finding">
      <div className="finding-head">
        {isTriJury && finding.verdict === 'contradicted' ? (
          <span className="badge contradicted">Có ảo giác</span>
        ) : isTriJury && finding.verdict === 'supported' ? (
          <span className="badge supported">Không ảo giác</span>
        ) : ['mmhal-visual-v5', 'mmhal-visual-v6', 'mmhal-visual-v10', 'mmhal-gemma4-vg-v1', 'mmhal-api-judge-v1'].includes(finding.detector_id) && finding.verdict === 'uncertain' ? (
          <span className="badge uncertain">Thiếu bằng chứng</span>
        ) : (
          <VerdictBadge verdict={finding.verdict} />
        )}
        <code>{finding.detector_id}</code>
      </div>
      <p className="finding-claim"><span className="finding-label">Khẳng định</span><strong>{finding.claim}</strong></p>
      {finding.evidence ? (
        <p className="finding-evidence"><span className="finding-label">Bằng chứng</span>{finding.evidence}</p>
      ) : (
        <p className="finding-evidence muted"><span className="finding-label">Bằng chứng</span>Detector chưa cung cấp bằng chứng cho khẳng định này.</p>
      )}
    </section>
  );
}
