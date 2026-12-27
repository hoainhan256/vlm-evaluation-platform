import { VerdictBadge } from './VerdictBadge';

export function FindingCard({ finding }) {
  return (
    <section className="finding">
      <div className="finding-head">
        <VerdictBadge verdict={finding.verdict} />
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
