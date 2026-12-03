import { VerdictBadge } from './VerdictBadge';

export function FindingCard({ finding }) {
  return (
    <section className="finding">
      <div className="finding-head">
        <VerdictBadge verdict={finding.verdict} />
        <code>{finding.detector_id}</code>
      </div>
      <p><strong>{finding.claim}</strong></p>
      {finding.evidence ? (
        <p>{finding.evidence}</p>
      ) : (
        <p className="muted">Detector chưa cung cấp bằng chứng cho khẳng định này.</p>
      )}
    </section>
  );
}
