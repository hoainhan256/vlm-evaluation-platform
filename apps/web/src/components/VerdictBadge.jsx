import { verdictLabels } from '../labels';

export function VerdictBadge({ verdict }) {
  if (!verdict) {
    return <span className="badge none">Chưa có kết luận</span>;
  }
  return <span className={`badge ${verdict}`}>{verdictLabels[verdict]}</span>;
}
