import { CASE_FILTERS, filterCases, summarizeCases } from '../lib/cases';
import { verdictShort } from '../labels';
import { UiIcon } from './UiIcon.jsx';
import { HelpTooltip } from './HelpTooltip.jsx';
import { TOOLTIPS } from '../lib/tooltips.js';

const VERDICT_ICONS = { contradicted: 'triangleAlert', supported: 'check', uncertain: 'clock' };

export function CaseList({ cases, filter, onFilterChange, caseId, onSelect }) {
  const visible = filterCases(cases, filter);
  const summary = summarizeCases(cases);

  return (
    <nav aria-label="Danh sách ca">
      <div className="case-filters" role="group" aria-label="Lọc theo kết luận">
        {CASE_FILTERS.map((item) => {
          const count = item.id === 'all' ? summary.total : summary[item.id] ?? 0;
          return (
            <button
              type="button"
              key={item.id}
              aria-pressed={filter === item.id}
              onClick={() => onFilterChange(item.id)}
            >
              {item.id === 'uncertain' && cases.some((s) => s.metadata?.mmhal_audit?.outcome) ? 'Thiếu dữ kiện hoặc từ chối' : item.label} <span>{count}</span>
            </button>
          );
        })}
      </div>

      <div className="case-list-head">
        <h2>Ca ({visible.length})</h2>
        <HelpTooltip {...TOOLTIPS.caseFilters} />
      </div>
      {visible.length === 0 && <p className="muted">Không có ca khớp bộ lọc.</p>}

      {visible.map((item) => (
        <button
          type="button"
          key={item.sample_id}
          onClick={() => onSelect(item.sample_id)}
          aria-pressed={item.sample_id === caseId}
        >
          <span className="case-line">
            <strong>{item.sample_id}</strong>
            {item.verdict && (
              <span className={`badge ${item.verdict}`} title={verdictShort[item.verdict]}>
                <UiIcon name={VERDICT_ICONS[item.verdict]} size={16} />{verdictShort[item.verdict]}
              </span>
            )}
          </span>
          <span>{item.question}</span>
        </button>
      ))}
    </nav>
  );
}
