import { CASE_FILTERS, filterCases, isTriJuryCases, summarizeCases } from '../lib/cases';
import { verdictShort } from '../labels';
import { UiIcon } from './UiIcon.jsx';
import { HelpTooltip } from './HelpTooltip.jsx';
import { TOOLTIPS } from '../lib/tooltips.js';

const VERDICT_ICONS = { contradicted: 'triangleAlert', supported: 'check', uncertain: 'clock' };
const BINARY_SHORT = { contradicted: 'Có ảo giác', supported: 'Không ảo giác' };

export function CaseList({ cases, filter, onFilterChange, caseId, onSelect }) {
  const binary = isTriJuryCases(cases);
  const visible = filterCases(cases, filter);
  const summary = summarizeCases(cases);
  const filters = CASE_FILTERS.filter((item) => !(binary && item.id === 'uncertain' && summary.uncertain === 0));

  function filterLabel(item) {
    if (binary && item.binaryLabel) return item.binaryLabel;
    if (item.id === 'uncertain' && cases.some((s) => s.metadata?.mmhal_audit?.outcome)) {
      return 'Thiếu dữ kiện hoặc từ chối';
    }
    return item.label;
  }

  return (
    <nav aria-label="Danh sách ca">
      <div className="case-filters" role="group" aria-label="Lọc theo kết luận">
        {filters.map((item) => {
          const count = item.id === 'all' ? summary.total : summary[item.id] ?? 0;
          return (
            <button
              type="button"
              key={item.id}
              aria-pressed={filter === item.id}
              onClick={() => onFilterChange(item.id)}
            >
              {filterLabel(item)} <span>{count}</span>
            </button>
          );
        })}
      </div>

      <div className="case-list-head">
        <h2>Ca ({visible.length})</h2>
        <HelpTooltip {...TOOLTIPS.caseFilters} />
      </div>
      {visible.length === 0 && <p className="muted">Không có ca khớp bộ lọc.</p>}

      {visible.map((item) => {
        const badgeText = binary ? (BINARY_SHORT[item.verdict] ?? verdictShort[item.verdict]) : verdictShort[item.verdict];
        return (
          <button
            type="button"
            key={item.sample_id}
            onClick={() => onSelect(item.sample_id)}
            aria-pressed={item.sample_id === caseId}
          >
            <span className="case-line">
              <strong>{item.sample_id}</strong>
              {item.verdict ? (
                <span className={`badge ${item.verdict}`} title={badgeText}>
                  <UiIcon name={VERDICT_ICONS[item.verdict]} size={16} />{badgeText}
                </span>
              ) : item.detection_error ? (
                <span className="badge failed" title={item.detection_error}>
                  <UiIcon name="xCircle" size={16} />Lỗi kỹ thuật
                </span>
              ) : null}
            </span>
            <span>{item.question}</span>
          </button>
        );
      })}
    </nav>
  );
}
