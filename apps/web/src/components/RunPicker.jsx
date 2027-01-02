import { classifyRunArchitecture } from '../../../../shared/tasks.mjs';
import { HelpTooltip } from './HelpTooltip.jsx';
import { TOOLTIPS } from '../lib/tooltips.js';

function optionText(item) {
  const arch = item.architecture ?? classifyRunArchitecture(item);
  return `[${arch.short}] ${item.dataset.label} · ${item.model.label} · ${item.progress.outputs}/${item.progress.requested} mẫu · ${item.run_id}`;
}

export function RunPicker({ runs, value, onChange }) {
  const triJuryRuns = runs.filter((item) => (item.architecture ?? classifyRunArchitecture(item)).group === 'tri-jury');
  const hallusionRuns = runs.filter((item) => (item.architecture ?? classifyRunArchitecture(item)).group === 'hallusion');
  const legacyRuns = runs.filter((item) => {
    const group = (item.architecture ?? classifyRunArchitecture(item)).group;
    return group !== 'tri-jury' && group !== 'hallusion';
  });

  return (
    <div className="run-select">
      <span className="field-label-row">
        <label htmlFor="run-picker-select">Lượt chạy</label>
        <HelpTooltip {...TOOLTIPS.runPicker} tone="dark" />
      </span>
      <select id="run-picker-select" value={value} onChange={(event) => onChange(event.target.value)}>
        {triJuryRuns.length > 0 && (
          <optgroup label={`Tri-Jury v1 · Câu hỏi mở có ảnh (${triJuryRuns.length})`}>
            {triJuryRuns.map((item) => (
              <option key={item.run_id} value={item.run_id}>{optionText(item)}</option>
            ))}
          </optgroup>
        )}
        {hallusionRuns.length > 0 && (
          <optgroup label={`HallusionBench · Cặp ảnh nhị phân (${hallusionRuns.length})`}>
            {hallusionRuns.map((item) => (
              <option key={item.run_id} value={item.run_id}>{optionText(item)}</option>
            ))}
          </optgroup>
        )}
        {legacyRuns.length > 0 && (
          <optgroup label={`Protocol tasks-v1 · Trắc nghiệm / Nhị phân đơn (${legacyRuns.length})`}>
            {legacyRuns.map((item) => (
              <option key={item.run_id} value={item.run_id}>{optionText(item)}</option>
            ))}
          </optgroup>
        )}
      </select>
    </div>
  );
}
