import { HelpTooltip } from './HelpTooltip.jsx';
import { TOOLTIPS } from '../lib/tooltips.js';

export function RunPicker({ runs, value, onChange }) {
  return (
    <div className="run-select">
      <span className="field-label-row">
        <label htmlFor="run-picker-select">Lượt chạy</label>
        <HelpTooltip {...TOOLTIPS.runPicker} tone="dark" />
      </span>
      <select id="run-picker-select" value={value} onChange={(event) => onChange(event.target.value)}>
        {runs.map((item) => (
          <option key={item.run_id} value={item.run_id}>
            {item.dataset.label} · {item.model.label} · {item.progress.outputs}/{item.progress.requested} mẫu · {item.run_id}
          </option>
        ))}
      </select>
    </div>
  );
}
