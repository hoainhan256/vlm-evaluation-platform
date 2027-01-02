import { classifyRunArchitecture } from '../../../../shared/tasks.mjs';
import { HelpTooltip } from './HelpTooltip.jsx';
import { TOOLTIPS } from '../lib/tooltips.js';
import { hasDetectHistory } from './RunHistoryHub.jsx';

function detectOptionText(item) {
  const arch = item.architecture ?? classifyRunArchitecture(item);
  return `[${arch.short}] ${item.dataset.label} · ${item.model.label} · ${item.progress.outputs}/${item.progress.requested} mẫu · ${item.run_id}`;
}

function benchmarkOptionText(item) {
  const statusTag = item.benchmark ? 'Benchmark · Đã chấm điểm' : 'Benchmark · Chưa Detect';
  return `[${statusTag}] ${item.dataset.label} · ${item.model.label} · ${item.progress.outputs}/${item.progress.requested} mẫu · ${item.run_id}`;
}

export function RunPicker({ runs, value, onChange }) {
  const detectedRuns = runs.filter(hasDetectHistory);
  const benchmarkReadyRuns = runs.filter((item) => !hasDetectHistory(item));

  return (
    <div className="run-select">
      <span className="field-label-row">
        <label htmlFor="run-picker-select">Lượt chạy</label>
        <HelpTooltip {...TOOLTIPS.runPicker} tone="dark" />
      </span>
      <select id="run-picker-select" value={value} onChange={(event) => onChange(event.target.value)}>
        {detectedRuns.length > 0 && (
          <optgroup label={`Lịch sử chạy Detect · Đã có kết quả (${detectedRuns.length})`}>
            {detectedRuns.map((item) => (
              <option key={item.run_id} value={item.run_id}>{detectOptionText(item)}</option>
            ))}
          </optgroup>
        )}
        {benchmarkReadyRuns.length > 0 && (
          <optgroup label={`Lịch sử Benchmark · Chưa Detect / Sẵn sàng (${benchmarkReadyRuns.length})`}>
            {benchmarkReadyRuns.map((item) => (
              <option key={item.run_id} value={item.run_id}>{benchmarkOptionText(item)}</option>
            ))}
          </optgroup>
        )}
      </select>
    </div>
  );
}
