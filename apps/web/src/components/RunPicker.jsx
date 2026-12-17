export function RunPicker({ runs, value, onChange }) {
  return (
    <label className="run-select">
      Lượt chạy
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        {runs.map((item) => (
          <option key={item.run_id} value={item.run_id}>
            {item.dataset.label} · {item.model.label} · {item.progress.outputs}/{item.progress.requested} mẫu · {item.run_id}
          </option>
        ))}
      </select>
    </label>
  );
}
