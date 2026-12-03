export function RunPicker({ runs, value, onChange }) {
  return (
    <label className="run-select">
      Lượt chạy
      <select value={value} onChange={(event) => onChange(event.target.value)}>
        {runs.map((item) => (
          <option key={item.run_id} value={item.run_id}>
            {item.run_id} · {item.model.label}
          </option>
        ))}
      </select>
    </label>
  );
}
