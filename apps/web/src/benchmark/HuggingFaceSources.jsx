import { useEffect, useState } from 'react';

const PROTOCOLS = [
  ['yes-no', 'Có / Không (Yes/No)'],
  ['mmhal', 'Câu hỏi mở theo rubric MMHal'],
  ['inference', 'Chỉ suy luận'],
];
const PRESETS = {
  model: [
    ['HuggingFaceTB/SmolVLM2-500M-Video-Instruct', 'SmolVLM2 500M'],
    ['HuggingFaceTB/SmolVLM2-2.2B-Instruct', 'SmolVLM2 2.2B'],
    ['Qwen/Qwen3-VL-4B-Instruct', 'Qwen3-VL 4B'],
    ['microsoft/Phi-4-multimodal-instruct', 'Phi-4 Multimodal'],
  ],
  dataset: [
    ['Shengcao1006/MMHal-Bench', 'MMHal-Bench'],
    ['lmms-lab-encoder/POPE', 'POPE'],
    ['lmms-lab-encoder/HallusionBench', 'HallusionBench'],
  ],
};
const PRESET_PROTOCOLS = { mmhal: 'Rubric MMHal (nhập điểm GPT-6)',
  pope: 'POPE · Accuracy, F1 và các nhóm câu hỏi',
  hallusionbench: 'HallusionBench · chấm theo quy tắc của dự án' };

function RepositoryField({ kind, label, value, onChange, backend, disabled }) {
  const [matches, setMatches] = useState([]);
  const [searching, setSearching] = useState(false);
  const [message, setMessage] = useState('');
  const id = `hf-${kind}`;

  async function search() {
    setSearching(true);
    setMatches([]);
    setMessage('');
    try {
      const { repos } = await backend.searchHub(kind, value.trim());
      setMatches(repos);
      if (!repos.length) setMessage('Không tìm thấy repo phù hợp.');
    } catch (error) {
      setMessage(error.message);
    } finally {
      setSearching(false);
    }
  }

  return (
    <div className="field">
      <label htmlFor={id}>{label}</label>
      <div className="hub-search">
        {PRESETS[kind].map(([repo, name]) => (
          <button type="button" className="secondary" key={repo} aria-pressed={value === repo}
            disabled={disabled || searching} onClick={() => { setMatches([]); setMessage(''); onChange(repo); }}>{name}</button>
        ))}
      </div>
      <div className="hub-search">
        <input id={id} value={value} disabled={disabled || searching} placeholder="Tên, repo ID hoặc link"
          onChange={(event) => { setMatches([]); setMessage(''); onChange(event.target.value); }} />
        <button type="button" className="secondary" disabled={disabled || searching || !value.trim()} onClick={search}>
          {searching ? 'Đang tìm…' : 'Tìm trên Hub'}
        </button>
      </div>
      {message && <span role="status" className="field-hint">{message}</span>}
      {matches.length > 0 && (
        <select aria-label={`Kết quả tìm ${label}`} value="" disabled={disabled}
          onChange={(event) => { onChange(event.target.value); setMatches([]); }}>
          <option value="">Chọn kết quả tìm kiếm</option>
          {matches.map((repo) => <option key={repo} value={repo}>{repo}</option>)}
        </select>
      )}
    </div>
  );
}

export function HuggingFaceSources({ backend, onCreated }) {
  const [model, setModel] = useState('');
  const [dataset, setDataset] = useState('');
  const [splits, setSplits] = useState([]);
  const [selected, setSelected] = useState('');
  const [preview, setPreview] = useState(null);
  const [protocol, setProtocol] = useState('yes-no');
  const [mapping, setMapping] = useState({});
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [execution, setExecution] = useState('local');
  const [count, setCount] = useState('5');
  const [startRow, setStartRow] = useState('1');
  const [availability, setAvailability] = useState(null);
  useEffect(() => {
    let active = true;
    backend.getHubExecution().then((value) => { if (active) setAvailability(value); })
      .catch(() => { if (active) setAvailability({ local: false, kaggle: false }); });
    return () => { active = false; };
  }, [backend]);
  const split = selected ? splits[Number(selected)] : null;
  const offset = Number(startRow) - 1;
  const validStart = Number.isInteger(offset) && offset >= 0 && offset <= 1_000_000
    && (result?.total == null || offset < result.total);
  const configuredLimit = availability?.max_samples ?? 100;
  const limit = Math.min(configuredLimit, result?.total == null ? configuredLimit : result.total - (validStart ? offset : 0));
  const validCount = Number.isInteger(Number(count)) && Number(count) >= 1 && Number(count) <= limit;
  const phiLocalUnavailable = result?.model.adapter === 'phi4' && execution === 'local' && !availability?.phi4_local;

  function resetResult() {
    setResult(null);
    setError('');
  }

  function chooseDataset(value) {
    setDataset(value);
    setSplits([]);
    setSelected('');
    setPreview(null);
    setMapping({});
    setProtocol('yes-no');
    setStartRow('1');
    resetResult();
  }

  async function runStep(name, action) {
    resetResult();
    setBusy(name);
    try {
      await action();
    } catch (failure) {
      setError(failure.message);
    } finally {
      setBusy('');
    }
  }

  function loadSplits() {
    setSplits([]);
    setSelected('');
    setPreview(null);
    setMapping({});
    runStep('Đang lấy split…', async () => {
      setSplits((await backend.getHubSplits(dataset)).splits);
    });
  }

  async function chooseSplit(value) {
    setSelected(value);
    setPreview(null);
    setMapping({});
    resetResult();
    if (!value) return;
    const { config, split } = splits[Number(value)];
    await runStep('Đang đọc các cột…', async () => {
      const data = await backend.previewHub(dataset, config, split);
      setPreview(data);
      setProtocol(data.preset?.protocol ?? 'yes-no');
      setMapping(data.preset?.columns ?? Object.fromEntries(
        [['image', ['image']], ['question', ['question', 'query']], ['reference', ['answer', 'label']]]
          .map(([key, candidates]) => [key, candidates.find((name) => data.columns.some((column) => column.name === name))])
          .filter(([, name]) => name),
      ));
    });
  }

  function check(event) {
    event.preventDefault();
    if (!split || !preview || busy) return;
    runStep('Đang kiểm tra tương thích…', async () => {
      setResult(await backend.checkHub({ model, dataset, ...split, protocol, columns: mapping }));
    });
  }

  function start() {
    if (busy || !result?.compatible || !availability?.[execution] || phiLocalUnavailable || !validStart || !validCount) return;
    const verified = result;
    // Keep the checked revisions visible if job creation returns a recoverable error.
    setBusy('Đang tạo lượt chạy…');
    setError('');
    backend.createHubJob({
      model, dataset, ...split, protocol, columns: mapping, execution, count: Number(count), offset,
      model_revision: verified.model.revision, dataset_revision: verified.dataset.revision,
    }).then(onCreated).catch((failure) => setError(failure.message)).finally(() => setBusy(''));
  }

  const fields = [
    ['image', 'Cột ảnh', ['image']],
    ['question', 'Cột câu hỏi', ['text']],
  ];
  if (protocol === 'yes-no') fields.push(['reference', 'Cột nhãn Yes/No', ['text', 'label']]);
  if (protocol === 'mmhal') fields.push(['reference', 'Cột đáp án tham chiếu', ['text']],
    ['imageContent', 'Cột nhãn nội dung ảnh', ['text-list']]);

  return (
    <form className="panel hub-sources" onSubmit={check}>
      <h2>Nguồn Hugging Face</h2>
      <p className="panel-help">Kiểm tra repo, split và các cột trước khi chuyển sang bước chạy.</p>
      <RepositoryField kind="model" label="Model" value={model} backend={backend} disabled={Boolean(busy)}
        onChange={(value) => { setModel(value); resetResult(); }} />
      <RepositoryField kind="dataset" label="Dataset" value={dataset} backend={backend} disabled={Boolean(busy)}
        onChange={chooseDataset} />
      <button type="button" className="secondary" disabled={Boolean(busy) || !dataset.trim()} onClick={loadSplits}>Lấy danh sách split</button>
      {splits.length > 0 && (
        <label className="field">Cấu hình / split
          <select value={selected} disabled={Boolean(busy)} onChange={(event) => chooseSplit(event.target.value)}>
            <option value="">Chọn split</option>
            {splits.map(({ config, split }, index) => <option key={JSON.stringify([config, split])} value={index}>{config} / {split}</option>)}
          </select>
        </label>
      )}
      {preview && (
        <>
          <p className="panel-help">Đã đọc {preview.rowsChecked} mẫu xem trước và {preview.columns.length} cột.</p>
          {preview.preset ? <p className="panel-help">Giao thức đã chọn · {PRESET_PROTOCOLS[protocol]}</p> : <label className="field">Giao thức
            <select value={protocol} disabled={Boolean(busy)}
              onChange={(event) => { setProtocol(event.target.value); setMapping(({ image, question }) => ({ image, question })); resetResult(); }}>
              {PROTOCOLS.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
            </select>
          </label>}
          {!preview.preset && <div className="field-row">
            {fields.map(([key, label, kinds]) => {
              const available = preview.columns.filter(({ kind }) => kinds.includes(kind));
              return (
                <label className="field" key={key}>{label}
                  <select value={mapping[key] || ''} disabled={Boolean(busy)} onChange={(event) => {
                    setMapping({ ...mapping, [key]: event.target.value });
                    resetResult();
                  }}>
                    <option value="">{available.length ? 'Chọn cột' : 'Không có cột phù hợp'}</option>
                    {available.map(({ name }) => <option key={name} value={name}>{name}</option>)}
                  </select>
                </label>
              );
            })}
          </div>}
          <button type="submit" className="primary" disabled={Boolean(busy) || !model.trim()}>Kiểm tra tương thích</button>
        </>
      )}
      {busy && <p role="status">{busy}</p>}
      {error && <p className="notice notice-error" role="alert">{error}</p>}
      {result?.compatible && (
        <div className="hub-sources">
          <strong>Tương thích sơ bộ trên {result.rowsChecked} mẫu xem trước</strong>
          <p className="panel-help">Model <code>{result.model.revision}</code></p>
          <p className="panel-help">Dataset <code>{result.dataset.revision}</code></p>
          <div className="field-row">
            <label className="field">Nơi chạy
              <select value={execution} disabled={Boolean(busy)} onChange={(event) => setExecution(event.target.value)}>
                <option value="local">Local</option>
                <option value="kaggle" disabled={!availability?.kaggle}>Kaggle</option>
              </select>
            </label>
            <label className="field">Vị trí bắt đầu (từ 1)
              <input type="number" min="1" max={result.total ?? 1_000_001} value={startRow} disabled={Boolean(busy)}
                onChange={(event) => setStartRow(event.target.value)} />
            </label>
            <label className="field">Số mẫu
              <input type="number" min="1" max={limit} value={count} disabled={Boolean(busy)}
                onChange={(event) => setCount(event.target.value)} />
            </label>
          </div>
          {!availability?.kaggle && <p className="panel-help">Kaggle cần MongoDB và cấu hình tài khoản trên backend.</p>}
          {phiLocalUnavailable && <p className="panel-help">Chọn Kaggle hoặc cài môi trường Python dành cho Phi-4 theo README.</p>}
          {availability?.local === false && <p className="panel-help">Backend chưa sẵn sàng để chạy nguồn Hub.</p>}
          {!validStart && <p className="field-error" role="alert">Vị trí bắt đầu phải nằm trong split.</p>}
          {!validCount && <p className="field-error" role="alert">Chọn từ 1 đến {limit} mẫu.</p>}
          {result.total != null && result.total <= configuredLimit && (
            <button type="button" className="secondary" disabled={Boolean(busy)}
              onClick={() => { setStartRow('1'); setCount(String(result.total)); }}>
              Chọn toàn bộ split ({result.total} mẫu)
            </button>
          )}
          <button type="button" className="primary" disabled={Boolean(busy) || !availability?.[execution] || phiLocalUnavailable || !validStart || !validCount}
            onClick={start}>Bắt đầu chạy</button>
        </div>
      )}
      {result && !result.compatible && (
        <div className="notice notice-error" role="alert">
          <strong>Cấu hình chưa hợp lệ</strong>
          <ul>{result.errors.map((reason) => <li key={reason}>{reason}</li>)}</ul>
        </div>
      )}
    </form>
  );
}
