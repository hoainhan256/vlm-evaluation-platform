import express from 'express';

const HUB = 'https://huggingface.co';
const VIEWER = 'https://datasets-server.huggingface.co';
const IMAGE_TASKS = new Set(['image-text-to-text', 'visual-question-answering']);
const PROTOCOLS = new Set(['inference', 'yes-no', 'mmhal', 'pope', 'hallusionbench', 'mmmu-pro']);
const ROW_LIMIT = 5;
const MMHAL = 'Shengcao1006/MMHal-Bench';
const POPE = 'lmms-lab-encoder/POPE';
const HALLUSION = 'lmms-lab-encoder/HallusionBench';
const MMMU_PRO = 'MMMU/MMMU_Pro';
const MMMU_STANDARD = new Set(['standard (4 options)', 'standard (10 options)']);
const PHI4_MODEL = 'microsoft/Phi-4-multimodal-instruct';
const PHI4_REVISION = '93f923e1a7727d1c4f446756212d9d3e8fcc5d81';
const MODEL_FIELDS = ['pipeline_tag', 'library_name', 'gated', 'private', 'sha', 'siblings'];

function presetFor(dataset, split, config) {
  if (dataset === MMHAL) return { protocol: 'mmhal', columns: {
    image: 'image', question: 'question', reference: 'gt_answer', imageContent: 'image_content',
  } };
  if (dataset === POPE) return { protocol: 'pope', columns: {
    image: 'image', question: 'question', reference: 'answer',
  } };
  if (dataset === HALLUSION) return { protocol: 'hallusionbench', columns: {
    ...(split === 'non_image' ? {} : { image: 'image' }), question: 'question', reference: 'gt_answer',
  } };
  if (dataset === MMMU_PRO && split === 'test' && (MMMU_STANDARD.has(config) || config === 'vision')) {
    return { protocol: 'mmmu-pro', columns: {
      ...(config === 'vision' ? { image: 'image' } : { question: 'question' }),
      options: 'options', reference: 'answer',
    } };
  }
  return null;
}

class SourceError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

function repoId(value, kind) {
  if (typeof value !== 'string' || value.length > 240) throw new SourceError(400, 'Nhập repo ID hoặc link Hugging Face.');
  const invalid = () => new SourceError(400, 'Dùng ID dạng tổ-chức/tên-repo hoặc link Hugging Face đúng loại nguồn.');
  let id = value.trim().replace(/\/$/, '');
  if (/^https?:\/\//i.test(id)) {
    let url;
    try { url = new URL(id); } catch { throw invalid(); }
    if (url.origin !== HUB || url.username || url.password) throw invalid();
    const parts = url.pathname.replace(/^\/|\/$/g, '').split('/');
    if (kind === 'dataset' && parts.shift() !== 'datasets') throw invalid();
    if (kind === 'model' && ['datasets', 'spaces', 'collections'].includes(parts[0])) throw invalid();
    if (parts.length > 2 && !['tree', 'blob', 'resolve', 'discussions'].includes(parts[2])) throw invalid();
    id = parts.slice(0, 2).join('/');
  }
  if (!/^[\w.-]+\/[\w.-]+$/.test(id) || id.split('/').some((part) => /^\.|\.$|--|\.\./.test(part))) throw invalid();
  return id;
}

const needsAccess = (repo) => repo.gated || repo.private;
const isPinnedPhi = (id, repo) => id === PHI4_MODEL && repo.sha === PHI4_REVISION;
const modelTypes = {
  'feature-extraction': 'trích xuất vector đặc trưng (embedding)',
  'sentence-similarity': 'so sánh độ tương đồng',
  'image-classification': 'phân loại ảnh',
  'text-generation': 'sinh văn bản từ đầu vào văn bản',
};

function modelIssues(id, repo) {
  const errors = [];
  if (!isPinnedPhi(id, repo) && !IMAGE_TASKS.has(repo.pipeline_tag)) {
    const task = Object.hasOwn(modelTypes, repo.pipeline_tag) ? modelTypes[repo.pipeline_tag] : null;
    errors.push(task
      ? `Model dùng để ${task}. Benchmark này cần model nhận ảnh và câu hỏi để sinh câu trả lời.`
      : 'Model chưa khai báo tác vụ nhận ảnh và câu hỏi để sinh câu trả lời mà benchmark hỗ trợ.');
  }
  if (repo.library_name !== 'transformers') errors.push('Model chưa khai báo thư viện Transformers tương thích với worker.');
  if (Array.isArray(repo.siblings) && !repo.siblings.some(({ rfilename }) => rfilename?.endsWith('.safetensors'))) {
    errors.push('Model không có trọng số Safetensors.');
  }
  return errors;
}

function searchResult(kind, id, repo) {
  const issues = kind === 'model' ? modelIssues(id, repo) : [];
  if (needsAccess(repo)) issues.unshift('Repo cần quyền truy cập riêng.');
  return { id, ...(kind === 'model' && { task: repo.pipeline_tag ?? null }), issue: issues[0] ?? null };
}

const encodeRepo = (id) => id.split('/').map(encodeURIComponent).join('/');
const hasText = (value) => typeof value === 'string' && value.trim().length > 0;
const isImage = (value) => value && typeof value === 'object' && hasText(value.src);
const featureKind = (type) => {
  if (type?._type === 'Image') return 'image';
  if (type?._type === 'ClassLabel') return 'label';
  if (type?.dtype === 'string' || type?.dtype === 'large_string') return 'text';
  if (featureKindOfList(type)) return 'text-list';
  return 'other';
};

function featureKindOfList(type) {
  const child = Array.isArray(type) && type.length === 1 ? type[0]
    : ['List', 'Sequence', 'LargeList'].includes(type?._type) ? type.feature : null;
  return child?.dtype === 'string' || child?.dtype === 'large_string';
}

function isYesNo(value, type) {
  const label = type?._type === 'ClassLabel' && Number.isInteger(value) ? type.names?.[value] : value;
  return typeof label === 'string' && /^(yes|no)$/i.test(label.trim());
}

function validateColumns(features, rows, columns, protocol, split, config) {
  const errors = [];
  const byName = new Map(features.map(({ name, type }) => [name, type]));
  const specs = [
    ['image', 'Ảnh', 'image', isImage],
    ['question', 'Câu hỏi', 'text', hasText],
  ];
  if (protocol === 'mmmu-pro') {
    specs.length = config === 'vision' ? 1 : 0;
    if (config !== 'vision') {
      const images = features.filter(({ name, type }) => /^image_[1-7]$/.test(name) && featureKind(type) === 'image');
      if (!images.length || rows.some(({ row }) => !images.some(({ name }) => isImage(row?.[name])))) {
        errors.push('Có mẫu MMMU-Pro thiếu ảnh.');
      }
      specs.push(['question', 'Câu hỏi', 'text', hasText]);
    }
    specs.push(['options', 'Các lựa chọn', 'text', hasText],
      ['reference', 'Đáp án', 'text', (value) => /^[A-J]$/i.test(value)]);
  } else if (protocol === 'hallusionbench') {
    if (split === 'non_image') specs.shift();
    specs.push(['reference', 'Đáp án 0/1', 'text', (value) => /^(0|1)$/.test(value)]);
    for (const key of ['category', 'subcategory', 'set_id', 'figure_id', 'question_id', 'visual_input']) {
      if (!byName.has(key) || rows.some(({ row }) => !hasText(row?.[key]))) errors.push(`Thiếu trường HallusionBench ${key}.`);
    }
  } else if (protocol === 'yes-no' || protocol === 'pope') {
    const names = byName.get(columns.reference)?.names;
    if (names && (!Array.isArray(names) || names.length !== 2 || new Set(names.map((name) => String(name).trim().toLowerCase())).size !== 2
      || !names.every((name) => isYesNo(name)))) {
      errors.push('Cột ClassLabel phải khai báo đúng hai nhãn Yes và No.');
    }
    specs.push(['reference', 'Đáp án Yes/No', ['text', 'label'], isYesNo]);
    if (protocol === 'pope' && (!byName.has('category') || rows.some(({ row }) => !['random', 'popular', 'adversarial'].includes(row?.category)))) {
      errors.push('Thiếu nhóm câu hỏi Random, Popular hoặc Adversarial của POPE.');
    }
  } else if (protocol === 'mmhal') {
    specs.push(['reference', 'Đáp án tham chiếu', 'text', hasText],
      ['imageContent', 'Nhãn nội dung ảnh', 'text-list', (value) => Array.isArray(value) && value.every(hasText)]);
  }
  if (protocol === 'inference' && columns.reference) specs.push(['reference', 'Tham chiếu', 'text', hasText]);
  if (protocol === 'inference' && columns.options) {
    specs.push(['options', 'Danh sách lựa chọn', 'text-list', (v) =>
      Array.isArray(v) && v.length >= 2 && v.length <= 10 && v.every(hasText)]);
    if (rows.some(({ row }) => !/^[A-J]$/i.test(row?.[columns.reference]?.trim?.() ?? '')
      || !'ABCDEFGHIJ'.slice(0, row?.[columns.options]?.length).includes(row[columns.reference].trim().toUpperCase()))) {
      errors.push('Trắc nghiệm cần đáp án tham chiếu dạng chữ cái trong phạm vi lựa chọn.');
    }
  }
  if (protocol === 'yes-no' && (columns.pairKey || columns.figureId)) {
    const id = (v) => Number.isSafeInteger(v) || hasText(v);
    specs.push(['pairKey', 'Mã nhóm đối ứng', ['text', 'other'], id],
      ['figureId', 'Mã hình trong nhóm', ['text', 'other'], id]);
  }
  const picked = specs.map(([key]) => columns[key]).filter(hasText);
  if (new Set(picked).size !== picked.length) errors.push('Mỗi trường cần ánh xạ tới một cột riêng.');
  for (const [key, label, kinds, valid] of specs) {
    const name = columns[key];
    if (!hasText(name) || !byName.has(name)) {
      errors.push(`Chọn cột ${label.toLowerCase()} có trong split.`);
      continue;
    }
    const type = byName.get(name);
    if (![kinds].flat().includes(featureKind(type))) {
      errors.push(`Cột ${label.toLowerCase()} có kiểu dữ liệu không phù hợp.`);
      continue;
    }
    const invalid = rows.find(({ row }) => !valid(row?.[name], type));
    if (invalid) errors.push(`Dòng xem trước ${invalid.row_idx + 1} có giá trị không hợp lệ ở cột ${label.toLowerCase()}.`);
  }
  if (!rows.length) errors.push('Split không có mẫu để kiểm tra.');
  return errors;
}

export function createHuggingFaceRouter(fetchImpl = fetch) {
  const router = express.Router();

  async function load(base, path, params = {}, exact = false) {
    const url = new URL(path, base);
    for (const [key, values] of Object.entries(params)) {
      for (const value of [values].flat()) url.searchParams.append(key, value);
    }
    try {
      const response = await fetchImpl(url, { signal: AbortSignal.timeout(12_000), redirect: 'error' });
      if ([401, 403, 404].includes(response.status)) {
        if (exact) throw new SourceError(response.status === 404 ? 404 : 422,
          response.status === 404 ? 'Không tìm thấy repo này trên Hugging Face. Kiểm tra lại ID hoặc link.'
            : 'Repo này cần quyền truy cập. Hãy chọn một repo công khai.');
        throw new SourceError(422, 'Nguồn không công khai, không tồn tại hoặc chưa có dữ liệu xem trước cho split đã chọn.');
      }
      if (base === VIEWER && response.status === 501) {
        throw new SourceError(422, 'Dataset Viewer không hỗ trợ cấu trúc của bộ này. Dùng cấu hình có sẵn nếu bộ dữ liệu đã được tích hợp trong dự án.');
      }
      if (!response.ok) throw new SourceError(502, 'Hugging Face chưa trả được dữ liệu. Thử lại sau.');
      return await response.json();
    } catch (error) {
      if (error instanceof SourceError) throw error;
      throw new SourceError(502, 'Không đọc được phản hồi từ Hugging Face. Kiểm tra kết nối rồi thử lại.');
    }
  }

  async function rowsFor(dataset, config, split, revision) {
    if (dataset === MMHAL) {
      if (config !== 'default' || split !== 'test') throw new SourceError(422, 'MMHal chỉ có split default / test.');
      const sha = revision ?? (await load(HUB, `/api/datasets/${MMHAL}`, { 'expand[]': 'sha' })).sha;
      if (!/^[a-f0-9]{40}$/.test(sha)) throw new SourceError(502, 'Không xác định được phiên bản MMHal.');
      const template = await load(HUB, `/datasets/${MMHAL}/raw/${sha}/response_template.json`);
      if (!Array.isArray(template)) throw new SourceError(502, 'Tệp mẫu MMHal không hợp lệ.');
      return {
        features: [
          { name: 'image', type: { _type: 'Image' } },
          { name: 'question', type: { dtype: 'string' } },
          { name: 'gt_answer', type: { dtype: 'string' } },
          { name: 'image_content', type: [{ dtype: 'string' }] },
        ],
        rows: template.slice(0, ROW_LIMIT).map((row, row_idx) => ({ row_idx, row: { ...row, image: { src: row.image_src } } })),
        num_rows_total: template.length,
      };
    }
    const info = await load(VIEWER, '/rows', { dataset, config, split, offset: '0', length: String(ROW_LIMIT) });
    if (!Array.isArray(info.features) || !Array.isArray(info.rows)) {
      throw new SourceError(502, 'Hugging Face chưa trả được cấu trúc của split.');
    }
    return info;
  }

  const route = (handler) => async (request, response) => {
    try {
      response.json(await handler(request));
    } catch (error) {
      if (!(error instanceof SourceError)) throw error;
      response.status(error.status).json({ error: error.message });
    }
  };

  router.get('/search', route(async ({ query }) => {
    const { kind, q } = query;
    if (!['model', 'dataset'].includes(kind) || !hasText(q) || q.length > 240) {
      throw new SourceError(400, 'Nhập tên, ID hoặc link Hugging Face, tối đa 240 ký tự.');
    }
    const term = q.trim();
    const endpoint = `/api/${kind}s`;
    if (term.includes('/')) {
      const id = repoId(term, kind);
      const fields = kind === 'model' ? MODEL_FIELDS : ['gated', 'private'];
      const repo = await load(HUB, `${endpoint}/${encodeRepo(id)}`, { 'expand[]': fields }, true);
      const result = searchResult(kind, repo.id ?? id, repo);
      return { repos: [result.id], results: [result], exact: true };
    }
    const fields = kind === 'model' ? MODEL_FIELDS : ['gated', 'private'];
    const params = { limit: '24', sort: 'downloads', direction: '-1', 'expand[]': fields };
    const variants = new Set([term, term.replace(/\s+/g, '-'), term.replace(/\s+/g, '')]);
    let repos = [];
    for (const search of variants) {
      repos = await load(HUB, endpoint, { ...params, search });
      if (!Array.isArray(repos)) throw new SourceError(502, 'Không đọc được danh mục Hugging Face.');
      if (repos.length) break;
    }
    const results = repos.filter(({ id }) => hasText(id)).map((repo) => searchResult(kind, repo.id, repo));
    results.sort((a, b) => Number(Boolean(a.issue)) - Number(Boolean(b.issue)));
    const top = results.slice(0, 12);
    return { repos: top.map(({ id }) => id), results: top, exact: false };
  }));

  router.get('/splits', route(async ({ query }) => {
    const dataset = repoId(query.dataset, 'dataset');
    if (dataset === MMHAL) return { dataset, splits: [{ config: 'default', split: 'test' }] };
    const data = await load(VIEWER, '/splits', { dataset });
    const splits = (data.splits || []).filter(({ config, split }) => hasText(config) && hasText(split))
      .map(({ config, split }) => ({ config, split }));
    if (!splits.length) throw new SourceError(422, 'Dataset chưa có split trong Dataset Viewer. Dùng cấu hình sẵn nếu dự án đã hỗ trợ bộ này.');
    return { dataset, splits };
  }));

  router.get('/preview', route(async ({ query }) => {
    const dataset = repoId(query.dataset, 'dataset');
    if (![query.config, query.split].every((value) => hasText(value) && value.length <= 160)) {
      throw new SourceError(400, 'Chọn cấu hình và split của dataset.');
    }
    const data = await rowsFor(dataset, query.config, query.split);
    return {
      columns: data.features.map(({ name, type }) => ({ name, kind: featureKind(type) })),
      rowsChecked: data.rows.length, preset: presetFor(dataset, query.split, query.config),
    };
  }));

  async function checkSources(body) {
    const model = repoId(body?.model, 'model');
    const dataset = repoId(body?.dataset, 'dataset');
    const { config, split, protocol, columns } = body;
    if (![config, split].every((value) => hasText(value) && value.length <= 160)
      || !PROTOCOLS.has(protocol) || !columns || typeof columns !== 'object' || Array.isArray(columns)) {
      throw new SourceError(400, 'Chọn split, giao thức chấm và các cột dữ liệu.');
    }
    const preset = presetFor(dataset, split, config);
    if (dataset === MMMU_PRO && (protocol !== 'mmmu-pro' || !preset)) {
      throw new SourceError(422, 'MMMU-Pro cần split test và giao thức chấm trắc nghiệm của dataset.');
    }
    if (['pope', 'hallusionbench', 'mmmu-pro'].includes(protocol) && (preset?.protocol !== protocol
        || Object.entries(preset.columns).some(([key, value]) => columns[key] !== value))) {
      throw new SourceError(422, 'Giao thức này cần nguồn và ánh xạ cột của bộ dữ liệu cấu hình sẵn.');
    }
    const [m, d] = await Promise.all([
      load(HUB, `/api/models/${encodeRepo(model)}`, { 'expand[]': MODEL_FIELDS }),
      load(HUB, `/api/datasets/${encodeRepo(dataset)}`, { 'expand[]': ['sha', 'gated', 'private'] }),
    ]);
    if (needsAccess(m) || needsAccess(d)) {
      throw new SourceError(422, 'Model hoặc dataset cần quyền truy cập riêng. Chọn nguồn Hub công khai.');
    }
    const preview = await rowsFor(dataset, config, split, d.sha);
    const errors = validateColumns(preview.features, preview.rows, columns, protocol, split, config);
    const phi = isPinnedPhi(model, m);
    errors.unshift(...modelIssues(model, m));
    if (phi && protocol === 'hallusionbench' && split === 'non_image') {
      errors.unshift('Adapter Phi-4 của dự án cần ảnh. Chọn split image hoặc model khác.');
    }
    if (phi && protocol === 'mmmu-pro' && config !== 'vision') {
      errors.unshift('MMMU-Pro Standard có mẫu nhiều ảnh. Chọn một model có adapter hỗ trợ nhiều ảnh.');
    }
    if (![m.sha, d.sha].every((value) => typeof value === 'string' && /^[a-f0-9]{40}$/.test(value))) {
      errors.unshift('Không xác định được phiên bản model hoặc dataset trên Hub.');
    }
    return {
      compatible: !errors.length, errors, rowsChecked: preview.rows.length,
      total: Number.isSafeInteger(preview.num_rows_total) ? preview.num_rows_total : null,
      model: { id: model, revision: m.sha, task: m.pipeline_tag, library: m.library_name, ...(phi && { adapter: 'phi4' }) },
      dataset: { id: dataset, revision: d.sha, config, split }, protocol,
    };
  }

  router.post('/check', route(({ body }) => checkSources(body)));
  router.checkSources = checkSources;
  return router;
}
