export const VERDICT_PRIORITY = ['contradicted', 'uncertain', 'supported'];

export function caseVerdict(sample) {
  const verdicts = new Set((sample.findings ?? []).map((item) => item.verdict));
  return VERDICT_PRIORITY.find((verdict) => verdicts.has(verdict)) ?? null;
}

export function toCase(sample) {
  const findings = sample.findings ?? [];
  return {
    ...sample,
    findings,
    verdict: caseVerdict(sample),
  };
}

export function caseState(sample) {
  if (sample.status === 'failed' || sample.error) return 'failed';
  if (sample.status === 'queued' || sample.status === 'running') return 'pending';
  if (!sample.response) return 'no-response';
  if ((sample.findings ?? []).length === 0) return 'no-findings';
  return 'decided';
}

export const CASE_FILTERS = [
  { id: 'all', label: 'Tất cả', match: () => true },
  {
    id: 'contradicted',
    label: 'Mâu thuẫn',
    match: (item) => item.verdict === 'contradicted',
  },
  {
    id: 'uncertain',
    label: 'Chưa kết luận',
    match: (item) => item.verdict === 'uncertain',
  },
  {
    id: 'supported',
    label: 'Hỗ trợ',
    match: (item) => item.verdict === 'supported',
  },
  {
    id: 'unchecked',
    label: 'Chưa kiểm tra',
    match: (item) =>
      item.findings.length === 0 && item.status !== 'failed' && !item.error,
  },
  {
    id: 'failed',
    label: 'Lỗi kỹ thuật',
    match: (item) => item.status === 'failed' || Boolean(item.error),
  },
];

export function filterCases(cases, filterId) {
  const filter = CASE_FILTERS.find((item) => item.id === filterId) ?? CASE_FILTERS[0];
  return cases.filter(filter.match);
}

export function summarizeCases(cases) {
  const count = (predicate) => cases.filter(predicate).length;
  return {
    total: cases.length,
    contradicted: count((item) => item.verdict === 'contradicted'),
    uncertain: count((item) => item.verdict === 'uncertain'),
    supported: count((item) => item.verdict === 'supported'),
    unchecked: count(
      (item) =>
        item.findings.length === 0 && item.status !== 'failed' && !item.error,
    ),
    failed: count((item) => item.status === 'failed' || Boolean(item.error)),
  };
}

export function pickDefaultCase(cases) {
  return (
    cases.find((item) => item.verdict === 'contradicted')?.sample_id ??
    cases.find((item) => item.verdict === 'uncertain')?.sample_id ??
    cases[0]?.sample_id ??
    ''
  );
}
