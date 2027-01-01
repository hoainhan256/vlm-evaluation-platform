export const VERDICT_PRIORITY = ['contradicted', 'uncertain', 'supported'];

const TRI_JURY_DETECTORS = new Set(['mmhal-tri-jury-v1', 'mmhal-tri-jury-api-v1', 'mmhal-tri-jury-cloud-v1']);

export function isTriJurySample(sample) {
  if (!sample) return false;
  if (sample.metadata?.mmhal_audit?.jury) return true;
  return (sample.findings ?? []).some((item) => TRI_JURY_DETECTORS.has(item.detector_id));
}

export function isTriJuryCases(cases) {
  return Array.isArray(cases) && cases.some(isTriJurySample);
}

export function triJuryError(sample) {
  const audit = sample?.metadata?.mmhal_audit;
  const jury = audit?.jury;
  if (!jury) return null;
  if (jury.route === 'tie_break_error' || jury.route === 'stage1_error' || audit.outcome === 'error') {
    return audit.errors?.[0] || 'Giám khảo phân xử gặp lỗi kỹ thuật.';
  }
  if (
    jury.tiebreaker_invoked
    && !jury.final_flag
    && Array.isArray(audit.errors)
    && audit.errors.some((msg) => /^gemma4:/i.test(String(msg)))
  ) {
    return audit.errors.find((msg) => /^gemma4:/i.test(String(msg))) || audit.errors[0];
  }
  return null;
}

export function caseVerdict(sample) {
  if (triJuryError(sample)) return null;
  const jury = sample?.metadata?.mmhal_audit?.jury;
  if (jury && typeof jury.final_flag === 'boolean') {
    return jury.final_flag ? 'contradicted' : 'supported';
  }
  const verdicts = new Set((sample.findings ?? []).map((item) => item.verdict));
  return VERDICT_PRIORITY.find((verdict) => verdicts.has(verdict)) ?? null;
}

export function toCase(sample) {
  const findings = sample.findings ?? [];
  const detection_error = triJuryError(sample);
  return {
    ...sample,
    findings: detection_error ? [] : findings,
    detection_error,
    verdict: caseVerdict(sample),
  };
}

export function caseState(sample) {
  if (sample.status === 'failed' || sample.error || sample.detection_error) return 'failed';
  if (sample.status === 'queued' || sample.status === 'running') return 'pending';
  if (!sample.response) return 'no-response';
  if (!sample.verdict && (sample.findings ?? []).length === 0) return 'no-findings';
  return 'decided';
}

export const CASE_FILTERS = [
  { id: 'all', label: 'Tất cả', match: () => true },
  {
    id: 'contradicted',
    label: 'Mâu thuẫn',
    binaryLabel: 'Có ảo giác',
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
    binaryLabel: 'Không ảo giác',
    match: (item) => item.verdict === 'supported',
  },
  {
    id: 'unchecked',
    label: 'Chưa kiểm tra',
    match: (item) =>
      !item.verdict && item.findings.length === 0 && item.status !== 'failed' && !item.error && !item.detection_error,
  },
  {
    id: 'failed',
    label: 'Lỗi kỹ thuật',
    match: (item) => item.status === 'failed' || Boolean(item.error) || Boolean(item.detection_error),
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
        !item.verdict && item.findings.length === 0 && item.status !== 'failed' && !item.error && !item.detection_error,
    ),
    failed: count((item) => item.status === 'failed' || Boolean(item.error) || Boolean(item.detection_error)),
  };
}

export function pickDefaultCase(cases) {
  return (
    cases.find((item) => item.verdict === 'contradicted')?.sample_id ??
    cases.find((item) => item.verdict === 'uncertain')?.sample_id ??
    cases.find((item) => item.detection_error)?.sample_id ??
    cases[0]?.sample_id ??
    ''
  );
}
