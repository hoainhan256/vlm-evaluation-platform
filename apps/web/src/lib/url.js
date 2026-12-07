export function readUrlState(search = window.location.search) {
  const params = new URLSearchParams(search);
  return {
    runId: params.get('run') ?? '',
    caseId: params.get('case') ?? '',
    filter: params.get('verdict') ?? 'all',
  };
}

export function writeUrlState({ runId, caseId, filter }, { replace = true } = {}) {
  const params = new URLSearchParams();
  if (runId) params.set('run', runId);
  if (caseId) params.set('case', caseId);
  if (filter && filter !== 'all') params.set('verdict', filter);

  const query = params.toString();
  const url = `${window.location.pathname}${query ? `?${query}` : ''}${window.location.hash}`;
  window.history[replace ? 'replaceState' : 'pushState'](null, '', url);
}
