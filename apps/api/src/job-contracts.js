
const JOB_KINDS = ['infer', 'evaluate', 'detect'];

const JOB_STATUSES = [
  'queued',
  'running',
  'completed',
  'failed',
];

export function validateCreateJob(payload) {
  if (
    !payload ||
    typeof payload !== 'object' ||
    Array.isArray(payload)
  ) {
    throw new Error('Request body must be an object.');
  }

  const {
    kind,
    run_id,
    sample_ids,
    options = {},
  } = payload;

  if (!JOB_KINDS.includes(kind)) {
    throw new Error(
      `Invalid job kind. Allowed: ${JOB_KINDS.join(', ')}`,
    );
  }

  if (
    typeof run_id !== 'string' ||
    !run_id.trim()
  ) {
    throw new Error('run_id is required.');
  }

  if (
    !Array.isArray(sample_ids) ||
    sample_ids.length === 0
  ) {
    throw new Error(
      'sample_ids must be a non-empty array.',
    );
  }

  if (
    sample_ids.some(
      (id) => typeof id !== 'string' || !id.trim(),
    )
  ) {
    throw new Error(
      'Every sample_id must be a non-empty string.',
    );
  }

  if (new Set(sample_ids).size !== sample_ids.length) {
    throw new Error(
      'Duplicate sample_ids are not allowed.',
    );
  }

  if (
    !options ||
    typeof options !== 'object' ||
    Array.isArray(options)
  ) {
    throw new Error('options must be an object.');
  }

  return {
    kind,
    run_id: run_id.trim(),
    sample_ids: sample_ids.map((id) => id.trim()),
    options,
  };
}

export function isValidJobStatus(status) {
  return JOB_STATUSES.includes(status);
}

export function isValidJobKind(kind) {
  return JOB_KINDS.includes(kind);
}
