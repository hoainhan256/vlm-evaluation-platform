import { readFileSync } from 'node:fs';
import Ajv from 'ajv';

function readJson(path) {
  return JSON.parse(readFileSync(new URL(path, import.meta.url), 'utf8'));
}

const schema = readJson('../../../contracts/run-bundle.schema.json');
const validate = new Ajv({ allErrors: true }).compile(schema);
export const demoBundle = readJson('../../../contracts/examples/premise-demo.json');

export function validateBundle(bundle) {
  if (!validate(bundle)) throw new Error(JSON.stringify(validate.errors));
  const ids = new Set(bundle.samples.map((sample) => sample.sample_id));
  if (ids.size !== bundle.samples.length) throw new Error('Duplicate sample_id');
  const generated = bundle.samples.filter((sample) => sample.status === 'completed').length;
  if (
    bundle.progress.outputs !== generated ||
    bundle.samples.length > bundle.progress.requested ||
    (bundle.status === 'completed' && generated !== bundle.progress.requested)
  ) {
    throw new Error('Progress does not match the sample records');
  }
  for (const sample of bundle.samples) {
    if ((sample.status === 'completed') !== (sample.response !== null)) {
      throw new Error(`Response does not match sample status: ${sample.sample_id}`);
    }
  }
  return bundle;
}
