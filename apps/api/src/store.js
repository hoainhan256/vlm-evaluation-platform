import { MongoClient } from 'mongodb';
import { demoBundle, validateBundle } from './contracts.js';

export function fixtureStore() {
  const bundle = validateBundle(demoBundle);
  return {
    mode: 'fixture',
    list: async () => [bundle],
    get: async (id) => (id === bundle.run_id ? bundle : null),
    close: async () => {},
  };
}

export async function connectDatabase({
  uri = process.env.MONGODB_URI ?? 'mongodb://127.0.0.1:27017',
  database = process.env.MONGODB_DB ?? 'vlm_evaluation',
} = {}) {
  const client = new MongoClient(uri, { serverSelectionTimeoutMS: 5000 });
  try {
    await client.connect();
    return { collection: client.db(database).collection('run_bundles'), close: () => client.close() };
  } catch (error) {
    await client.close();
    throw error;
  }
}

export async function createStore(mode = 'fixture') {
  if (mode === 'fixture') return fixtureStore();
  if (mode !== 'mongo') throw new Error('STORAGE_MODE must be fixture or mongo');

  const { collection, close } = await connectDatabase();
  const projection = { _id: 0 };
  return {
    mode,
    list: () => collection.find({}, { projection }).sort({ run_id: 1 }).toArray(),
    get: (runId) => collection.findOne({ _id: runId }, { projection }),
    close,
  };
}
