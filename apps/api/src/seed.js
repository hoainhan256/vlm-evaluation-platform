import { demoBundle, validateBundle } from './contracts.js';
import { connectDatabase } from './store.js';

const bundle = validateBundle(demoBundle);
const { collection, close } = await connectDatabase();
try {
  const { run_id: id } = bundle;
  await collection.updateOne({ _id: id }, { $setOnInsert: bundle }, { upsert: true });
  console.log(`Fixture available: ${id}`);
} finally {
  await close();
}
