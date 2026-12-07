
import { randomUUID } from 'node:crypto';
import { MongoClient } from 'mongodb';
import { demoBundle, validateBundle } from './contracts.js';

// ======================================================
// FIXTURE STORE
// Dùng dữ liệu trong bộ nhớ để chạy test và phát triển.
// ======================================================

export function fixtureStore() {
  const bundle = validateBundle(demoBundle);
  const jobs = new Map();

  return {
    mode: 'fixture',

    // Run Bundles
    list: async () => [bundle],

    get: async (id) =>
      id === bundle.run_id ? bundle : null,

    // Jobs
    createJob: async (data) => {
      const now = new Date().toISOString();

      const job = {
        job_id: randomUUID(),
        ...data,
        status: 'queued',
        created_at: now,
        updated_at: now,
        result: null,
        error: null,
      };

      jobs.set(job.job_id, structuredClone(job));

      return structuredClone(job);
    },

    listJobs: async () =>
      [...jobs.values()]
        .sort((a, b) => b.created_at.localeCompare(a.created_at))
        .map((job) => structuredClone(job)),

    getJob: async (jobId) => {
      const job = jobs.get(jobId);
      return job ? structuredClone(job) : null;
    },

    // expectedStatus giúp tránh ghi đè trạng thái mới
    // nếu Worker đã cập nhật Job trước API.
    updateJob: async (jobId, updates, expectedStatus) => {
      const job = jobs.get(jobId);

      if (!job) return null;

      if (expectedStatus && job.status !== expectedStatus) {
        return null;
      }

      const updated = {
        ...job,
        ...updates,
        updated_at: new Date().toISOString(),
      };

      jobs.set(jobId, updated);

      return structuredClone(updated);
    },

    close: async () => {},
  };
}

// ======================================================
// MONGODB CONNECTION
// Giữ nguyên collection để seed.js hiện tại hoạt động.
// ======================================================

export async function connectDatabase({
  uri = process.env.MONGODB_URI ?? 'mongodb://127.0.0.1:27017',
  database = process.env.MONGODB_DB ?? 'vlm_evaluation',
} = {}) {
  const client = new MongoClient(uri, {
    serverSelectionTimeoutMS: 5000,
  });

  try {
    await client.connect();

    const db = client.db(database);

    return {
      collection: db.collection('run_bundles'),
      jobsCollection: db.collection('jobs'),
      close: () => client.close(),
    };
  } catch (error) {
    await client.close();
    throw error;
  }
}

// ======================================================
// STORE FACTORY
// Chọn Fixture hoặc MongoDB theo STORAGE_MODE.
// ======================================================

export async function createStore(mode = 'fixture') {
  if (mode === 'fixture') {
    return fixtureStore();
  }

  if (mode !== 'mongo') {
    throw new Error('STORAGE_MODE must be fixture or mongo');
  }

  const {
    collection,
    jobsCollection,
    close,
  } = await connectDatabase();

  const projection = { _id: 0 };

  return {
    mode,

    // Run Bundles
    list: () =>
      collection
        .find({}, { projection })
        .sort({ run_id: 1 })
        .toArray(),

    get: (runId) =>
      collection.findOne(
        { _id: runId },
        { projection },
      ),

    // Jobs
    createJob: async (data) => {
      const now = new Date().toISOString();

      const job = {
        job_id: randomUUID(),
        ...data,
        status: 'queued',
        created_at: now,
        updated_at: now,
        result: null,
        error: null,
      };

      await jobsCollection.insertOne({
        ...job,
        _id: job.job_id,
      });

      return job;
    },

    listJobs: () =>
      jobsCollection
        .find({}, { projection })
        .sort({ created_at: -1 })
        .toArray(),

    getJob: (jobId) =>
      jobsCollection.findOne(
        { _id: jobId },
        { projection },
      ),

    // Cập nhật có điều kiện để tránh xung đột API/Worker.
    updateJob: async (jobId, updates, expectedStatus) => {
      const filter = { _id: jobId };

      if (expectedStatus) {
        filter.status = expectedStatus;
      }

      const updateResult = await jobsCollection.updateOne(
        filter,
        {
          $set: {
            ...updates,
            updated_at: new Date().toISOString(),
          },
        },
      );

      if (updateResult.matchedCount === 0) {
        return null;
      }

      return jobsCollection.findOne(
        { _id: jobId },
        { projection },
      );
    },

    close,
  };
}
