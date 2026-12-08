
import test from 'node:test';
import assert from 'node:assert/strict';

import { processNextJob } from '../src/mock-worker.js';

function createJob() {
  return {
    _id: 'test-job-001',
    job_id: 'test-job-001',
    kind: 'infer',
    run_id: 'test-run-001',
    sample_ids: ['sample-001', 'sample-002'],
    options: {},
    status: 'queued',
    result: null,
    error: null,
  };
}

function createFakeCollection(initialData = []) {
  const documents = initialData.map((item) =>
    structuredClone(item),
  );

  return {
    documents,

    async findOneAndUpdate(filter, update) {
      const document = documents.find((item) =>
        Object.entries(filter).every(
          ([key, value]) => value?.$nin ? !value.$nin.includes(item[key]) : item[key] === value,
        ),
      );

      if (!document) return null;

      // Lưu trạng thái trước khi cập nhật.
      const beforeUpdate = structuredClone(document);

      // Cập nhật dữ liệu.
      Object.assign(document, update.$set);

      // Mô phỏng MongoDB returnDocument: 'before'.
      return beforeUpdate;
    },

    async updateOne(filter, update) {
      const document = documents.find((item) =>
        Object.entries(filter).every(
          ([key, value]) => item[key] === value,
        ),
      );

      if (!document) {
        return { matchedCount: 0 };
      }

      Object.assign(document, update.$set);

      return { matchedCount: 1 };
    },

    async findOne(filter) {
      const document = documents.find((item) =>
        Object.entries(filter).every(
          ([key, value]) => item[key] === value,
        ),
      );

      return document ? structuredClone(document) : null;
    },
  };
}

// Test 1: Job xử lý thành công.
test('Mock Worker completes a valid Job', async () => {
  const job = createJob();
  const jobs = createFakeCollection([job]);

  const runs = createFakeCollection([
    {
      _id: 'test-run-001',
      samples: [
        { sample_id: 'sample-001' },
        { sample_id: 'sample-002' },
      ],
    },
  ]);

  const output = await processNextJob({
    jobs,
    runs,
    delayMs: 0,
  });

  const savedJob = jobs.documents[0];

  assert.equal(output.status, 'completed');
  assert.equal(savedJob.status, 'completed');
  assert.equal(savedJob.result.processed_samples, 2);
  assert.equal(savedJob.result.sample_results.length, 2);
  assert.equal(savedJob.error, null);
});

// Test 2: Không tìm thấy Run.
test('Mock Worker marks Job as failed when Run is missing', async () => {
  const job = createJob();
  const jobs = createFakeCollection([job]);
  const runs = createFakeCollection([]);

  const output = await processNextJob({
    jobs,
    runs,
    delayMs: 0,
  });

  const savedJob = jobs.documents[0];

  assert.equal(output.status, 'failed');
  assert.equal(savedJob.status, 'failed');
  assert.equal(savedJob.error, 'Run không tồn tại.');
  assert.equal(savedJob.result, null);
});

// Test 3: Không tìm thấy đầy đủ sample.
test('Mock Worker marks Job as failed when samples are missing', async () => {
  const job = createJob();
  const jobs = createFakeCollection([job]);

  const runs = createFakeCollection([
    {
      _id: 'test-run-001',
      samples: [
        { sample_id: 'sample-001' },
      ],
    },
  ]);

  const output = await processNextJob({
    jobs,
    runs,
    delayMs: 0,
  });

  const savedJob = jobs.documents[0];

  assert.equal(output.status, 'failed');
  assert.equal(savedJob.status, 'failed');
  assert.equal(
    savedJob.error,
    'Không tìm thấy đầy đủ sample trong Run.',
  );
});

// Test 4: Không có Job đang chờ.
test('Mock Worker leaves queued Python jobs to B03 and D04', async () => {
  const job = { ...createJob(), runner: 'b03-local' };
  const detect = { ...createJob(), _id: 'detect-001', runner: 'd04-local', kind: 'detect' };
  const jobs = createFakeCollection([job, detect]);
  const runs = createFakeCollection();
  assert.equal(await processNextJob({ jobs, runs, delayMs: 0 }), null);
  assert.equal(jobs.documents[0].status, 'queued');
  assert.equal(jobs.documents[1].status, 'queued');
});

test('Mock Worker returns null when no queued Job exists', async () => {
  const job = {
    ...createJob(),
    status: 'completed',
  };

  const jobs = createFakeCollection([job]);
  const runs = createFakeCollection([]);

  const output = await processNextJob({
    jobs,
    runs,
    delayMs: 0,
  });

  assert.equal(output, null);
  assert.equal(jobs.documents[0].status, 'completed');
});
