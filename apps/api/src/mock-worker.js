
import { MongoClient } from 'mongodb';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';

const MONGODB_URI =
  process.env.MONGODB_URI ?? 'mongodb://127.0.0.1:27017';

const MONGODB_DB =
  process.env.MONGODB_DB ?? 'vlm_evaluation';

const POLL_INTERVAL = 2000;

// Hàm hỗ trợ mô phỏng thời gian xử lý
function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// Xử lý Job tiếp theo đang ở trạng thái queued.
// Trả về null nếu không có Job nào cần xử lý.
export async function processNextJob({
  jobs,
  runs,
  delayMs = 3000,
}) {
  // Nhận Job và chuyển sang running trong một thao tác nguyên tử.
  const job = await jobs.findOneAndUpdate(
    { status: 'queued' },
    {
      $set: {
        status: 'running',
        updated_at: new Date().toISOString(),
      },
    },
    {
      sort: { created_at: 1 },
      returnDocument: 'before',
    },
  );

  if (!job) {
    return null;
  }

  console.log(`\n[Worker] Processing Job: ${job.job_id}`);
  console.log(`[Worker] Kind: ${job.kind}`);
  console.log(`[Worker] Job ${job.job_id} -> running`);

  try {
    // Mô phỏng thời gian xử lý.
    await delay(delayMs);

    // Tìm Run Bundle tương ứng.
    const run = await runs.findOne({
      _id: job.run_id,
    });

    if (!run) {
      throw new Error('Run không tồn tại.');
    }

    // Lấy các sample được yêu cầu.
    const selectedSamples = run.samples.filter((sample) =>
      job.sample_ids.includes(sample.sample_id),
    );

    if (selectedSamples.length !== job.sample_ids.length) {
      throw new Error('Không tìm thấy đầy đủ sample trong Run.');
    }

    // Tạo kết quả giả lập.
    const result = {
      job_id: job.job_id,
      kind: job.kind,
      run_id: job.run_id,
      processed_samples: selectedSamples.length,
      sample_results: selectedSamples.map((sample) => ({
        sample_id: sample.sample_id,
        status: 'completed',
        message: `Mock ${job.kind} completed for ${sample.sample_id}`,
      })),
      completed_at: new Date().toISOString(),
    };

    // Lưu kết quả và chuyển sang completed.
    await jobs.updateOne(
      {
        _id: job.job_id,
        status: 'running',
      },
      {
        $set: {
          status: 'completed',
          result,
          error: null,
          updated_at: new Date().toISOString(),
        },
      },
    );

    console.log(`[Worker] Job ${job.job_id} -> completed`);
    console.log(`[Worker] Processed ${selectedSamples.length} samples`);

    return {
      job,
      status: 'completed',
      result,
    };
  } catch (error) {
    // Nếu xử lý gặp lỗi, chuyển sang failed.
    await jobs.updateOne(
      {
        _id: job.job_id,
        status: 'running',
      },
      {
        $set: {
          status: 'failed',
          error: error.message,
          updated_at: new Date().toISOString(),
        },
      },
    );

    console.error(`[Worker] Job ${job.job_id} -> failed`);
    console.error(`[Worker] Error: ${error.message}`);

    return {
      job,
      status: 'failed',
      error: error.message,
    };
  }
}

// Khởi động Worker và kết nối MongoDB.
export async function startWorker() {
  const client = new MongoClient(MONGODB_URI, {
    serverSelectionTimeoutMS: 5000,
  });

  await client.connect();

  const db = client.db(MONGODB_DB);
  const jobs = db.collection('jobs');
  const runs = db.collection('run_bundles');

  console.log('[Worker] Connected to MongoDB');
  console.log('[Worker] Waiting for queued jobs...');

  let currentPoll = null;
  let shuttingDown = false;

  // Kiểm tra và xử lý Job.
  const poll = async () => {
    if (currentPoll || shuttingDown) {
      return;
    }

    currentPoll = processNextJob({ jobs, runs });

    try {
      await currentPoll;
    } catch (error) {
      console.error('[Worker] Poll error:', error.message);
    } finally {
      currentPoll = null;
    }
  };

  // Kiểm tra ngay khi khởi động.
  await poll();

  // Tiếp tục kiểm tra định kỳ.
  const interval = setInterval(poll, POLL_INTERVAL);

  // Dừng Worker an toàn.
  const shutdown = async () => {
    if (shuttingDown) return;

    shuttingDown = true;
    clearInterval(interval);

    console.log('\n[Worker] Shutting down...');

    // Chờ Job đang xử lý hoàn tất trước khi đóng MongoDB.
    if (currentPoll) {
      await currentPoll;
    }

    await client.close();
    process.exit(0);
  };

  process.once('SIGINT', shutdown);
  process.once('SIGTERM', shutdown);
}

// Chỉ tự khởi động khi chạy trực tiếp file này.
// Khi import vào test, Worker không tự chạy.
const isMainModule =
  process.argv[1] &&
  import.meta.url === pathToFileURL(resolve(process.argv[1])).href;

if (isMainModule) {
  startWorker().catch((error) => {
    console.error('[Worker] Startup failed:', error);
    process.exitCode = 1;
  });
}
