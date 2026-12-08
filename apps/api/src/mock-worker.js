
import { MongoClient } from 'mongodb';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';

const MONGODB_URI =
  process.env.MONGODB_URI ?? 'mongodb://127.0.0.1:27017';

const MONGODB_DB =
  process.env.MONGODB_DB ?? 'vlm_evaluation';

const POLL_INTERVAL = 2000;

// Mô phỏng thời gian xử lý của Worker.
function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// Nhận và xử lý Job tiếp theo.
// Trả về null nếu không có Job ở trạng thái queued.
export async function processNextJob({
  jobs,
  runs,
  delayMs = 3000,
}) {
  // Nhận Job và chuyển queued -> running nguyên tử.
  const job = await jobs.findOneAndUpdate(
    { status: 'queued', runner: { $nin: ['b03-local', 'd04-local'] } },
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

    // Tìm Run Bundle tương ứng với Job.
    const run = await runs.findOne({
      _id: job.run_id,
    });

    if (!run) {
      throw new Error('Run không tồn tại.');
    }

    // Kiểm tra dữ liệu sample trong Run.
    const runSamples = Array.isArray(run.samples)
      ? run.samples
      : [];

    // Lọc các sample theo yêu cầu của Job.
    const selectedSamples = runSamples.filter((sample) =>
      job.sample_ids.includes(sample.sample_id),
    );

    // Kiểm tra xem tất cả sample được yêu cầu có tồn tại không.
    if (selectedSamples.length !== job.sample_ids.length) {
      throw new Error(
        'Không tìm thấy đầy đủ sample trong Run.',
      );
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

    // Chỉ cập nhật nếu Job vẫn đang running.
    const updateResult = await jobs.updateOne(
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

    if (updateResult.matchedCount === 0) {
      throw new Error(
        'Job không còn ở trạng thái running.',
      );
    }

    console.log(`[Worker] Job ${job.job_id} -> completed`);
    console.log(
      `[Worker] Processed ${selectedSamples.length} samples`,
    );

    return {
      job,
      status: 'completed',
      result,
    };
  } catch (error) {
    const errorMessage =
      error.message || 'Unknown worker error';

    // Job lỗi: chuyển running -> failed.
    await jobs.updateOne(
      {
        _id: job.job_id,
        status: 'running',
      },
      {
        $set: {
          status: 'failed',
          result: null,
          error: errorMessage,
          updated_at: new Date().toISOString(),
        },
      },
    );

    console.error(`[Worker] Job ${job.job_id} -> failed`);
    console.error(`[Worker] Error: ${errorMessage}`);

    return {
      job,
      status: 'failed',
      error: errorMessage,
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
  let interval = null;
  let shuttingDown = false;

  // Poll không chạy chồng lên lần poll trước.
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

  // Dừng Worker an toàn.
  const shutdown = async () => {
    if (shuttingDown) {
      return;
    }

    shuttingDown = true;

    if (interval) {
      clearInterval(interval);
    }

    console.log('\n[Worker] Shutting down...');

    // Chờ Job đang xử lý xong trước khi đóng MongoDB.
    if (currentPoll) {
      await currentPoll;
    }

    await client.close();

    console.log('[Worker] MongoDB connection closed');
  };

  // Đăng ký xử lý tín hiệu dừng.
  const handleShutdown = () => {
    shutdown().catch((error) => {
      console.error('[Worker] Shutdown error:', error);
      process.exitCode = 1;
    });
  };

  process.once('SIGINT', handleShutdown);
  process.once('SIGTERM', handleShutdown);

  // Xử lý Job ngay khi khởi động.
  await poll();

  // Tiếp tục kiểm tra hàng đợi định kỳ.
  if (!shuttingDown) {
    interval = setInterval(poll, POLL_INTERVAL);
  }

  return { shutdown };
}

// Chỉ tự khởi động khi chạy trực tiếp file.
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
