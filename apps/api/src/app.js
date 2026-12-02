import express from 'express';

function summary({ samples, ...run }) {
  return run;
}

export function createApp(store) {
  const app = express();
  app.disable('x-powered-by');
  app.get('/api/health', (_request, response) => {
    response.json({ status: 'ok', storage: store.mode });
  });
  app.get('/api/runs', async (_request, response) => {
    response.json({ runs: (await store.list()).map(summary) });
  });
  app.get('/api/runs/:runId', async (request, response) => {
    const run = await store.get(request.params.runId);
    if (!run) return response.status(404).json({ error: 'Lượt chạy không tồn tại.' });
    response.json(run);
  });
  app.get('/api/runs/:runId/samples/:sampleId', async (request, response) => {
    const run = await store.get(request.params.runId);
    const sample = run?.samples.find((item) => item.sample_id === request.params.sampleId);
    if (!sample) return response.status(404).json({ error: 'Mẫu không tồn tại.' });
    response.json(sample);
  });
  app.use('/api', (_request, response) => response.status(404).json({ error: 'API không tồn tại.' }));
  app.use((error, _request, response, _next) => {
    console.error(error.name);
    response.status(500).json({ error: 'Không thể đọc dữ liệu lượt chạy.' });
  });
  return app;
}
