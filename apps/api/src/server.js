import { createApp } from './app.js';
import { createStore } from './store.js';

const port = Number(process.env.PORT ?? 3001);
const store = await createStore(process.env.STORAGE_MODE);
const server = createApp(store).listen(port, '127.0.0.1', () => {
  console.log(`API listening at http://127.0.0.1:${port} (${store.mode})`);
});
for (const signal of ['SIGINT', 'SIGTERM']) {
  process.once(signal, () => {
    server.close(async () => {
      await store.close();
      process.exitCode = 0;
    });
  });
}
