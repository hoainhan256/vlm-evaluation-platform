import { useEffect, useRef, useState } from 'react';

/**
 * Gọi `load` ngay rồi lặp lại sau mỗi `intervalMs`. Không chồng yêu cầu, và
 * hủy kết quả khi thành phần bị gỡ hoặc khi `deps` đổi.
 * Trả về { data, error, loading, refresh }.
 */
export function usePolling(load, intervalMs, deps = []) {
  const [state, setState] = useState({ data: null, error: null, loading: true });
  const loadRef = useRef(load);
  loadRef.current = load;
  const refreshRef = useRef(() => {});

  useEffect(() => {
    let cancelled = false;
    let timer = null;
    let running = false;

    async function tick() {
      if (running) return;
      running = true;
      try {
        const data = await loadRef.current();
        if (!cancelled) setState({ data, error: null, loading: false });
      } catch (error) {
        if (!cancelled) setState((previous) => ({ data: previous.data, error, loading: false }));
      } finally {
        running = false;
        if (!cancelled && intervalMs) timer = setTimeout(tick, intervalMs);
      }
    }

    refreshRef.current = () => {
      clearTimeout(timer);
      tick();
    };
    setState((previous) => ({ ...previous, loading: true }));
    tick();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [intervalMs, ...deps]);

  return { ...state, refresh: () => refreshRef.current() };
}
