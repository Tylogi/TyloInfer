import { useEffect, useState } from 'react';
import type { ServingStatistics } from '../../types/contracts/runtime';

export type ServingReader = (
  scope: ServingStatistics['scope'],
  model: string | undefined,
  signal: AbortSignal,
) => Promise<ServingStatistics>;

export function useServingFeed(
  read: ServingReader,
  scope: ServingStatistics['scope'],
  model?: string,
  revision = 0,
) {
  const [snapshot, setSnapshot] = useState<{
    data: ServingStatistics | null;
    error: string | null;
    key: string;
  }>({ data: null, error: null, key: '' });
  const key = `${scope}:${model ?? ''}:${revision}`;
  useEffect(() => {
    let disposed = false,
      pending = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let controller: AbortController | undefined;
    setSnapshot({ data: null, error: null, key });
    async function poll() {
      if (disposed || pending || document.hidden) return;
      pending = true;
      clearTimeout(timer);
      controller = new AbortController();
      try {
        const data = await read(scope, model, controller.signal);
        if (!disposed && !controller.signal.aborted) setSnapshot({ data, error: null, key });
      } catch (error) {
        if (!disposed && !controller.signal.aborted)
          setSnapshot((previous) => ({
            ...previous,
            error: error instanceof Error ? error.message : 'Telemetry unavailable',
          }));
      } finally {
        pending = false;
        if (!disposed && !document.hidden) timer = setTimeout(() => void poll(), 500);
      }
    }
    function visible() {
      clearTimeout(timer);
      if (document.hidden) controller?.abort();
      else void poll();
    }
    void poll();
    document.addEventListener('visibilitychange', visible);
    window.addEventListener('focus', visible);
    return () => {
      disposed = true;
      clearTimeout(timer);
      controller?.abort();
      document.removeEventListener('visibilitychange', visible);
      window.removeEventListener('focus', visible);
    };
  }, [read, scope, model, revision, key]);
  return snapshot.key === key ? snapshot : { data: null, error: null };
}
