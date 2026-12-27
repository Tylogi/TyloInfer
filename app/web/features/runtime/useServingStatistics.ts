import { useEffect, useState } from 'react';
import { getApiBaseUrl, getApiToken } from '../../shared/api/client';
import { runtimeApi } from '../../shared/api/resources/runtime';
import type { ServingStatistics } from '@contracts/api/runtime';
import { errorMessage } from '@contracts/format/numbers';

export function useServingStatistics(
  scope: 'session' | 'alltime',
  revision: number,
  _model?: string,
) {
  const source = `${revision}:${scope}`;
  const [snapshot, setSnapshot] = useState<{
    source: string;
    data: ServingStatistics | null;
    error: string | null;
  }>({ source, data: null, error: null });
  useEffect(() => {
    let disposed = false;
    let running = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let controller: AbortController | undefined;
    const endpoint = getApiBaseUrl();
    const credential = getApiToken();
    const current = () => !disposed && endpoint === getApiBaseUrl() && credential === getApiToken();
    async function poll() {
      if (!current() || running || document.hidden) return;
      running = true;
      clearTimeout(timer);
      controller = new AbortController();
      try {
        const next = await runtimeApi.servingStatistics(scope, controller.signal);
        if (current() && !controller.signal.aborted) {
          setSnapshot({ source, data: next, error: null });
        }
      } catch (cause) {
        if (current() && !controller.signal.aborted)
          setSnapshot((previous) => ({
            source,
            data: previous.source === source ? previous.data : null,
            error: errorMessage(cause),
          }));
      } finally {
        running = false;
        if (current() && !document.hidden) timer = setTimeout(() => void poll(), 500);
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
  }, [scope, revision, source]);
  return snapshot.source === source
    ? { data: snapshot.data?.scope === scope ? snapshot.data : null, error: snapshot.error }
    : { data: null, error: null };
}
