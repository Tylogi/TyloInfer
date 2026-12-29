import { useEffect, useEffectEvent, useRef, useState } from 'react';
import type { JobProgress, RuntimeLogEntry, RuntimeMetricSnapshot } from '@contracts/api';
import { errorMessage } from '@contracts/format/numbers';
import { requestRecords, type RequestLogRecord } from './requestRecords';

export interface LogJob extends JobProgress {
  updated_at: string;
  result?: Record<string, unknown> | null;
  error?: { message: string } | null;
}

export interface LogHistory {
  logs: RuntimeLogEntry[];
  requests: RequestLogRecord[];
  jobs: LogJob[];
  error: string;
  updatedAt: number | null;
  loading: boolean;
  ready: boolean;
}

export const emptyHistory: LogHistory = {
  logs: [],
  requests: [],
  jobs: [],
  error: '',
  updatedAt: null,
  loading: false,
  ready: true,
};

interface LogFeed {
  source: string;
  ready: boolean;
  paused: boolean;
  refreshKey: number;
  incrementalMetrics?: boolean;
  read: (
    signal: AbortSignal,
    afterMetric?: number,
  ) => [Promise<RuntimeLogEntry[]>, Promise<RuntimeMetricSnapshot[]>, Promise<LogJob[]>];
}

export function useLogFeed({
  source,
  ready,
  paused,
  refreshKey,
  incrementalMetrics,
  read,
}: LogFeed): LogHistory {
  const [snapshot, setSnapshot] = useState({ ...emptyHistory, source });
  const cursor = useRef<number | undefined>(undefined);
  const manual = useRef(refreshKey);
  const readBatch = useEffectEvent(read);
  useEffect(() => {
    cursor.current = undefined;
  }, [source]);
  useEffect(() => {
    const forced = manual.current !== refreshKey;
    manual.current = refreshKey;
    if (!ready || (paused && !forced)) {
      setSnapshot((previous) =>
        previous.source === source ? { ...previous, loading: false } : { ...emptyHistory, source },
      );
      return;
    }
    let polling = false;
    let manualPending = forced;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const controller = new AbortController();
    const { signal } = controller;
    async function poll() {
      if (signal.aborted || polling || document.hidden) return;
      clearTimeout(timer);
      polling = true;
      manualPending = false;
      setSnapshot((previous) => ({
        ...(previous.source === source ? previous : emptyHistory),
        source,
        loading: true,
      }));
      const result = await Promise.allSettled(readBatch(signal, cursor.current));
      if (signal.aborted) return;
      const [events, metrics, jobs] = result;
      if (incrementalMetrics && metrics.status === 'fulfilled' && metrics.value.length)
        cursor.current = Math.max(...metrics.value.map((entry) => entry.sequence));
      const updatedAt = Date.now();
      setSnapshot((previous) => {
        // Each model returns a rolling snapshot, oldest first, without persistent event IDs.
        const logs =
          events.status === 'rejected'
            ? previous.logs
            : events.value
                .toSorted((a, b) => a.sequence - b.sequence)
                .reverse()
                .slice(0, 500);
        const requests =
          metrics.status === 'rejected'
            ? previous.requests
            : requestRecords(metrics.value, incrementalMetrics ? previous.requests : []).slice(
                0,
                500,
              );
        const success = result.some(
          (item, i) => item.status === 'fulfilled' && (!incrementalMetrics || i < 2),
        );
        return {
          ...previous,
          logs,
          requests,
          jobs: jobs.status === 'fulfilled' ? jobs.value : previous.jobs,
          updatedAt: success ? updatedAt : previous.updatedAt,
          loading: false,
          error: result
            .filter((item) => item.status === 'rejected')
            .map((item) => errorMessage(item.reason))
            .join(' · '),
        };
      });
      polling = false;
      if (!paused) timer = setTimeout(() => void poll(), 4000);
    }
    function visible() {
      if (!document.hidden && (!paused || manualPending)) void poll();
    }
    document.addEventListener('visibilitychange', visible);
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
      document.removeEventListener('visibilitychange', visible);
    };
  }, [ready, paused, refreshKey, source, incrementalMetrics]);
  return { ...(snapshot.source === source ? snapshot : emptyHistory), ready };
}
