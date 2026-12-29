import { useState } from 'react';
import { useLogFeed } from '@ui/features/runtime/useLogFeed';
import { useRuntime } from '../../app/RuntimeProvider';
import { runtimeApi } from '../../api/runtime';
import { useJobStore } from '../../stores/jobStore';

export function useLogHistory(paused: boolean) {
  const { ready, connectionRevision } = useRuntime();
  const jobs = useJobStore((state) => state.jobs);
  const [refreshKey, setRefreshKey] = useState(0);
  const history = useLogFeed({
    source: `${ready}:${connectionRevision}`,
    ready,
    paused,
    refreshKey,
    incrementalMetrics: true,
    read: (signal, metrics) => [
      runtimeApi.runtimeLogs(500, signal),
      runtimeApi.runtimeMetrics(500, signal, metrics),
      Promise.resolve(jobs),
    ],
  });
  return {
    ...history,
    jobs: !paused && ready ? jobs : history.jobs,
    refresh: () => setRefreshKey((version) => version + 1),
  };
}
