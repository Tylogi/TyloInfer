import { useEffect, useState } from 'react';
import { jobsApi } from '../../api/jobs';
import type { RuntimeLogEntry } from '@contracts/api';
import { errorMessage } from '@contracts/format/numbers';
import { JobEventsView } from '@ui/features/runtime/LogDetailsView';
import type { LogJob } from '@ui/features/runtime/useLogFeed';

export function JobEvents({ job, refreshAt }: { job: LogJob; refreshAt: number | null }) {
  const [logs, setLogs] = useState<RuntimeLogEntry[]>([]);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const requestKey = `${job.id}:${job.updated_at}:${refreshAt ?? ''}`;
  const [loaded, setLoaded] = useState<{ jobId: string; requestKey: string } | null>(null);
  useEffect(() => {
    let disposed = false;
    const controller = new AbortController();
    void jobsApi
      .jobEvents(job.id, controller.signal)
      .then((next) => {
        if (!disposed) {
          setLogs(next);
          setError('');
          setLoaded({ jobId: job.id, requestKey });
        }
      })
      .catch((cause) => {
        if (!disposed) {
          setError(errorMessage(cause));
          setLoaded({ jobId: job.id, requestKey });
        }
      })
      .finally(() => {
        if (!disposed) setLoading(false);
      });
    return () => {
      disposed = true;
      controller.abort();
    };
  }, [job.id, job.updated_at, refreshAt, requestKey]);
  const currentJob = loaded?.jobId === job.id;
  const currentRequest = loaded?.requestKey === requestKey;
  return (
    <JobEventsView
      events={currentJob ? logs : []}
      loading={currentRequest ? loading : true}
      error={currentRequest ? error : ''}
    />
  );
}
