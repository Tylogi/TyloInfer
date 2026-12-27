import { useEffect, useState } from 'react';
import type { RuntimeLogEntry } from '@contracts/api';
import { jobsApi } from '../../shared/api/resources/jobs';
import { errorMessage } from '@contracts/format/numbers';
import { toast } from '../../stores/toastStore';

export function useJobEventLog(selectedJobId: string | null) {
  const [jobLogs, setJobLogs] = useState<RuntimeLogEntry[]>([]);
  const [source, setSource] = useState(selectedJobId);
  if (source !== selectedJobId) {
    setSource(selectedJobId);
    setJobLogs([]);
  }
  useEffect(() => {
    if (!selectedJobId) return;
    const controller = new AbortController();
    void jobsApi
      .jobEvents(selectedJobId)
      .then((entries) => {
        if (controller.signal.aborted) return;
        setJobLogs((current) =>
          [
            ...new Map([...entries, ...current].map((entry) => [entry.sequence, entry])).values(),
          ].sort((left, right) => left.sequence - right.sequence),
        );
      })
      .catch((cause) => {
        if (!controller.signal.aborted) toast.error(errorMessage(cause));
      });
    void jobsApi
      .streamJobEvents(
        selectedJobId,
        (event) => {
          if (controller.signal.aborted || !event.message) return;
          setJobLogs((current) =>
            current.some((entry) => entry.sequence === event.sequence)
              ? current
              : [
                  ...current,
                  {
                    sequence: event.sequence,
                    level: event.level,
                    message: event.message || '',
                    fields: event.data,
                    created_at: event.created_at,
                  },
                ].sort((left, right) => left.sequence - right.sequence),
          );
        },
        controller.signal,
      )
      .catch((cause) => {
        if (!controller.signal.aborted) toast.error(errorMessage(cause));
      });
    return () => {
      controller.abort();
    };
  }, [selectedJobId]);
  return { jobLogs, setJobLogs };
}
