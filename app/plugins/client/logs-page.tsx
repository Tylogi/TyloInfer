import { LogConsole } from '@ui/features/runtime/LogConsole';
import type { PageProps } from './client';

export function LogsContent({ tr, api, models, logsPaused, history, write }: PageProps) {
  return (
    <LogConsole
      tr={tr}
      history={history}
      paused={logsPaused}
      instances={models.map(({ id, name }) => ({ id, model: name }))}
      blocked={write.busy || write.unknown}
      confirmInPanel
      archive={async (job) =>
        Boolean(
          await write.run(async (signal?: AbortSignal) => {
            if (job) await api.archiveJob(job, signal);
            else await api.clearCompletedJobs(signal);
            return true;
          }),
        )
      }
    />
  );
}
