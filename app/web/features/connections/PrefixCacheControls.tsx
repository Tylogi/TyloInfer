import { memoryServices } from '../../api/runtime';
import { useRuntime } from '../../app/RuntimeProvider';
import { useConnectionScope } from '../../app/useConnectionScope';
import { useJobStore } from '../../stores/jobStore';
import { toast } from '../../stores/toastStore';
import { PrefixCacheControlsView } from '@ui/features/connections/PrefixCacheControlsView';
interface PrefixCacheControlsProps {
  budget: number;
}

export function PrefixCacheControls({ budget }: PrefixCacheControlsProps) {
  const { runtime, addJob, connectionRevision } = useRuntime();
  const jobs = useJobStore((state) => state.jobs);
  const connectionScope = useConnectionScope();
  return (
    <PrefixCacheControlsView
      budget={budget}
      runtime={runtime}
      jobs={jobs}
      connectionRevision={connectionRevision}
      services={memoryServices}
      connectionScope={connectionScope}
      addJob={addJob}
      notify={(message) => toast.success(message)}
    />
  );
}
