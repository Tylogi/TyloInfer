import { memoryServices } from '../../api/runtime';
import { useRuntime } from '../../app/RuntimeProvider';
import { useConnectionScope } from '../../app/useConnectionScope';
import { useJobStore } from '../../stores/jobStore';
import { toast } from '../../stores/toastStore';
import {
  MemoryBudgetControlsView,
  type MemoryBudgetControlsProps,
} from '@ui/features/connections/MemoryBudgetControlsView';

export function MemoryBudgetControls({ residency, children }: MemoryBudgetControlsProps) {
  const { runtime, addJob } = useRuntime();
  const jobs = useJobStore((state) => state.jobs);
  const connectionScope = useConnectionScope();
  return (
    <MemoryBudgetControlsView
      residency={residency}
      children={children}
      runtime={runtime}
      jobs={jobs}
      services={memoryServices}
      connectionScope={connectionScope}
      addJob={addJob}
      notify={(message) => toast.success(message)}
    />
  );
}
