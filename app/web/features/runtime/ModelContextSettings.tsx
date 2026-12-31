import { useRuntime } from '../../app/RuntimeProvider';
import { useConnectionScope } from '../../app/useConnectionScope';
import { useJobStore } from '../../stores/jobStore';
import { runtimeApi } from '../../api/runtime';
import { modelsApi } from '../../api/models';
import { toast } from '../../stores/toastStore';
import { useModelCacheProfiles } from '../models/useModelCacheProfiles';
import { ModelContextSettingsView } from '@ui/features/runtime/ModelContextSettingsView';
interface ModelContextSettingsProps {
  scope?: 'all' | 'global' | 'model';
  modelName?: string;
}

export function ModelContextSettings({ scope = 'all', modelName }: ModelContextSettingsProps) {
  const runtimeState = useRuntime();
  const connectionScope = useConnectionScope();
  const jobs = useJobStore((state) => state.jobs);
  return (
    <ModelContextSettingsView
      scope={scope}
      modelName={modelName}
      runtimeState={runtimeState}
      jobs={jobs}
      services={{
        runtimeApi,
        connectionScope,
        toast,
        useModelCacheProfiles,
        loadPlan: modelsApi.loadPlan,
      }}
    />
  );
}
