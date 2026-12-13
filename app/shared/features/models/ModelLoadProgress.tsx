import { useSharedJobStore as useJobStore } from '@shared/presentation';
import { useSharedDisplay } from '@shared/presentation';
import { modelLoadJobName } from '@shared/features/runtime/modelSelection';
import { ModelLoadProgressView } from '@shared/features/models/ModelLoadProgressView';

/** Display active loads using native phases or measured legacy progress when supplied. */
export function ModelLoadProgress({ model, artifactId, artifactNames = {} }: {
  model: string; artifactId?: string; artifactNames?: Record<string, string>;
}) {
  const { tr } = useSharedDisplay();
  const job = useJobStore((state) => state.jobs.find((item) => item.kind === 'model.load'
    && (modelLoadJobName(item, artifactNames) === model || artifactId != null && item.payload.artifact_id === artifactId)
    && ['queued', 'running', 'cancelling'].includes(item.status)));
  if (!job) return null;
  return <ModelLoadProgressView job={job} label={tr(`${model} 加载进度`, `${model} load progress`)} tr={tr} />;
}
