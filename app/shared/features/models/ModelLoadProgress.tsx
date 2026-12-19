import { useSharedDisplay, useSharedJobStore } from '@shared/presentation';
import { modelLoadJobName } from '@shared/features/runtime/modelSelection';
import { ModelLoadProgressView } from '@shared/features/models/ModelLoadProgressView';
import type { JobResource } from '@shared/types/api';

export function findModelLoadJob(jobs: JobResource[], model: string, artifactId?: string, artifactNames?: Record<string, string>) {
  return jobs.find(item => item.kind === 'model.load'
    && (modelLoadJobName(item, artifactNames) === model || artifactId != null && item.payload.artifact_id === artifactId)
    && ['queued', 'running', 'cancelling'].includes(item.status));
}

/** Display active loads using native phases or measured legacy progress when supplied. */
export function ModelLoadProgress({ model, artifactId, artifactNames = {} }: {
  model: string; artifactId?: string; artifactNames?: Record<string, string>;
}) {
  const { tr } = useSharedDisplay();
  const job = useSharedJobStore(state => findModelLoadJob(state.jobs, model, artifactId, artifactNames));
  if (!job) return null;
  return <ModelLoadProgressView job={job} model={model} tr={tr} />;
}
