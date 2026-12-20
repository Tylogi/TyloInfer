import { useSharedDisplay, useSharedJobStore } from '@shared/presentation';
import { modelLoadJobName } from '@shared/features/runtime/modelSelection';
import { modelLoadMetrics, ModelLoadProgressView } from '@shared/features/models/ModelLoadProgressView';
import type { JobResource, ModelArtifact, RuntimeInstance } from '@shared/types/api';
import type { ModelCatalog } from '@shared/types/catalog';

export function findModelLoadJob(jobs: JobResource[], model: string, artifactId?: string, artifactNames?: Record<string, string>) {
  return jobs.find(item => item.kind === 'model.load'
    && (modelLoadJobName(item, artifactNames) === model || artifactId != null && item.payload.artifact_id === artifactId)
    && ['queued', 'running', 'cancelling'].includes(item.status));
}

export function modelLoadState(jobs: JobResource[], catalog: ModelCatalog, artifact: ModelArtifact, instance?: RuntimeInstance) {
  const loadJob = findModelLoadJob(jobs, artifact.name, artifact.id);
  const pending = catalog.pendingLoadId === artifact.id;
  const loading = pending || !!loadJob || instance?.state === 'loading'
    || !instance && !!catalog.finishingLoads?.includes(artifact.name);
  const preparing = loadJob
    ? loadJob.status === 'running' && !loadJob.progress_data?.phase && modelLoadMetrics(loadJob).progress == null
    : pending;
  return { loadJob, loading, preparing };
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
