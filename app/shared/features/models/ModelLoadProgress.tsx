import { useSharedDisplay, useSharedJobStore } from '@shared/presentation';
import { modelLoadJobName } from '@shared/features/runtime/modelSelection';
import {
  modelLoadMetrics,
  ModelLoadProgressView,
} from '@shared/features/models/ModelLoadProgressView';
import type { JobProgress, ModelArtifact, RuntimeInstance } from '@contracts/api';
import type { ModelCatalog } from '@shared/features/models/catalog';

export function activeInstanceFor(instances: readonly RuntimeInstance[] | undefined, id?: string) {
  return instances?.find((item) => (item.artifact_id ?? item.id) === id && item.state !== 'failed');
}

export function findModelLoadJob(
  jobs: JobProgress[],
  model: string,
  artifactId?: string,
  artifactNames?: Record<string, string>,
) {
  return jobs.find(
    (item) =>
      item.kind === 'model.load' &&
      (artifactId && (item.payload.model_id ?? item.payload.artifact_id)
        ? (item.payload.model_id ?? item.payload.artifact_id) === artifactId
        : modelLoadJobName(item, artifactNames) === model) &&
      ['queued', 'running', 'cancelling'].includes(item.status),
  );
}

export function modelLoadState(
  jobs: JobProgress[],
  catalog: ModelCatalog,
  artifact: ModelArtifact,
  instance?: RuntimeInstance,
) {
  const loadJob = findModelLoadJob(jobs, artifact.name, artifact.id);
  const pending = catalog.pendingLoadId === artifact.id;
  const loading =
    pending ||
    !!loadJob ||
    instance?.state === 'loading' ||
    (!instance && !!catalog.finishingLoads?.has(artifact.id));
  const preparing = loadJob
    ? loadJob.status === 'running' &&
      !loadJob.progress_data?.phase &&
      modelLoadMetrics(loadJob).progress == null
    : pending;
  return { loadJob, loading, preparing };
}

/** Display active loads using native phases or measured legacy progress when supplied. */
interface ModelLoadProgressProps {
  model: string;
  artifactId?: string;
  artifactNames?: Record<string, string>;
}

export function ModelLoadProgress({
  model,
  artifactId,
  artifactNames = {},
}: ModelLoadProgressProps) {
  const { tr } = useSharedDisplay();
  const job = useSharedJobStore((state) =>
    findModelLoadJob(state.jobs, model, artifactId, artifactNames),
  );
  if (!job) return null;
  return <ModelLoadProgressView job={job} model={model} tr={tr} />;
}
