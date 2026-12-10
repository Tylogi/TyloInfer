import { useJobStore } from '../../stores/jobStore';
import { useSettings } from '../settings/SettingsProvider';
import { modelLoadJobName } from '../runtime/modelSelection';
import { ModelLoadProgressView } from './ModelLoadProgressView';

/** Display active loads using native phases or measured legacy progress when supplied. */
export function ModelLoadProgress({ model, artifactId, artifactNames = {} }: {
  model: string; artifactId?: string; artifactNames?: Record<string, string>;
}) {
  const { tr } = useSettings();
  const job = useJobStore((state) => state.jobs.find((item) => item.kind === 'model.load'
    && (modelLoadJobName(item, artifactNames) === model || artifactId != null && item.payload.artifact_id === artifactId)
    && ['queued', 'running', 'cancelling'].includes(item.status)));
  if (!job) return null;
  return <ModelLoadProgressView job={job} label={tr(`${model} 加载进度`, `${model} load progress`)} tr={tr} />;
}
