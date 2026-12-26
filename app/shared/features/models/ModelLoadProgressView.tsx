import type { JobProgress } from '@shared/types/api';
import { isNativePhaseLoad, nativeLoadPhase } from '@shared/features/jobs/jobProgress';
import '@shared/features/models/model-load-progress.css';

interface ModelLoadProgressViewProps {
  job: JobProgress;
  model: string;
  tr: (zh: string, en: string) => string;
}

export function modelLoadMetrics(job: JobProgress) {
  const native = isNativePhaseLoad(job);
  const completed = job.progress_data?.completed_layers;
  const total = job.progress_data?.total_layers;
  const layers =
    typeof completed === 'number' &&
    Number.isSafeInteger(completed) &&
    completed >= 0 &&
    typeof total === 'number' &&
    Number.isSafeInteger(total) &&
    total > 0 &&
    completed <= total;
  const experts = job.progress_data?.phase === 'experts';
  const progress = experts
    ? job.progress
    : layers
      ? completed / total
      : !native && Number.isFinite(job.progress) && job.progress > 0.02
        ? Math.min(1, Math.max(0, job.progress))
        : undefined;
  return { native, completed, total, layers, experts, progress };
}

export function ModelLoadProgressView({ job, model, tr }: ModelLoadProgressViewProps) {
  const { native, completed, total, layers, experts, progress } = modelLoadMetrics(job);
  const phase =
    experts && job.status === 'running'
      ? tr('加载专家缓存', 'Loading expert cache')
      : layers && !job.progress_data?.phase && job.status === 'running'
        ? tr('加载中', 'Loading')
        : native
          ? nativeLoadPhase(job, tr)
          : job.status === 'cancelling'
            ? tr('正在取消', 'Cancelling')
            : job.status === 'queued'
              ? tr('排队中', 'Queued')
              : job.kind === 'model.unload'
                ? tr('正在释放模型', 'Releasing model')
                : progress == null
                  ? tr('准备中', 'Preparing')
                  : tr('加载中', 'Loading');
  const percent = progress == null ? '' : `${Math.round(progress * 100)}%`;
  return (
    <div className="model-load-progress">
      <div className="model-load-progress-meta" role="status">
        <span>{phase}</span>
        <span className="model-load-progress-count">
          {layers
            ? tr(
                `${completed} / ${total} 层 · ${percent}`,
                `${completed} / ${total} layers · ${percent}`,
              )
            : percent}
        </span>
      </div>
      <div
        className="model-load-progress-track"
        role="progressbar"
        aria-label={tr(`${model} 加载进度`, `${model} load progress`)}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={progress == null ? undefined : Math.round(progress * 100)}
        aria-valuetext={layers ? `${phase} · ${completed} / ${total} · ${percent}` : phase}
      >
        <span style={{ width: `${(progress ?? 0) * 100}%` }} />
      </div>
    </div>
  );
}
