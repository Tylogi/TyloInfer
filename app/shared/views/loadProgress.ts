import type { LoadProgress } from '../inference/load-progress.ts';

export type { LoadProgress };

export function loadJobProgress(value?: LoadProgress) {
  return {
    progress: value?.total ? value.completed / value.total : 0,
    progress_data:
      value?.phase === 'experts'
        ? { ...value }
        : { ...value, completed_layers: value?.completed, total_layers: value?.total },
  };
}
