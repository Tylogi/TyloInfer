import type { LoadProgress } from '../../contracts/api/native.ts';
export type { LoadProgress } from '../../contracts/api/native.ts';

// A phase can report the same position twice, at one layer's exit and the
// next layer's entry. Neither duplicates nor ordinary logs extend the wait.
export function watchLoadProgress(timer: ReturnType<typeof setTimeout>) {
  let layers = 0;
  let experts = 0;
  return (frame: Partial<LoadProgress>): frame is LoadProgress => {
    const { completed, total, phase } = frame;
    if (
      completed === undefined ||
      total === undefined ||
      !Number.isSafeInteger(completed) ||
      !Number.isSafeInteger(total) ||
      completed < 0 ||
      total <= 0 ||
      completed > total ||
      (phase !== undefined && phase !== 'experts')
    )
      return false;
    if (phase === 'experts' ? completed > experts : completed > layers) {
      if (phase === 'experts') experts = completed;
      else layers = completed;
      timer.refresh();
    }
    return true;
  };
}
