import type { ServingStatistics as Snapshot } from './runtime.ts';
export type { ServingRequestActivity } from './runtime.ts';

// Native samples may arrive before a complete set of cumulative counters.
export type ServingStatistics = Omit<Snapshot, 'scope' | 'totals'> &
  Partial<Pick<Snapshot, 'scope' | 'totals'>>;
