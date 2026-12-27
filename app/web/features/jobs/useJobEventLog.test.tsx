import { itemAt } from '../../../shared/tests/itemAt.ts';

import { act, renderHook, waitFor } from '@testing-library/react';
import { afterEach, expect, it, vi } from 'vitest';
import type { JobEventResource, RuntimeLogEntry } from '@contracts/api';
import { jobsApi } from '../../shared/api/resources/jobs';
import { useJobEventLog } from './useJobEventLog';

afterEach(() => vi.restoreAllMocks());

it('合并历史与实时日志，并按序号去重排序', async () => {
  const callbacks: ((event: JobEventResource) => void)[] = [];
  vi.spyOn(jobsApi, 'jobEvents').mockResolvedValue([
    { sequence: 2, level: 'info', message: 'history', fields: {}, created_at: '' },
  ] as RuntimeLogEntry[]);
  vi.spyOn(jobsApi, 'streamJobEvents').mockImplementation((_id, callback) => {
    callbacks.push(callback);
    return Promise.resolve();
  });
  const { result } = renderHook(() => useJobEventLog('job-1'));
  await waitFor(() => {
    expect(result.current.jobLogs).toHaveLength(1);
  });
  act(() => {
    itemAt(
      callbacks,
      0,
    )({
      job_id: 'job-1',
      sequence: 1,
      type: 'log',
      level: 'info',
      message: 'live',
      data: {},
      created_at: '',
    });
    itemAt(
      callbacks,
      0,
    )({
      job_id: 'job-1',
      sequence: 2,
      type: 'log',
      level: 'info',
      message: 'duplicate',
      data: {},
      created_at: '',
    });
  });
  expect(result.current.jobLogs.map((entry) => entry.message)).toEqual(['live', 'history']);
});

it('切换任务时取消旧订阅并忽略迟到的历史结果', async () => {
  let resolveOld!: (entries: RuntimeLogEntry[]) => void;
  vi.spyOn(jobsApi, 'jobEvents').mockImplementation((id) =>
    id === 'job-1'
      ? new Promise<RuntimeLogEntry[]>((resolve) => {
          resolveOld = resolve;
        })
      : Promise.resolve([]),
  );
  const signals: AbortSignal[] = [];
  vi.spyOn(jobsApi, 'streamJobEvents').mockImplementation((_id, _callback, signal) => {
    signals.push(signal);
    return Promise.resolve();
  });
  const { result, rerender } = renderHook(({ id }) => useJobEventLog(id), {
    initialProps: { id: 'job-1' },
  });
  rerender({ id: 'job-2' });
  expect(itemAt(signals, 0).aborted).toBe(true);
  await act(() => {
    resolveOld([{ sequence: 1, level: 'info', message: 'stale', fields: {}, created_at: '' }]);
    return Promise.resolve();
  });
  expect(result.current.jobLogs).toEqual([]);
});
