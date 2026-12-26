import type { Operation } from '../host/operations';
import type { RpcPayload } from './types';
import { numeric } from '@shared/views/nativeViews';
import type { PageApi } from './page-api';
import type { ModelDescription } from './model-api';
import { useEffect, useState } from 'react';

function newest<T>(
  result: PromiseSettledResult<T[]>,
  previous: T[],
  timestamp: (row: T) => string,
) {
  if (result.status === 'rejected') return previous;
  return result.value
    .sort((a, b) => Date.parse(timestamp(b)) - Date.parse(timestamp(a)))
    .slice(0, 500);
}

export const emptyHistory = {
  logs: Array<RpcPayload>(),
  requests: Array<RpcPayload>(),
  jobs: Array<Operation>(),
  errors: Array<unknown>(),
  updatedAt: 0,
  refreshKey: -1,
};

export function useLogHistory(
  api: PageApi,
  models: ModelDescription[],
  paused: boolean,
  refreshKey: number,
) {
  const [history, setHistory] = useState(emptyHistory);
  const ids = models.map((model) => model.id).join(',');
  useEffect(() => {
    if (paused) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function read() {
      const values = await Promise.allSettled([
        Promise.all(
          models.map(async (model) =>
            (await api.logs(model.id, controller.signal)).logs.map((row: RpcPayload) => ({
              ...row,
              instance_id: model.id,
              fields: { ...row.fields, model: model.name },
              created_at: row.created_at ?? row.createdAt ?? row.time,
              message: row.message ?? row.text,
              level: row.level ?? 'info',
            })),
          ),
        ).then((rows) => rows.flat()),
        api.read('metrics', { limit: 500 }, controller.signal).then((value) =>
          value.metrics.map((row) => ({
            key: row.id,
            instance_id: row.modelId,
            model: models.find((model) => model.id === row.modelId)?.name,
            captured_at: row.createdAt,
            request: {
              ...row.metrics,
              ...row.usage,
              id: row.id,
              finish_reason: row.metrics?.finish_reason,
              completed_at: row.createdAt,
              decode_tps:
                numeric(row.metrics?.decode_ms) > 0
                  ? (Math.max(
                      0,
                      (row.usage?.completion_tokens ?? 0) - numeric(row.metrics?.first_step_tokens),
                    ) *
                      1000) /
                    numeric(row.metrics?.decode_ms)
                  : undefined,
              prefill_tps:
                numeric(row.metrics?.prefill_ms) > 0
                  ? (numeric(row.metrics?.prefill_tokens, row.usage?.prompt_tokens) * 1000) /
                    numeric(row.metrics?.prefill_ms)
                  : undefined,
            },
          })),
        ),
        api.jobs(controller.signal),
      ]);
      if (controller.signal.aborted) return;
      const [logs, requests, jobs] = values;
      setHistory((previous) => ({
        logs: newest(logs, previous.logs, (row) => row.created_at),
        requests: newest(requests, previous.requests, (row) => row.captured_at),
        jobs: newest(jobs, previous.jobs, (row) => row.updated_at),
        errors: values.flatMap((result) => (result.status === 'rejected' ? [result.reason] : [])),
        updatedAt: Date.now(),
        refreshKey,
      }));
      timer = setTimeout(() => void read(), 4000);
    }
    void read();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [api, ids, paused, refreshKey]);
  return history;
}
