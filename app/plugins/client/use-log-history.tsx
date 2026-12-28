import type { Operation } from '../../contracts/rpc/outcomes.ts';
import type { RuntimeLogEntry, RuntimeRequestMetrics } from '../../contracts/api/runtime.ts';
import { numeric } from '@contracts/format/native';
import type { PageApi } from './page-api';
import type { ModelDescription } from '../../contracts/api/native.ts';
import { useEffect, useLayoutEffect, useRef, useState } from 'react';

export interface LogRecord extends Partial<RuntimeLogEntry> {
  key?: string | number;
  id?: string | number;
  model?: string | null;
  request?: RuntimeRequestMetrics;
  payload?: Record<string, unknown>;
  result?: Record<string, unknown> | null;
  status?: Operation['status'];
  kind?: string;
  progress?: number;
  createdAt?: string;
  updated_at?: string;
  captured_at?: string;
  time?: string | number;
}

export interface LogHistory {
  logs: LogRecord[];
  requests: LogRecord[];
  jobs: Operation[];
  errors: unknown[];
  updatedAt: number;
  refreshKey: number;
}

function timestampSeconds(value: string) {
  const ms = Date.parse(value);
  return Number.isFinite(ms) ? ms / 1000 : undefined;
}

function newest<T>(
  result: PromiseSettledResult<T[]>,
  previous: T[],
  timestamp: (row: T) => string,
) {
  if (result.status === 'rejected') return previous;
  return result.value
    .toSorted((a, b) => Date.parse(timestamp(b)) - Date.parse(timestamp(a)))
    .slice(0, 500);
}

export const emptyHistory: LogHistory = {
  logs: [],
  requests: [],
  jobs: [],
  errors: [],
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
  const modelsRef = useRef(models);
  useLayoutEffect(() => {
    modelsRef.current = models;
  }, [models]);
  const modelIdentity = JSON.stringify(models.map((model) => model.id).sort());
  useEffect(() => {
    if (paused) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function read() {
      const models = modelsRef.current;
      const logsPromise: Promise<LogRecord[]> = Promise.all(
        models.map(async (model) =>
          (await api.logs(model.id, controller.signal)).logs.map((row) => ({
            instance_id: model.id,
            fields: { model: model.name },
            created_at: row.time,
            message: row.message,
            level: 'info' as const,
          })),
        ),
      ).then((rows) => rows.flat());
      const metricsPromise: Promise<LogRecord[]> = api
        .read('metrics', { limit: 500 }, controller.signal)
        .then((value) =>
          value.metrics.map((row) => ({
            key: row.id,
            instance_id: row.modelId,
            model: models.find((model) => model.id === row.modelId)?.name,
            captured_at: row.createdAt,
            request: {
              ...row.metrics,
              ...row.usage,
              id: String(row.id),
              finish_reason:
                typeof row.metrics?.finish_reason === 'string'
                  ? row.metrics.finish_reason
                  : undefined,
              completed_at: timestampSeconds(row.createdAt),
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
        );
      const jobsPromise: Promise<Operation[]> = api.jobs(controller.signal);
      const values = await Promise.allSettled([logsPromise, metricsPromise, jobsPromise]);
      if (controller.signal.aborted) return;
      const [logs, requests, jobs] = values;
      setHistory((previous) => ({
        logs: newest(logs, previous.logs, (row) => row.created_at ?? ''),
        requests: newest(requests, previous.requests, (row) => row.captured_at ?? ''),
        jobs: newest(jobs, previous.jobs, (row) => row.updated_at),
        errors: values.flatMap((result): unknown[] =>
          result.status === 'rejected' ? [result.reason as unknown] : [],
        ),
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
  }, [api, modelIdentity, paused, refreshKey]);
  return history;
}
