import { metricSnapshot, modelLogEntries } from '@contracts/format/telemetry';
import type { ModelDescription } from '@contracts/api/native';
import { useLogFeed } from '@ui/features/runtime/useLogFeed';
import type { PageApi } from './page-api';

export function useLogHistory(
  api: PageApi,
  models: ModelDescription[],
  paused: boolean,
  refreshKey: number,
  active = true,
) {
  return useLogFeed({
    source: JSON.stringify(models.map((model) => model.id).sort()),
    ready: active,
    paused,
    refreshKey,
    read: (signal) => [
      Promise.all(
        models.map(async (model) =>
          modelLogEntries(model, (await api.logs(model.id, signal)).logs),
        ),
      ).then((rows) => rows.flat()),
      api.read('metrics', { limit: 500 }, signal).then((value) =>
        value.metrics.map((row) => ({
          ...metricSnapshot(row),
          model: models.find((model) => model.id === row.modelId)?.name,
        })),
      ),
      api
        .jobs(signal)
        .then((rows) =>
          rows
            .toSorted((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at))
            .slice(0, 500),
        ),
    ],
  });
}
