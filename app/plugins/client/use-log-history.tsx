import { useEffect, useState } from 'react';

export function useLogHistory(api, models, paused, refreshKey) {
  const [history, setHistory] = useState({ logs: [], requests: [], jobs: [], errors: {}, updatedAt: 0 });
  const ids = models.map(model => model.id).join(',');
  useEffect(() => {
    if (paused) return;
    const controller = new AbortController(); let timer;
    const jobs = () => api.jobs ? api.jobs(controller.signal) : Promise.resolve([]);
    async function read() {
      const values = await Promise.allSettled([
        Promise.all(models.map(async model => (await api.logs(model.id, controller.signal)).logs.map(row => ({ ...row,
          instance_id: model.id, fields: { ...row.fields, model: model.name },
          created_at: row.created_at ?? row.createdAt ?? row.time, message: row.message ?? row.text, level: row.level ?? 'info' })))).then(rows => rows.flat()),
        api.read('metrics', { limit: 500 }, controller.signal).then(value => value.metrics.map(row => ({
          key: row.id, instance_id: row.modelId, model: models.find(model => model.id === row.modelId)?.name,
          captured_at: row.createdAt ?? row.created_at,
          request: { ...row.metrics, ...row.usage, id: row.id, finish_reason: row.finishReason ?? row.metrics?.finish_reason,
            completed_at: row.createdAt ?? row.created_at,
            decode_tps: row.metrics?.decode_ms > 0 ? Math.max(0, (row.usage?.completion_tokens ?? 0) - (row.metrics?.first_step_tokens ?? 0)) * 1000 / row.metrics.decode_ms : undefined,
            prefill_tps: row.metrics?.prefill_ms > 0 ? (row.metrics.prefill_tokens ?? row.usage?.prompt_tokens ?? 0) * 1000 / row.metrics.prefill_ms : undefined } }))),
        jobs(),
      ]);
      if (controller.signal.aborted) return;
      setHistory(previous => {
        const next = { ...previous, errors: {}, updatedAt: Date.now(), refreshKey };
        ['logs', 'requests', 'jobs'].forEach((key, i) => {
          const result = values[i];
          if (result.status === 'fulfilled') next[key] = result.value.slice().sort((a, b) => Date.parse(b.updated_at ?? b.created_at ?? b.captured_at) - Date.parse(a.updated_at ?? a.created_at ?? a.captured_at)).slice(0, 500);
          else next.errors[key] = result.reason;
        });
        return next;
      });
      timer = setTimeout(read, 4000);
    }
    void read(); return () => { controller.abort(); clearTimeout(timer); };
  }, [api, ids, paused, refreshKey]);
  return history;
}
