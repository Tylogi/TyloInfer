import { useEffect, useState } from 'react';
import { useRuntime } from '../../app/RuntimeProvider';
import { useSettings } from '../settings/SettingsProvider';
import { ScreenHeader } from '@shared/ui/display';
import { errorMessage } from '@shared/formatters';
import { modelObjects, type ModelMetric } from '../../shared/api/resources/modelObjects';

export function LogsPage() {
  const { models, selectedModel, setSelectedModel, connectionRevision } = useRuntime();
  const { tr } = useSettings();
  const [logs, setLogs] = useState<Array<{ time: string; message: string }>>([]);
  const [metrics, setMetrics] = useState<ModelMetric[]>([]);
  const [paused, setPaused] = useState(false);
  const [query, setQuery] = useState('');
  const [error, setError] = useState('');
  const [revision, setRevision] = useState(0);
  useEffect(() => {
    let current = true;
    let timer: ReturnType<typeof setTimeout>;
    async function refresh() {
      if (!selectedModel) {
        setLogs([]);
        setMetrics([]);
        return;
      }
      try {
        const [nextLogs, nextMetrics] = await Promise.all([
          modelObjects.logs(selectedModel),
          modelObjects.metrics(selectedModel),
        ]);
        if (current) {
          setLogs(nextLogs);
          setMetrics(nextMetrics);
          setError('');
        }
      } catch (cause) {
        if (current) setError(errorMessage(cause));
      } finally {
        if (current && !paused) timer = setTimeout(() => void refresh(), 2000);
      }
    }
    void refresh();
    return () => {
      current = false;
      clearTimeout(timer);
    };
  }, [selectedModel, connectionRevision, paused, revision]);
  const search = query.toLowerCase();
  function exportLogs() {
    const blob = new Blob(
      [
        JSON.stringify(
          {
            model: selectedModel,
            logs: logs.filter((log) => log.message.toLowerCase().includes(search)),
            generations: metrics.filter((item) =>
              JSON.stringify(item).toLowerCase().includes(search),
            ),
          },
          null,
          2,
        ),
      ],
      { type: 'application/json' },
    );
    const url = URL.createObjectURL(blob),
      link = document.createElement('a');
    link.href = url;
    link.download = `tyloinfer-logs-${new Date().toISOString().replaceAll(':', '-')}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 0);
  }
  return (
    <section className="dashboard-view">
      <ScreenHeader
        title={tr('日志', 'Logs')}
        subtitle={tr(
          '查看模型日志和已完成的生成。',
          'Inspect model logs and completed generations.',
        )}
        trailing={
          <>
            <button onClick={() => setPaused((value) => !value)}>
              {paused ? tr('继续更新', 'Resume') : tr('暂停更新', 'Pause')}
            </button>
            <button onClick={() => setRevision((value) => value + 1)}>
              {tr('刷新', 'Refresh')}
            </button>
          </>
        }
      />
      <label>
        {tr('模型', 'Model')}
        <select value={selectedModel} onChange={(event) => setSelectedModel(event.target.value)}>
          {models.map((model) => (
            <option key={model.id} value={model.id}>
              {model.name}
            </option>
          ))}
        </select>
      </label>
      <label>
        {tr('搜索', 'Search')}
        <input value={query} onChange={(event) => setQuery(event.target.value)} />
      </label>
      <button onClick={exportLogs}>{tr('导出筛选结果', 'Export filtered records')}</button>
      {error && <p role="alert">{error}</p>}
      <h2>{tr('模型日志', 'Model logs')}</h2>
      <pre className="log-content">
        {logs
          .filter((log) => log.message.toLowerCase().includes(search))
          .map((log) => `${new Date(log.time).toLocaleTimeString()} ${log.message}`)
          .join('\n') || tr('暂无日志', 'No logs')}
      </pre>
      <h2>{tr('生成记录', 'Generation records')}</h2>
      {metrics
        .filter((item) => JSON.stringify(item).toLowerCase().includes(search))
        .map((item) => (
          <details key={item.id}>
            <summary>
              {new Date(item.createdAt).toLocaleString()} · {item.usage?.total_tokens ?? 0} token
            </summary>
            <pre>{JSON.stringify({ usage: item.usage, metrics: item.metrics }, null, 2)}</pre>
          </details>
        ))}
    </section>
  );
}
