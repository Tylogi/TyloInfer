import { useEffect, useState } from 'react';
import { useRuntime } from '../../app/RuntimeProvider';
import { useSettings } from '../settings/SettingsProvider';
import { ScreenHeader } from '@shared/ui/display';
import { errorMessage, formatBytes } from '@shared/formatters';
import { modelObjects, type ModelResources } from '../../shared/api/resources/modelObjects';
import { ModelConfiguration } from '../models/ModelConfiguration';
import { studioConfirm } from '../../studio';
import { ModelCacheInventory } from './ModelCacheInventory';
import { ModelsConfiguration } from '../models/ModelsConfiguration';

export function CachePage() {
  const {
    models,
    selected,
    selectedModel,
    setSelectedModel,
    runtime,
    refreshRuntime,
    connectionRevision,
  } = useRuntime();
  const { tr } = useSettings();
  const [resources, setResources] = useState<ModelResources | null>(null);
  const [target, setTarget] = useState('0');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  useEffect(() => {
    let current = true;
    void modelObjects
      .resources()
      .then((value) => {
        if (current) setResources(value);
      })
      .catch((cause) => {
        if (current) setError(errorMessage(cause));
      });
    return () => {
      current = false;
    };
  }, [connectionRevision, models.map((model) => `${model.id}:${model.state}`).join(',')]);
  async function cache(action: 'clear' | 'trim') {
    if (busy || !selected) return;
    if (
      action === 'clear' &&
      !(await studioConfirm(
        tr(
          '清除该模型的计算缓存？聊天记录不会删除。',
          'Clear this model’s computation cache? Chat history is kept.',
        ),
      ))
    )
      return;
    setBusy(true);
    setError('');
    try {
      await modelObjects.cache(
        selected.id,
        action,
        action === 'trim' ? { target_bytes: Number(target) * 1048576 } : {},
      );
      await refreshRuntime(false);
    } catch (cause) {
      setError(errorMessage(cause));
    } finally {
      setBusy(false);
    }
  }
  const reported = Object.entries(runtime ?? {}).filter(
    ([key, value]) =>
      (key.includes('bytes') || key.includes('cache') || key.includes('memory')) &&
      (typeof value === 'number' || typeof value === 'boolean' || typeof value === 'string'),
  );
  return (
    <section className="dashboard-view">
      <ScreenHeader
        title={tr('资源', 'Resources')}
        subtitle={tr(
          '查看模型资源并调整缓存预算。',
          'Inspect model resources and adjust cache budgets.',
        )}
      />
      {resources && (
        <dl>
          <div className="setting-row">
            <dt>{tr('已加载模型', 'Loaded models')}</dt>
            <dd>
              {resources.loadedModels} / {resources.maxModels}
            </dd>
          </div>
          <div className="setting-row">
            <dt>{tr('已预留内存预算', 'Reserved memory budget')}</dt>
            <dd>{formatBytes(resources.reservedMemoryBytes)}</dd>
          </div>
          <div className="setting-row">
            <dt>{tr('模型内存总预算', 'Total model memory budget')}</dt>
            <dd>
              {resources.memoryBudgetBytes === null
                ? tr('未设置', 'Not configured')
                : formatBytes(resources.memoryBudgetBytes)}
            </dd>
          </div>
        </dl>
      )}
      <ModelsConfiguration />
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
      {error && <p role="alert">{error}</p>}
      <dl>
        {reported.map(([key, value]) => (
          <div className="setting-row" key={key}>
            <dt>{key.replaceAll('_', ' ')}</dt>
            <dd>{key.includes('bytes') ? formatBytes(value) : String(value)}</dd>
          </div>
        ))}
      </dl>
      <div className="setting-row">
        <button
          disabled={busy || selected?.state !== 'loaded' || Boolean(selected.activeRequests)}
          onClick={() => void cache('clear')}
        >
          {tr('清除计算缓存', 'Clear computation cache')}
        </button>
        <label>
          {tr('目标大小（MiB）', 'Target size (MiB)')}
          <input
            type="number"
            min="0"
            value={target}
            onChange={(event) => setTarget(event.target.value)}
          />
        </label>
        <button
          disabled={busy || selected?.state !== 'loaded' || Boolean(selected.activeRequests)}
          onClick={() => void cache('trim')}
        >
          {tr('回收缓存', 'Trim cache')}
        </button>
      </div>
      {selected?.source === 'local' && (
        <ModelCacheInventory key={`${connectionRevision}:${selected.id}`} model={selected} />
      )}
      {selected?.source === 'local' && (
        <details>
          <summary>{tr('模型资源配置', 'Model resource configuration')}</summary>
          <ModelConfiguration
            key={`${connectionRevision}:${selected.id}`}
            model={selected}
            models={models}
            onSaved={() => refreshRuntime(false)}
          />
        </details>
      )}
    </section>
  );
}
