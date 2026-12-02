import { useEffect, useState } from 'react';
import {
  modelObjects,
  type LoadOptions,
  type ModelsConfiguration as Configuration,
} from '../../shared/api/resources/modelObjects';
import { useRuntime } from '../../app/RuntimeProvider';
import { useSettings } from '../settings/SettingsProvider';
import { errorMessage } from '@shared/formatters';
import { LoadSettingsFields } from './ModelConfiguration';

export function ModelsConfiguration() {
  const { models, connectionRevision, refreshRuntime } = useRuntime(),
    { tr } = useSettings();
  const [configuration, setConfiguration] = useState<Configuration | null>(null),
    [defaults, setDefaults] = useState<LoadOptions>({}),
    [busy, setBusy] = useState(false),
    [error, setError] = useState('');
  useEffect(() => {
    let current = true;
    setConfiguration(null);
    void modelObjects
      .configuration()
      .then((value) => {
        if (current) {
          setConfiguration(value);
          setDefaults(value.defaults);
        }
      })
      .catch((cause) => {
        if (current) setError(errorMessage(cause));
      });
    return () => {
      current = false;
    };
  }, [connectionRevision]);
  const loaded = models.some(
    (model) => ['loaded', 'loading', 'unloading'].includes(model.state) || model.activeRequests > 0,
  );
  return (
    <details>
      <summary>{tr('全局模型配置', 'Global model configuration')}</summary>
      {error && <p role="alert">{error}</p>}
      {configuration && (
        <form
          onSubmit={(event) => {
            event.preventDefault();
            if (busy) return;
            setBusy(true);
            setError('');
            void modelObjects
              .configureModels({ ...configuration, defaults })
              .then(async (value) => {
                setConfiguration(value);
                await refreshRuntime();
              })
              .catch((cause) => setError(errorMessage(cause)))
              .finally(() => setBusy(false));
          }}
        >
          {loaded && (
            <p>
              {tr(
                '卸载模型后可修改全局配置。',
                'Unload models before changing global configuration.',
              )}
            </p>
          )}
          <label className="setting-row">
            {tr('同时加载模型数', 'Concurrent loaded models')}
            <input
              type="number"
              min="1"
              max="1024"
              value={configuration.maxModels}
              onChange={(event) =>
                setConfiguration({ ...configuration, maxModels: Number(event.target.value) })
              }
            />
          </label>
          <label className="setting-row">
            {tr('每个模型的并发请求数', 'Concurrent requests per model')}
            <input
              type="number"
              min="1"
              max="1024"
              value={configuration.maxRequests}
              onChange={(event) =>
                setConfiguration({ ...configuration, maxRequests: Number(event.target.value) })
              }
            />
          </label>
          <label className="setting-row">
            {tr('模型内存总预算（MiB）', 'Total model memory budget (MiB)')}
            <input
              type="number"
              min="1"
              placeholder={tr('由引擎决定', 'Engine default')}
              value={
                configuration.memoryBudgetBytes === null
                  ? ''
                  : configuration.memoryBudgetBytes / 1048576
              }
              onChange={(event) =>
                setConfiguration({
                  ...configuration,
                  memoryBudgetBytes: event.target.value
                    ? Number(event.target.value) * 1048576
                    : null,
                })
              }
            />
          </label>
          <label className="setting-row">
            {tr('优先使用已映射远端模型', 'Prefer mapped remote models')}
            <input
              type="checkbox"
              checked={configuration.preferRemote}
              onChange={(event) =>
                setConfiguration({ ...configuration, preferRemote: event.target.checked })
              }
            />
          </label>
          <label className="setting-row">
            {tr('远端失败后在本机生成', 'Generate locally after a remote failure')}
            <input
              type="checkbox"
              checked={configuration.localFallback}
              onChange={(event) =>
                setConfiguration({ ...configuration, localFallback: event.target.checked })
              }
            />
          </label>
          <LoadSettingsFields
            draft={defaults}
            setDraft={setDefaults}
            models={models}
            busy={busy || loaded}
          />
          <button disabled={busy || loaded}>
            {tr('应用全局配置', 'Apply global configuration')}
          </button>
        </form>
      )}
    </details>
  );
}
