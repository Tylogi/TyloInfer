import { ModelActivity } from '@shared/features/runtime/ModelActivity';
import { useEffect, useState } from 'react';
import { useConnectionScope } from '../../app/useConnectionScope';
import { useRuntime } from '../../app/RuntimeProvider';
import { useSettings } from '../settings/SettingsProvider';
import { Icon, ScreenHeader } from '@shared/ui/display';
import { errorMessage, formatBytes } from '@shared/formatters';
import {
  modelObjects,
  type ModelDescription,
  type ModelDeletion,
} from '../../shared/api/resources/modelObjects';
import { ModelConfiguration } from './ModelConfiguration';
import { Dialog } from '../../shared/ui/Dialog';
import '@shared/styles/configuration-layout.css';
import { isStudio, selectLocalModelDirectory } from '../../shared/platform/studio';

export function ModelsPage() {
  const { models, refreshRuntime, connectionRevision } = useRuntime();
  const { tr } = useSettings();
  const capture = useConnectionScope();
  const [path, setPath] = useState('');
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [unloading, setUnloading] = useState<ModelDescription | null>(null);
  const [settings, setSettings] = useState<ModelDescription | null>(null);
  const [deletion, setDeletion] = useState<{ model: ModelDescription; plan: ModelDeletion } | null>(
    null,
  );
  useEffect(() => {
    setUnloading(null);
    setBusy('');
    setError('');
    setDeletion(null);
    setSettings(null);
  }, [connectionRevision]);
  async function perform(id: string, action: (current: () => boolean) => Promise<unknown>) {
    if (busy) return;
    const current = capture();
    setBusy(id);
    setError('');
    try {
      await action(current);
      if (current()) await refreshRuntime(false);
    } catch (cause) {
      if (current()) setError(errorMessage(cause));
    } finally {
      if (current()) setBusy('');
    }
  }
  return (
    <section className="dashboard-view">
      <ScreenHeader
        title={tr('模型', 'Models')}
        subtitle={tr('发现、加载和配置模型。', 'Discover, load, and configure models.')}
        trailing={
          <button
            type="button"
            disabled={!!busy}
            onClick={() => void perform('refresh', () => modelObjects.list(true))}
          >
            <Icon name="refresh" size={14} />
            {tr('刷新', 'Refresh')}
          </button>
        }
      />
      <form
        className="setting-row"
        onSubmit={(event) => {
          event.preventDefault();
          void perform('register', async () => {
            await modelObjects.register(path);
            setPath('');
          });
        }}
      >
        <label>
          {tr('模型文件或目录', 'Model file or directory')}
          <input
            value={path}
            onChange={(event) => setPath(event.target.value)}
            required
            placeholder={tr('Server 所在机器上的路径', 'Path on the server machine')}
          />
        </label>
        <button type="submit" disabled={!!busy || !path.trim()}>
          {tr('添加模型', 'Add model')}
        </button>
      </form>
      <div className="setting-row">
        <button
          disabled={!!busy || !path.trim()}
          onClick={() => void perform('discover', () => modelObjects.discover(path))}
        >
          {tr('扫描目录', 'Scan directory')}
        </button>
        {isStudio() && (
          <button
            disabled={!!busy}
            onClick={() =>
              void perform('discover', async () => {
                const chosen = await selectLocalModelDirectory(path);
                if (chosen) {
                  setPath(chosen.path);
                  await modelObjects.discover(chosen.path);
                }
              })
            }
          >
            {tr('选择本机目录', 'Choose local directory')}
          </button>
        )}
      </div>
      {error && <p role="alert">{error}</p>}
      {!models.length ? (
        <p>
          {tr(
            '尚未发现模型。添加已有模型，或从下载页获取模型。',
            'No models found. Register an existing model or download one.',
          )}
        </p>
      ) : (
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>{tr('模型', 'Model')}</th>
                <th>{tr('来源', 'Source')}</th>
                <th>{tr('文件大小', 'File size')}</th>
                <th>{tr('状态', 'State')}</th>
                <th>{tr('操作', 'Actions')}</th>
              </tr>
            </thead>
            <tbody>
              {models.map((model) => (
                <tr key={model.id}>
                  <td>
                    {model.name}
                    <small>{model.id}</small>
                  </td>
                  <td>{model.source}</td>
                  <td>{formatBytes(model.bytes)}</td>
                  <td>
                    {model.state}
                    {model.activeRequests > 0 ? ` · ${model.activeRequests}` : ''}
                    {(model.state === 'loading' || (busy === model.id && model.state === 'unloaded')) &&
                      <ModelActivity id={model.id} read={modelObjects.status} loading />}
                    {model.error && <span role="alert">{model.error}</span>}
                  </td>
                  <td>
                    {model.source === 'local' && (
                      <>
                        {model.state === 'loaded' ? (
                          <button
                            disabled={!!busy}
                            onClick={() => setUnloading(model)}
                          >
                            {tr('卸载', 'Unload')}
                          </button>
                        ) : (
                          <button
                            disabled={
                              !!busy || model.state === 'loading' || model.state === 'unloading'
                            }
                            onClick={() =>
                              void perform(model.id, () => modelObjects.load(model.id))
                            }
                          >
                            {busy === model.id ? tr('正在加载…', 'Loading…') : tr('加载', 'Load')}
                          </button>
                        )}
                        <button disabled={!!busy} onClick={() => setSettings(model)}>
                          {tr('配置', 'Configure')}
                        </button>
                        <button
                          disabled={
                            !!busy ||
                            model.state === 'loaded' ||
                            model.state === 'loading' ||
                            model.activeRequests > 0
                          }
                          onClick={() =>
                            void perform(model.id, async (current) => {
                              const plan = await modelObjects.deletion(model.id);
                              if (current()) setDeletion({ model, plan });
                            })
                          }
                        >
                          {tr('删除文件', 'Delete files')}
                        </button>
                      </>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {unloading && (
        <Dialog open title={tr('卸载模型', 'Unload model')} closeLabel={tr('关闭', 'Close')}
          onOpenChange={open => { if (!open) setUnloading(null); }}>
          <p>{unloading.name} · {tr('活动请求', 'Active requests')} {unloading.activeRequests}</p>
          <button disabled={!!busy} onClick={() => {
            setUnloading(null);
            void perform(unloading.id, () => modelObjects.unload(unloading.id, unloading.activeRequests > 0));
          }}>{unloading.activeRequests ? tr('中止请求并卸载', 'Cancel requests and unload') : tr('确认卸载', 'Confirm unload')}</button>
        </Dialog>
      )}
      {settings && (
        <Dialog
          open
          title={`${tr('模型配置', 'Model configuration')} · ${settings.name}`}
          onOpenChange={(open) => {
            if (!open) setSettings(null);
          }}
          closeLabel={tr('关闭', 'Close')}
        >
          <ModelConfiguration
            key={`${connectionRevision}:${settings.id}`}
            model={settings}
            models={models}
            onSaved={() => refreshRuntime(false)}
          />
        </Dialog>
      )}
      {deletion && (
        <Dialog
          open
          title={tr('确认删除模型文件', 'Confirm model file deletion')}
          onOpenChange={(open) => {
            if (!open && !busy) setDeletion(null);
          }}
          closeLabel={tr('关闭', 'Close')}
        >
          <p>
            {deletion.model.name} · {formatBytes(deletion.plan.bytes)}
          </p>
          <ul>
            {deletion.plan.files.map((file) => (
              <li key={file.path}>{file.path}</li>
            ))}
          </ul>
          <button
            disabled={!!busy}
            onClick={() =>
              void perform(deletion.model.id, async () => {
                await modelObjects.remove(deletion.model.id, deletion.plan.token);
                setDeletion(null);
              })
            }
          >
            {tr('永久删除列出的文件', 'Permanently delete listed files')}
          </button>
        </Dialog>
      )}
    </section>
  );
}
