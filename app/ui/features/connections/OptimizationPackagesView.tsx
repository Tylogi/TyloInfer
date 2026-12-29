import { Switch } from '../../primitives/Switch';
import type { OptimizationServices } from '@contracts/services';
import { useEffectEvent, useEffect, useRef, useState } from 'react';
import { Icon, SectionLabel, SettingRow, TMPanel } from '../../primitives/display';

import type { OptimizationCatalog, OptimizationJob } from '@contracts/api/optimizations';
const terminal = new Set(['succeeded', 'failed', 'cancelled', 'interrupted']);

interface OptimizationPackagesViewProps {
  services: OptimizationServices<AbortSignal>;
  tr: (zh: string, en: string) => string;
  disabled?: boolean;
  reviewedCatalog?: OptimizationCatalog;
  mode?: 'manage' | 'download';
  onDownload?: () => void;
}

export function OptimizationPackagesView({
  services,
  tr,
  disabled = false,
  reviewedCatalog,
  mode = 'manage',
  onDownload,
}: OptimizationPackagesViewProps) {
  const [catalog, setCatalog] = useState<OptimizationCatalog | null>(reviewedCatalog ?? null);
  const [busy, setBusy] = useState(false);
  const [job, setJob] = useState<OptimizationJob | null>(reviewedCatalog?.active_install ?? null);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const lifetime = useRef<AbortController | null>(null);
  const pending = useRef(false);
  const running = job && !terminal.has(job.status);
  const blocked = disabled || busy || Boolean(running);
  const downloading = mode === 'download';
  const items = catalog?.data?.filter((item) => downloading || item.installed) ?? [];

  const [source, setSource] = useState({ services, mode, reviewedCatalog });
  if (
    source.services !== services ||
    source.mode !== mode ||
    source.reviewedCatalog !== reviewedCatalog
  ) {
    setSource({ services, mode, reviewedCatalog });
    setCatalog(reviewedCatalog ?? null);
    setBusy(false);
    setError('');
    setJob(reviewedCatalog?.active_install ?? null);
    setNotice('');
  }
  const loadError = useEffectEvent(() =>
    tr('未能读取优化包列表，请重试。', 'Could not load optimization packages. Please retry.'),
  );
  useEffect(() => {
    const controller = new AbortController();
    lifetime.current = controller;
    pending.current = false;
    if (reviewedCatalog) return () => controller.abort();
    void services
      .optimizations(downloading, controller.signal)
      .then((value) => {
        if (!controller.signal.aborted) {
          setCatalog(value);
          if (value.active_install) setJob(value.active_install);
        }
      })
      .catch((cause) => {
        if (!controller.signal.aborted)
          setError(cause instanceof Error ? cause.message : loadError());
      });
    return () => {
      controller.abort();
    };
  }, [services, downloading, reviewedCatalog]);

  useEffect(() => {
    if (!job || terminal.has(job.status) || !lifetime.current) return;
    const signal = lifetime.current.signal;
    const refreshJob = async () => {
      try {
        const updated = await services.optimizationJob(job.id, signal);
        if (signal.aborted) return;
        setJob(updated);
        if (updated.status === 'succeeded') {
          setCatalog(await services.optimizations(false, signal));
          setNotice(tr('安装完成。重新加载模型后启用。', 'Installed. Reload the model to use it.'));
        } else if (terminal.has(updated.status))
          setError(
            updated.error?.message ||
              tr('安装未完成，请重试。', 'Installation did not finish. Please retry.'),
          );
      } catch (cause) {
        if (!signal.aborted) {
          setError(cause instanceof Error ? cause.message : String(cause));
          setJob({ ...job });
        }
      }
    };
    const timer = setTimeout(() => void refreshJob(), 1000);
    return () => {
      clearTimeout(timer);
    };
  }, [job, services, tr]);

  async function run(action: (signal: AbortSignal) => Promise<void>) {
    if (blocked || pending.current || !lifetime.current) return;
    const signal = lifetime.current.signal;
    pending.current = true;
    setBusy(true);
    setError('');
    setNotice('');
    try {
      await action(signal);
    } catch (cause) {
      if (!signal.aborted) setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      pending.current = false;
      if (!signal.aborted) setBusy(false);
    }
  }
  return (
    <div className="optimization-packages">
      <SectionLabel title={tr('模型优化包', 'Model optimization packages')} />
      <TMPanel className="server-settings-panel">
        <div className="optimization-heading">
          <div>
            <h2>
              {downloading
                ? tr('下载优化包', 'Download optimization packages')
                : tr('已安装的优化包', 'Installed optimization packages')}
            </h2>
            <p>
              {downloading
                ? tr(
                    '自动匹配当前平台，安装后重新加载模型即可使用。',
                    'Matched to your platform. Reload the model after installation to use the package.',
                  )
                : tr(
                    '管理启用状态，下次加载模型时生效。',
                    'Manage enabled packages. Changes apply the next time a model loads.',
                  )}
            </p>
          </div>
          {downloading ? (
            <button
              type="button"
              disabled={blocked}
              onClick={() =>
                void run(async (signal) => {
                  setCatalog(await services.optimizations(true, signal));
                })
              }
            >
              <Icon name="refresh" size={14} />
              {tr('检查可用版本', 'Check available versions')}
            </button>
          ) : (
            onDownload && (
              <button type="button" onClick={onDownload}>
                <Icon name="download" size={14} />
                {tr('下载与更新', 'Download and update')}
              </button>
            )
          )}
        </div>
        {catalog?.globally_disabled && (
          <p className="configuration-effect">
            {tr(
              '启动参数已禁用所有优化包。',
              'All optimization packages are disabled by the startup configuration.',
            )}
          </p>
        )}
        {!catalog && !error && (
          <p className="optimization-empty" role="status">
            {tr('正在读取优化包…', 'Loading optimization packages…')}
          </p>
        )}
        {catalog?.backend && catalog.backend !== 'cuda' ? (
          <p className="configuration-effect">
            {tr(
              '当前优化包适用于 CUDA 后端。',
              'Current optimization packages support the CUDA backend.',
            )}
          </p>
        ) : (
          <div className="setting-list">
            {items.map((item) => (
              <SettingRow
                key={item.id}
                title={item.id === 'qwen4' ? 'Qwen4 · CUDA' : item.id}
                detail={
                  item.installed
                    ? tr('已安装 ', 'Installed ') +
                      item.installed_version +
                      (item.compatible
                        ? ''
                        : tr(' · 与当前 Core 不兼容', ' · incompatible with this Core'))
                    : tr('未安装', 'Not installed')
                }
                trailing={
                  <div className="optimization-actions">
                    {downloading &&
                      item.available_version &&
                      item.available_version !== item.installed_version && (
                        <button
                          type="button"
                          disabled={blocked || (item.busy ?? item.loaded)}
                          title={
                            (item.busy ?? item.loaded)
                              ? tr('更新前需要卸载模型。', 'Unload models before updating.')
                              : undefined
                          }
                          onClick={() =>
                            void run(async (signal) => {
                              setJob(
                                await services.installOptimization(
                                  item.id,
                                  item.available_version!,
                                  signal,
                                ),
                              );
                            })
                          }
                        >
                          {item.installed
                            ? tr('更新', 'Update')
                            : tr('下载并安装', 'Download and install')}
                          {!!item.download_bytes && (
                            <span className="optimization-download-size">
                              {Math.ceil(item.download_bytes / 2 ** 20)} MiB
                            </span>
                          )}
                        </button>
                      )}
                    {downloading &&
                      item.installed &&
                      item.available_version === item.installed_version && (
                        <span className="optimization-current">
                          {tr('已是最新版本', 'Up to date')}
                        </span>
                      )}
                    {!downloading && item.installed && (
                      <Switch
                        label={tr('启用 ', 'Enable ') + item.id}
                        checked={item.enabled}
                        disabled={blocked || !item.compatible || catalog?.globally_disabled}
                        onCheckedChange={(enabled) =>
                          void run(async (signal) => {
                            await services.configureOptimization(item.id, enabled, signal);
                            if (!signal.aborted) {
                              setCatalog(await services.optimizations(false, signal));
                              setNotice(
                                tr(
                                  '已保存。下次加载模型时生效。',
                                  'Saved. Applies the next time the model loads.',
                                ),
                              );
                            }
                          })
                        }
                      />
                    )}
                  </div>
                }
              />
            ))}
          </div>
        )}
        {catalog && items.length === 0 && (
          <p className="optimization-empty">
            {downloading
              ? tr(
                  '点击“检查可用版本”获取适合当前平台的优化包。',
                  'Check available versions to find packages for this platform.',
                )
              : tr('尚未安装优化包。', 'No optimization packages installed.')}
          </p>
        )}
        {downloading && catalog?.catalog_error && (
          <p role="status" className="configuration-effect">
            {tr(
              '暂时无法获取下载列表，已安装的优化包可继续使用。',
              'The download catalog is unavailable. Installed packages remain usable.',
            )}
          </p>
        )}
        {running && (
          <div className="optimization-progress" role="status">
            <span>{tr('正在下载安装…', 'Downloading and installing…')}</span>
            <progress max={1} value={typeof job.progress === 'number' ? job.progress : undefined} />
          </div>
        )}
        {notice && (
          <p role="status" className="configuration-effect">
            {notice}
          </p>
        )}
        {error && (
          <p role="alert" className="configuration-effect">
            {error}
          </p>
        )}
      </TMPanel>
    </div>
  );
}
