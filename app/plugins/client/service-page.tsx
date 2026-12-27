import type { RemoteNodeServices, MemoryPolicyServices } from '@contracts/services';
import { applyModelAliases } from '@shared/applyModelAliases';
import { modelAliasMap } from '@contracts/format/model-aliases';
import type { PageProps } from './client';
import type { JobResource } from '@contracts/api';
import { useId, useMemo, useRef, useState, useEffect } from 'react';
import { InferencePolicyView } from '@shared/features/connections/InferencePolicyView';
import { OptimizationPackagesView } from '@shared/features/connections/OptimizationPackagesView';
import { ModelAliasMappingView } from '@shared/features/connections/ModelAliasMappingView';
import { RemoteRoutingView } from '@shared/features/connections/RemoteRoutingView';
import { MemoryBudgetControlsView } from '@shared/features/connections/MemoryBudgetControlsView';
import { PrefixCacheControlsView } from '@shared/features/connections/PrefixCacheControlsView';
import { ApiListenerControls } from '@shared/features/connections/ApiListenerControls';
import { memoryPolicyPatch } from '@contracts/format/policy';
import { SectionLabel, SettingRow, TMPanel } from '@shared/ui/display';
import { CoreError } from './page-kit';

export function ServiceContent({
  values,
  models,
  api,
  write,
  tr,
  openSettings,
  go,
  refreshKey,
  selectedModel,
}: PageProps) {
  const [section, setSection] = useState('general');
  const [error, setError] = useState('');
  const [message, setMessage] = useState('');
  const [jobs, setJobs] = useState<JobResource[]>([]),
    completed = useRef(new Map<string, JobResource>());
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);
  const connectionScope = () => () => alive.current;
  const blocked = write.busy || write.unknown;
  const runtime = values.status?.value;
  const aliasServices = useMemo(
    () => ({
      modelAliases: async () => ({
        aliases: modelAliasMap(models, (await api.read('aliases')).aliases),
      }),
      configureModelAliases: async (aliases: Record<string, string>) =>
        write.run(() =>
          applyModelAliases(models, aliases, {
            aliases: async () => (await api.read('aliases')).aliases,
            setAlias: (alias, id) => api.setAlias(alias, id),
            removeAlias: (alias) => api.deleteAlias(alias),
          }),
        ),
    }),
    [api, models, write],
  );
  const memoryServices: MemoryPolicyServices = {
    memoryPolicy: () => api.read('memory_policy'),
    configureMemoryPolicy: async (input) => {
      const result = await write.run(() => api.configurePolicy(memoryPolicyPatch(input)));
      if (!result) return null;
      const id = crypto.randomUUID(),
        now = new Date().toISOString();
      completed.current.set(id, {
        id,
        kind: 'runtime.memory.configure',
        status: 'succeeded',
        payload: input,
        result: { ...result },
        cancel_requested: false,
        progress: 1,
        created_at: now,
        updated_at: now,
      });
      return { operation_id: id, status: 'succeeded' };
    },
    getJob: (id) => {
      const job = completed.current.get(id);
      return job ? Promise.resolve(job) : Promise.reject(new Error('Unknown local operation'));
    },
  };
  const remoteServices: RemoteNodeServices = {
    remoteNodes: async (refresh) =>
      (await api.read('nodes', { refresh })).nodes.map((n) => ({
        ...n,
        api_key_env: n.keyEnvironment,
        healthy: n.health?.healthy ?? false,
        models: Object.keys(n.models ?? {}),
        active_requests: 0,
        metrics: {},
        last_checked_at: n.health?.checkedAt,
        error: n.health?.error,
        created_at: '',
        updated_at: '',
      })),
    createRemoteNode: (n) =>
      write.run(() =>
        api.saveNode({
          id: crypto.randomUUID(),
          name: n.name,
          url: n.url,
          enabled: n.enabled,
          keyEnvironment: n.api_key_env || undefined,
        }),
      ),
    deleteRemoteNode: (id) => write.run(() => api.deleteNode(id)),
  };
  const controls = {
    runtime,
    jobs,
    services: memoryServices,
    connectionScope,
    addJob: (job: JobResource) => {
      setJobs((previous) => [job, ...previous].slice(0, 8));
    },
    notify: setMessage,
    writeBlocked: blocked,
  };
  const tabs: [string, string][] = [
    ['general', tr('常用', 'General')],
    ['cache', tr('缓存', 'Cache')],
    ['optimizations', tr('优化包', 'Optimizations')],
    ['advanced', tr('高级', 'Advanced')],
  ];
  const tabId = useId();
  const buttons = useRef<(HTMLButtonElement | null)[]>([]);
  function select(index: number) {
    setSection(tabs[index]![0]);
    setMessage('');
    setError('');
  }

  return (
    <div className="service-view">
      <div
        className="configuration-tabs"
        role="tablist"
        aria-label={tr('服务设置分类', 'Service settings sections')}
      >
        {tabs.map(([key, title], index) => (
          <button
            key={key}
            id={tabId + '-' + key}
            ref={(node) => {
              buttons.current[index] = node;
            }}
            type="button"
            role="tab"
            aria-selected={section === key}
            tabIndex={section === key ? 0 : -1}
            onClick={() => {
              select(index);
            }}
            onKeyDown={(event) => {
              const next =
                event.key === 'ArrowRight'
                  ? (index + 1) % tabs.length
                  : event.key === 'ArrowLeft'
                    ? (index + tabs.length - 1) % tabs.length
                    : event.key === 'Home'
                      ? 0
                      : event.key === 'End'
                        ? tabs.length - 1
                        : null;
              if (next === null) return;
              event.preventDefault();
              select(next);
              buttons.current[next]?.focus();
            }}
          >
            {title}
          </button>
        ))}
      </div>
      {values.policy?.error && <CoreError error={values.policy.error} />}
      {error && <CoreError error={{ message: error }} floating />}
      {message && (
        <p className="server-apply-state" role="status">
          {message}
        </p>
      )}
      {section === 'general' && (
        <div className="server-page">
          <SectionLabel title={tr('API 参数', 'API parameters')} />
          <TMPanel className="server-settings-panel">
            <div className="setting-list">
              <SettingRow
                title={tr('模型 ID', 'Model ID')}
                detail={tr('管理模型的对外名称。', 'Manage model names exposed to clients.')}
                trailing={
                  <div className="server-row-actions server-model-control">
                    <ModelAliasMappingView
                      key={refreshKey}
                      models={models.map((m) => m.name)}
                      selectedModel={models.find((m) => m.id === selectedModel)?.name || ''}
                      services={aliasServices}
                      connectionScope={connectionScope}
                      notify={setMessage}
                      writeBlocked={blocked}
                    />
                  </div>
                }
              />
              {openSettings && (
                <SettingRow
                  title={tr('Agent 连接', 'Agent connection')}
                  detail=""
                  trailing={
                    <button type="button" onClick={openSettings}>
                      {tr('提供商设置', 'Provider settings')}
                    </button>
                  }
                />
              )}
              {values.service?.error && <CoreError error={values.service.error} />}
              <ApiListenerControls
                value={values.service?.value}
                disabled={blocked}
                tr={tr}
                configureListener={(change) => write.run(() => api.configureListener(change))}
                configureAuthentication={(...args) =>
                  write.run(() => api.configureAuthentication(...args))
                }
              />
            </div>
          </TMPanel>
          <InferencePolicyView
            enabled={values.policy?.value?.mtpEnabled}
            ready={!!values.policy?.value}
            busy={blocked}
            tr={tr}
            changeMtp={(mtpEnabled) => void write.run(() => api.configurePolicy({ mtpEnabled }))}
          />
        </div>
      )}
      {section === 'cache' && (
        <div className="server-page">
          <SectionLabel title={tr('内存与缓存', 'Memory and cache')} />
          <TMPanel className="server-settings-panel">
            <div className="setting-list">
              <MemoryBudgetControlsView
                residency={
                  runtime?.memory_architecture === 'discrete'
                    ? tr('显存', 'VRAM')
                    : tr('内存', 'RAM')
                }
                {...controls}
              />
              <PrefixCacheControlsView
                budget={100 * 2 ** 30}
                connectionRevision={refreshKey}
                {...controls}
              />
            </div>
          </TMPanel>
          <p className="configuration-effect">
            {tr(
              '前缀清单、分层占用与缓存维护在资源页查看。',
              'Inspect prefix inventory, tier usage and cache maintenance on Resources.',
            )}
          </p>
        </div>
      )}
      {section === 'optimizations' && (
        <div className="server-page">
          <OptimizationPackagesView
            services={api}
            tr={tr}
            disabled={blocked}
            onDownload={() => {
              go('downloads', 'optimizations');
            }}
          />
        </div>
      )}
      {section === 'advanced' && (
        <div className="server-page">
          <RemoteRoutingView
            ready={true}
            connectionRevision={refreshKey}
            connectionScope={connectionScope}
            services={remoteServices}
            writeBlocked={blocked}
            reportError={setError}
            autoRefresh={false}
          />
        </div>
      )}
    </div>
  );
}
