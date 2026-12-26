import type { PageProps } from './client';
import type { ServingStatistics } from '@shared/types/contracts/runtime';
import type { ServingReader } from '@shared/features/runtime/useServingFeed';
import { OverviewModels, OverviewEndpoints } from '@shared/features/runtime/OverviewPanels';
import { runtimeModelNames } from '@shared/features/runtime/modelSelection';
import { RuntimeHeroView } from '@shared/features/runtime/RuntimeHeroView';
import { resolveRuntimeHero } from '@shared/features/runtime/runtimeHeroState';
import { MemoryHierarchy } from '@shared/features/runtime/MemoryHierarchy';
import { ResourceAllocationView } from '@shared/features/runtime/ResourceAllocationView';
import { ResourceMonitorView } from '@shared/features/runtime/ResourceMonitorView';
import {
  ServingStatisticsPanel,
  ServingTotalsPanel,
} from '@shared/features/runtime/ServingStatisticsPanel';
import { useServingFeed } from '@shared/features/runtime/useServingFeed';
import { residentMemoryCapacity } from '@shared/features/runtime/memoryArchitecture';
import { PrefixCacheOverview } from '@shared/features/runtime/PrefixCacheOverview';
import { CacheBrowser } from './cache-inventory.tsx';
import { useCallback, useEffect, useRef, useState } from 'react';
import { CoreError } from './page-kit.tsx';
import { ConfirmationDialog } from './shared-primitives.tsx';
function ModelSelection({ models, selectedModel, selectModel, tr }: PageProps) {
  return (
    <label>
      {tr('模型', 'Model')}
      <select
        value={selectedModel}
        onChange={(event) => {
          selectModel(event.target.value);
        }}
      >
        <option value="">{tr('选择模型', 'Choose model')}</option>
        {models.map((model) => (
          <option key={model.id} value={model.id}>
            {model.name} · {model.state}
          </option>
        ))}
      </select>
    </label>
  );
}
export function OverviewContent({
  values,
  jobs,
  api,
  tr,
  go,
  refreshKey,
  selectedModel,
  selectModel,
  loading,
}: PageProps) {
  const instances = values.instances?.value?.data ?? [];
  const status = values.status?.value ?? null;
  const runtime =
    status?.instance_id &&
    values.instances?.value &&
    !instances.some((item) => item.id === status.instance_id)
      ? {
          ...status,
          instance_id: undefined,
          model: undefined,
          runtime_state: 'idle',
          max_context: undefined,
        }
      : status;
  const currentModel =
    instances.find((item) => item.id === selectedModel && ['ready', 'busy'].includes(item.state))
      ?.model || '';
  const selectName = (name: string) => {
    selectModel(instances.find((item) => item.model === name)?.id || '');
  };
  const [scope, setScope] = useState<ServingStatistics['scope']>('session');
  const readServing = useCallback<ServingReader>(
    (scope, _model, signal) =>
      api.read('serving', { scope, ...(selectedModel ? { model: selectedModel } : {}) }, signal),
    [api, selectedModel],
  );
  const serving = useServingFeed(readServing, scope, currentModel || undefined, refreshKey);
  const statistics =
    selectedModel && !currentModel
      ? undefined
      : { value: serving.data, error: serving.error ? { message: serving.error } : null };
  const connection = values.service?.value;
  const [copied, setCopied] = useState<string | null>(null);
  const [copyError, setCopyError] = useState<unknown>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(
    () => () => {
      clearTimeout(timer.current);
    },
    [],
  );
  const endpoints = [
    {
      id: 'openai',
      name: 'OpenAI',
      label: tr('OpenAI 兼容端点', 'OpenAI-compatible endpoint'),
      url: connection?.openai_base_url || null,
    },
    {
      id: 'anthropic',
      name: 'Anthropic',
      label: tr('Anthropic 兼容端点', 'Anthropic-compatible endpoint'),
      url: connection?.anthropic_base_url ? `${connection.anthropic_base_url}/messages` : null,
    },
    {
      id: 'jev',
      name: 'Jev',
      label: tr('Jev 决策端点', 'Jev decision endpoint'),
      url: connection?.openai_base_url ? `${connection.openai_base_url}/systemone` : null,
    },
  ];
  async function copyEndpoint(id: string, url: string) {
    try {
      await navigator.clipboard.writeText(url);
      setCopyError(null);
      setCopied(id);
      clearTimeout(timer.current);
      timer.current = setTimeout(() => {
        setCopied(null);
      }, 1600);
    } catch (error) {
      setCopyError(error);
    }
  }
  const modelHero = resolveRuntimeHero(runtime, instances, jobs);
  return (
    <>
      <RuntimeHeroView
        runtime={runtime}
        modelHero={modelHero}
        endpoint={endpoints[0]!.url}
        onModels={() => go('models')}
        tr={tr}
      />
      <OverviewModels
        names={runtimeModelNames([], instances)}
        instances={instances}
        runtime={runtime}
        selectedModel={currentModel}
        busy={Boolean(loading)}
        selectModel={selectName}
        tr={tr}
      />
      {values.status?.error && <CoreError error={values.status.error} />}
      <ServingStatisticsPanel
        data={statistics?.value || null}
        error={statistics?.error?.message || null}
        scope={scope}
        onScopeChange={setScope}
        model={currentModel}
      />
      {runtime && (
        <MemoryHierarchy
          runtime={runtime}
          instances={instances}
          memoryCapacityBytes={residentMemoryCapacity(runtime)}
          compact
        />
      )}
      {values.service?.error && <CoreError error={values.service.error} />}
      {Boolean(copyError) && <CoreError error={copyError} />}
      <div className="overview-footer-grid">
        {connection && (
          <OverviewEndpoints
            endpoints={endpoints}
            copied={copied}
            copyEndpoint={(id, url) => void copyEndpoint(id, url)}
            tr={tr}
          />
        )}
        <ServingTotalsPanel
          data={statistics?.value || null}
          scope={scope}
          runtime={runtime || null}
          model={currentModel}
        />
      </div>
    </>
  );
}
export function ResourcesContent(props: PageProps) {
  const { values, models, selectedModel, api, write, tr } = props;
  const runtime = values.status?.value ?? null;
  const [action, setAction] = useState<'clear' | 'trim' | null>(null);
  const [target, setTarget] = useState('0');
  const selected = models.find((model) => model.id === selectedModel);
  const blocked = write.busy || write.unknown || selected?.state !== 'loaded';
  async function submit() {
    if (!action) return;
    const bytes = Number(target) * 2 ** 30;
    if (action === 'trim' && (!Number.isFinite(bytes) || bytes < 0)) return;
    const result = await write.run(() =>
      api.cache(
        selectedModel,
        action,
        action === 'trim' ? { target_bytes: Math.floor(bytes) } : {},
      ),
    );
    if (result) setAction(null);
  }
  return (
    <>
      <ResourceAllocationView
        runtime={runtime}
        instances={values.instances?.value?.data ?? []}
        refreshError={values.status?.error?.message || values.instances?.error?.message}
        tr={tr}
      />
      <ResourceMonitorView
        resources={values.resources?.value ?? null}
        runtime={runtime}
        error={values.resources?.error?.message || ''}
        tr={tr}
      />
      <ModelSelection {...props} />
      {selected?.state === 'loaded' && (
        <PrefixCacheOverview
          runtime={runtime}
          busy={blocked}
          onClear={() => {
            setAction('clear');
          }}
          onTrim={() => {
            setAction('trim');
          }}
        />
      )}
      <CacheBrowser {...props} />
      <ConfirmationDialog
        open={Boolean(action)}
        tr={tr}
        title={
          action === 'clear'
            ? tr('清空模型缓存', 'Clear model cache')
            : tr('缩减模型缓存', 'Trim model cache')
        }
        confirmLabel={tr('确认', 'Confirm')}
        onCancel={() => {
          setAction(null);
        }}
        onConfirm={submit}
        disabled={
          blocked || (action === 'trim' && (!Number.isFinite(Number(target)) || Number(target) < 0))
        }
        danger={action === 'clear'}
      >
        <p>{selected?.name}</p>
        {action === 'trim' && (
          <label>
            {tr('保留容量（GiB）', 'Retained capacity (GiB)')}
            <input
              type="number"
              min="0"
              step="0.1"
              value={target}
              onChange={(event) => {
                setTarget(event.target.value);
              }}
            />
          </label>
        )}
      </ConfirmationDialog>
    </>
  );
}
export { LogsContent } from './logs-page.tsx';
