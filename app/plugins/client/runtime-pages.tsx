import { OverviewModels, OverviewEndpoints } from '@shared/features/runtime/OverviewPanels';
import { runtimeModelNames } from '@shared/features/runtime/modelSelection';
import { RuntimeHeroView } from '@shared/features/runtime/RuntimeHeroView';
import { resolveRuntimeHero } from '@shared/features/runtime/runtimeHeroState';
import { MemoryHierarchy } from '@shared/features/runtime/MemoryHierarchy';
import { ResourceAllocationView } from '@shared/features/runtime/ResourceAllocationView';
import { ResourceMonitorView } from '@shared/features/runtime/ResourceMonitorView';
import { ServingStatisticsPanel, ServingTotalsPanel } from '@shared/features/runtime/ServingStatisticsPanel';
import { useServingFeed } from '@shared/features/runtime/useServingFeed';
import { residentMemoryCapacity } from '@shared/features/runtime/memoryArchitecture';
import { PrefixCacheOverview } from '@shared/features/runtime/PrefixCacheOverview';
import { ModelActivity } from '@shared/features/runtime/ModelActivity';
import { CacheBrowser } from './cache-browser.tsx';
import React, { useCallback, useEffect, useRef, useState } from 'react';
import { bytes, CoreError, Facts, ResourceDetails } from './page-kit.tsx';
import { ConfirmationDialog } from './shared-primitives.tsx';
function useModelRead(api, method, id, refreshKey, paused = false) {
  const [state, setState] = useState({ value: null, error: null });
  useEffect(() => {
    const controller = new AbortController(); let timer;
    setState({ value: null, error: null });
    async function read() { if (!id || paused) return; try { const value = await api[method](id, controller.signal); if (!controller.signal.aborted) setState({ value, error: null }); } catch (error) { if (!controller.signal.aborted) setState(current => ({ ...current, error })); } finally { if (!controller.signal.aborted) timer = setTimeout(read, 5000); } }
    void read(); return () => { controller.abort(); clearTimeout(timer); };
  }, [api, method, id, refreshKey, paused]);
  return state;
}
export function ModelSelection({ models, selected, onSelect, tr }) {
  return <label>{tr('模型', 'Model')}<select value={selected} onChange={event => onSelect(event.target.value)}><option value="">{tr('选择模型', 'Choose model')}</option>{models.map(model => <option key={model.id} value={model.id}>{model.name} · {model.state}</option>)}</select></label>;
}
export function OverviewContent({ values, inventory, models, api, tr, go, refreshKey, selectedModel, selectModel, loading }) {
  const instances = values.instances?.value?.data ?? inventory?.instances ?? [];
  const status = values.status?.value;
  const runtime = status?.instance_id && values.instances?.value &&
    !instances.some(item => item.id === status.instance_id)
    ? { ...status, instance_id: null, model: null, runtime_state: 'idle', max_context: null } : status;
  const currentModel = instances.find(item => item.id === selectedModel && ['ready', 'busy'].includes(item.state))?.model || '';
  const selectName = name => selectModel(instances.find(item => item.model === name)?.id || '');
  const [scope, setScope] = useState('session');
  const readServing = useCallback((scope, model, signal) => api.read('serving', { scope, ...(selectedModel ? { model: selectedModel } : {}) }, signal), [api, selectedModel]);
  const serving = useServingFeed(readServing, scope, currentModel || undefined, refreshKey);
  const statistics = selectedModel && !currentModel ? undefined : { value: serving.data, error: serving.error ? { message: serving.error } : null };
  const [connection, setConnection] = useState(null);
  const [connectionError, setConnectionError] = useState(null);
  const [copied, setCopied] = useState(null);
  const [copyError, setCopyError] = useState(null);
  const timer = useRef(null);
  useEffect(() => { const controller = new AbortController(); setConnection(null); setConnectionError(null); setCopied(null); setCopyError(null);
    if (api.connectionInfo) void api.connectionInfo(controller.signal).then(value => { if (!controller.signal.aborted) setConnection(value); }).catch(error => { if (!controller.signal.aborted) setConnectionError(error); });
    return () => { controller.abort(); clearTimeout(timer.current); };
  }, [api, refreshKey]);
  const endpoints = [
    { id: 'openai', name: 'OpenAI', label: tr('OpenAI 兼容端点', 'OpenAI-compatible endpoint'), url: connection?.openai_base_url || null },
    { id: 'anthropic', name: 'Anthropic', label: tr('Anthropic 兼容端点', 'Anthropic-compatible endpoint'), url: connection?.anthropic_base_url ? `${connection.anthropic_base_url}/messages` : null },
    { id: 'jev', name: 'Jev', label: tr('Jev 决策端点', 'Jev decision endpoint'), url: connection?.openai_base_url ? `${connection.openai_base_url}/systemone` : null },
  ];
  async function copyEndpoint(id, url) { try { await navigator.clipboard.writeText(url); setCopyError(null); setCopied(id); clearTimeout(timer.current); timer.current = setTimeout(() => setCopied(null), 1600); } catch (error) { setCopyError(error); } }
  const jobs = (values.jobs?.value?.data || []).map(job => ({ ...job, payload: { ...job.payload, model: inventory?.models.find(item => item.id === job.payload?.model)?.name || job.payload?.model } }));
  const modelHero = resolveRuntimeHero(runtime, instances, jobs);
  const heroState = modelHero.state;
  return <>
    <RuntimeHeroView runtime={runtime} modelHero={modelHero} endpoint={endpoints[0].url} modelHeroStatus={tr({ idle: '空闲', loading: '加载中', ready: '运行中', failed: modelHero.interrupted ? '加载中断' : '加载失败' }[heroState], { idle: 'Idle', loading: 'Loading', ready: 'Running', failed: modelHero.interrupted ? 'Interrupted' : 'Failed' }[heroState])} onModels={() => go('models')} tr={tr} />
    <OverviewModels names={runtimeModelNames([], instances)} instances={instances} runtime={runtime} selectedModel={currentModel} busy={loading} selectModel={selectName} tr={tr} />
    {values.status?.error && <CoreError error={values.status.error} />}
    <ServingStatisticsPanel data={statistics?.value || null} error={statistics?.error?.message || null} scope={scope} onScopeChange={setScope} model={currentModel} />
    {runtime && <MemoryHierarchy runtime={runtime} instances={instances} memoryCapacityBytes={residentMemoryCapacity(runtime)} compact />}
    {connectionError && <CoreError error={connectionError} />}
    {copyError && <CoreError error={copyError} />}
    <div className="overview-footer-grid">{connection && <OverviewEndpoints endpoints={endpoints} copied={copied} copyEndpoint={(id, url) => void copyEndpoint(id, url)} tr={tr} />}<ServingTotalsPanel data={statistics?.value || null} scope={scope} runtime={runtime || null} model={currentModel} /></div>
  </>;
}
export function ResourcesContent({ values, models, selectedModel, selectModel, api, write, tr, refreshKey }) {
  const runtime = values.status?.value;
  const [action, setAction] = useState(null); const [target, setTarget] = useState('0'); const [error, setError] = useState(null);
  const selected = models.find(model => model.id === selectedModel); const blocked = write.busy || write.unknown || selected?.state !== 'loaded';
  async function submit() { const bytes = Number(target) * 2 ** 30; if (action === 'trim' && (!Number.isFinite(bytes) || bytes < 0)) return; const result = await write.run(() => api.cache(selectedModel, action, action === 'trim' ? { target_bytes: Math.floor(bytes) } : {})); if (result) setAction(null); }
  return <><ResourceAllocationView runtime={runtime} instances={values.instances?.value?.data ?? []} refreshError={values.status?.error?.message || values.instances?.error?.message} tr={tr} />
    <ResourceMonitorView resources={values.resources?.value ?? null} runtime={runtime} error={values.resources?.error?.message || ''} tr={tr} />
    <ModelSelection models={models} selected={selectedModel} onSelect={selectModel} tr={tr} />
    {selected?.state === 'loaded' && <PrefixCacheOverview runtime={runtime} busy={blocked} onClear={() => setAction('clear')} onTrim={() => setAction('trim')} />}
    <CacheBrowser api={api} models={models} write={write} tr={tr} refreshKey={refreshKey} />
    <ConfirmationDialog open={Boolean(action)} tr={tr} title={action === 'clear' ? tr('清空模型缓存', 'Clear model cache') : tr('缩减模型缓存', 'Trim model cache')} confirmLabel={tr('确认', 'Confirm')} onCancel={() => setAction(null)} onConfirm={submit} disabled={blocked || action === 'trim' && (!Number.isFinite(Number(target)) || Number(target) < 0)} danger={action === 'clear'}><p>{selected?.name}</p>{action === 'trim' && <label>{tr('保留容量（GiB）', 'Retained capacity (GiB)')}<input type="number" min="0" step="0.1" value={target} onChange={event => setTarget(event.target.value)} /></label>}{error && <CoreError error={error} />}</ConfirmationDialog>
  </>;
}
export { LogsContent } from './logs-page.tsx';
