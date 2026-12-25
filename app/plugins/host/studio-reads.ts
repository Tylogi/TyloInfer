import { dirname } from 'node:path';
import { SharedRead } from '../../shared/inference/wait.ts';
import type { Model } from '../../shared/inference/models/model.ts';
import type { InferenceService } from '../../shared/inference/service.ts';
import { Directories } from '../../shared/inference/directories.ts';
import { ResourceMonitor } from '../../shared/inference/monitor.ts';
import { analysisView, artifactView, nativeCacheProfile, record } from '../../shared/views/nativeViews.ts';
import { hasRuntime, instanceView, selectRuntime, statusView, RuntimeCapabilityCache } from '../../shared/views/runtimeViews.ts';
import { servingView, resourceView } from '../../shared/views/telemetry.ts';
import { directoryView } from '../../shared/views/directories.ts';
import { memoryPolicyView } from '../../shared/views/policyViews.ts';
import { fields, id, object, text } from './validation.js';
import type { RpcCall } from './types.js';

const resources = new Set(['status', 'instances', 'catalog', 'serving', 'hardware', 'resources', 'directory', 'analysis', 'cache_profile', 'policy', 'memory_policy']);
export function resolveStudioRead(payload: any): RpcCall | null {
  if (!fields(payload, ['resource', 'model', 'scope', 'path'], ['resource']) || !resources.has(payload.resource)
    || payload.model !== undefined && !id(payload.model)
    || payload.scope !== undefined && !['session', 'alltime'].includes(payload.scope)
    || payload.path !== undefined && !text(payload.path, 4096)) return null;
  if (['analysis', 'cache_profile'].includes(payload.resource) && !payload.model) return null;
  return { kind: 'read', resource: payload.resource === 'analysis' ? 'model_analysis' : undefined,
    maintenance: ['analysis', 'cache_profile'].includes(payload.resource), validResult: object };
}

export function studioReads(inference: InferenceService) {
  const startedAt = new Date().toISOString();
  const directories = new Directories(() => inference.models.options.roots);
  const monitor = new ResourceMonitor();
  // Share a scan between the analysis and profile panels. Do not retain every
  // checkpoint's tensor table and expert list for the lifetime of the plugin.
  const pending = new Map<string, SharedRead<Record<string, unknown>>>();
  let recent: { id: string; details: Record<string, unknown> } | undefined;
  let expires: ReturnType<typeof setTimeout> | undefined;
  const inspection = (model: Model, signal?: AbortSignal, refresh = false) => {
    signal?.throwIfAborted();
    const id = model.id;
    if (!refresh && recent?.id === id) return recent.details;
    let sample = pending.get(id);
    if (!sample) {
      if (recent?.id === id) recent = undefined;
      const release = () => { if (pending.get(id) === sample) pending.delete(id); };
      sample = new SharedRead(async shared => {
        const details = await model.analysis(shared);
        shared.throwIfAborted();
        release();
        recent = { id, details };
        clearTimeout(expires);
        expires = setTimeout(() => { recent = undefined; }, 60_000);
        expires.unref();
        return details;
      }, release);
      pending.set(id, sample);
    }
    return sample.wait(signal);
  };
  let hw: { until: number; value: ReturnType<InferenceService['hardware']> } | undefined;
  const hardware = () => {
    if (inference.models.options.host) return inference.hardware();
    if (!hw || hw.until < Date.now()) {
      const value = inference.hardware();
      hw = { until: Date.now() + 1000, value };
      value.catch(() => { if (hw?.value === value) hw = undefined; });
    }
    return hw.value;
  };
  const capabilities = new RuntimeCapabilityCache();
  const statuses = async (signal?: AbortSignal) => {
    const list = await inference.models.list({}, signal);
    const states = await Promise.all(list.filter(hasRuntime).map(async m => {
      const model = await inference.models.get(m.id, signal);
      return capabilities.merge(await model.status(signal), shared => model.capabilities(shared), signal);
    }));
    return states.filter(hasRuntime);
  };
  return async (p: { resource: string; model?: string; scope?: 'session' | 'alltime'; path?: string }, signal?: AbortSignal) => {
    signal?.throwIfAborted();
    switch (p.resource) {
      case 'hardware': return hardware();
      case 'policy': return inference.models.policy.snapshot();
      case 'memory_policy': return memoryPolicyView(inference.models.policy.snapshot(), await hardware(), await statuses(signal));
      case 'status': {
        const [models, h] = await Promise.all([statuses(signal), hardware()]);
        const selected = selectRuntime(models, p.model);
        return { ...statusView(selected, h), source: 'native-instances', active_requests: models.reduce((n, m) => n + m.activeRequests, 0), mtp_service_enabled: inference.models.policy.mtpEnabled };
      }
      case 'instances': return { data: (await statuses(signal)).map(instanceView) };
      case 'resources': return resourceView(await hardware(), await monitor.sample());
      case 'serving': return servingView(inference.models.metricTotals(p.scope === 'alltime' ? undefined : startedAt) ?? {}, (await statuses(signal)).filter(m => !p.model || m.id === p.model), p.scope ?? 'session', startedAt);
      case 'catalog': return {
        directory: inference.models.options.roots.at(-1) ?? '',
        data: (await inference.models.list({ includeComponents: true }, signal)).filter(m => m.source === 'local').map(artifactView),
      };
      case 'analysis':
      case 'cache_profile': {
        const model = await inference.models.get(p.model!, signal);
        const details = await inspection(model, signal, p.resource === 'analysis');
        const cuda = (await hardware()).backend === 'cuda';
        return p.resource === 'analysis' ? analysisView(model.describe(), details, cuda)
          : { profile: nativeCacheProfile(details, cuda) };
      }
      case 'directory': {
        const file = p.model ? record((await (await inference.models.get(p.model, signal)).files())[0]).path : undefined;
        const path = typeof file === 'string' ? dirname(file) : p.path;
        return directoryView(await directories.browse(path));
      }
      default: throw new Error('Unknown studio resource');
    }
  };
}
