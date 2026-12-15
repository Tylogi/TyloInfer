import { dirname } from 'node:path';
import type { InferenceService } from '../../shared/inference/service.ts';
import { Directories } from '../../shared/inference/directories.ts';
import { ResourceMonitor } from '../../shared/inference/monitor.ts';
import { cacheProfile, decisionWeightMemory } from '../../shared/inference/models/cache-profile.ts';
import { analysisView, artifactView, record } from '../../shared/views/nativeViews.ts';
import { instanceView, statusView, statusWithCapabilities } from '../../shared/views/runtimeViews.ts';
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
    maintenance: ['analysis', 'catalog', 'cache_profile'].includes(payload.resource), validResult: object };
}

export function studioReads(inference: InferenceService) {
  const startedAt = new Date().toISOString();
  const directories = new Directories(() => inference.models.options.roots);
  const monitor = new ResourceMonitor();
  const inspections = new Map<string, { until: number; value: Promise<Record<string, unknown>> }>();
  const inspection = async (id: string, refresh = false) => {
    let cached = inspections.get(id);
    if (!cached || refresh || cached.until < Date.now()) {
      cached = { until: Date.now() + 60000, value: inference.models.get(id).then(model => model.analysis()) };
      inspections.set(id, cached);
      cached.value.catch(() => { if (inspections.get(id) === cached) inspections.delete(id); });
    }
    return cached.value;
  };
  let hw: { until: number; value: ReturnType<InferenceService['hardware']> } | undefined;
  const hardware = () => {
    if (!hw || hw.until < Date.now()) hw = { until: Date.now() + 1000, value: inference.hardware() };
    return hw.value;
  };
  const capabilities = new Map<string, { until: number; value: Promise<Record<string, unknown>> }>();
  const statuses = async () => {
    const list = await inference.models.list();
    for (const id of capabilities.keys()) if (!list.some(m => m.id === id && m.state === 'loaded')) capabilities.delete(id);
    return Promise.all(list.filter(m => m.state !== 'unloaded' && m.state !== 'deleted').map(async m => {
      const model = await inference.models.get(m.id), status = await model.status();
      if (m.state !== 'loaded') return status;
      let cached = capabilities.get(m.id);
      if (!cached || cached.until < Date.now()) {
        cached = { until: Date.now() + 60000, value: model.capabilities() }; capabilities.set(m.id, cached);
        cached.value.catch(() => { if (capabilities.get(m.id) === cached) capabilities.delete(m.id); });
      }
      return statusWithCapabilities(status, await cached.value);
    }));
  };
  return async (p: { resource: string; model?: string; scope?: 'session' | 'alltime'; path?: string }) => {
    switch (p.resource) {
      case 'hardware': return hardware();
      case 'policy': return inference.models.policy.snapshot();
      case 'memory_policy': return memoryPolicyView(inference.models.policy.snapshot(), await hardware(), await statuses());
      case 'status': {
        const [models, h] = await Promise.all([statuses(), hardware()]);
        const selected = p.model ? models.find(m => m.id === p.model) : models.find(m => m.state === 'loaded') ?? models[0];
        return { ...statusView(selected, h), source: 'native-instances', active_requests: models.reduce((n, m) => n + m.activeRequests, 0), mtp_service_enabled: inference.models.policy.mtpEnabled };
      }
      case 'instances': return { data: (await statuses()).map(instanceView) };
      case 'resources': return resourceView(await hardware(), await monitor.sample());
      case 'serving': return servingView(inference.models.metricTotals(p.scope === 'alltime' ? undefined : startedAt) ?? {}, (await statuses()).filter(m => !p.model || m.id === p.model), p.scope ?? 'session', startedAt);
      case 'catalog': return { directory: inference.models.options.roots.at(-1) ?? '', data: await Promise.all((await inference.models.list()).filter(m => m.source === 'local').map(async description => {
        try {
          const details = await inspection(description.id);
          return { ...artifactView(description, details), structured_decisions: !!details.structured_decisions,
            jev_weight_memory: details.structured_decisions ? decisionWeightMemory(record(details.config), details) : undefined };
        } catch (error) { return { ...artifactView(description), complete: false, loadable: false, error: error instanceof Error ? error.message : String(error) }; }
      })) };
      case 'analysis': {
        const model = await inference.models.get(p.model!);
        return analysisView(model.describe(), await inspection(p.model!, true));
      }
      case 'cache_profile': {
        const details = await inspection(p.model!);
        return { profile: cacheProfile(record(details.config), Object.keys(record(details.tensors)), (await hardware()).memoryArchitecture !== 'unified') };
      }
      case 'directory': {
        const file = p.model ? record((await (await inference.models.get(p.model)).files())[0]).path : undefined;
        const path = typeof file === 'string' ? dirname(file) : p.path;
        return directoryView(await directories.browse(path));
      }
      default: throw new Error('Unknown studio resource');
    }
  };
}
