import { memoryPolicyView, memoryPolicyPatch } from '@contracts/format/policy';
import type {
  RuntimeMemoryPolicy,
  PrefixCacheInventory,
  PrefixCacheFilters,
  PrefixCacheText,
  RuntimeAuthenticationPolicy,
  RuntimeContextPolicy,
  KvMemorySettings,
  KvQuantizationSettings,
  QsaKvStorageSettings,
  YarnContextInfo,
} from '@contracts/api/runtime-settings';
import type { RuntimePolicy } from '@contracts/api/native';
import { request, apiConnectionRevision, assertApiConnection } from './client';
import {
  cached,
  hardware,
  nativeStatus,
  modelObjects,
  nativeModels,
  invalidateNativeState,
  selectModel,
} from './state';
import { startOperation } from './operations';
import { readPrefixPages } from '@ui/services/readPrefixPages';
import { prefixInventory } from '@contracts/format/cache';
import { applyModelAliases } from '@ui/services/applyModelAliases';
import { modelAliasMap } from '@contracts/format/model-aliases';
import type {
  InstancePolicy,
  ListenerChange,
  SharedRuntimeApi,
  MemoryPolicyServices,
} from '@contracts/services';
import { visionInputs } from '@contracts/rules/capabilities';
import { servingView, resourceView, requestMetrics } from '@contracts/format/telemetry';
import type {
  RuntimeCapabilities,
  RuntimeInstance,
  RuntimeStatus,
  RuntimeResources,
  ServingStatistics,
  RuntimeModel,
  RuntimeMetricSnapshot,
  RuntimeLogEntry,
  RealtimeCapabilities,
  VoiceOutputComponentStatus,
  JobResource,
} from '@contracts/api';
import { hasRuntime, instanceView, selectRuntime, statusView } from '@contracts/format/runtime';
import { record, text, loadOptions, numeric } from '@contracts/format/native';
import { yarnLimits, defaultContextSize } from '@contracts/rules/load-context';
import { voiceApi } from './voice';
import { inspect, nativeLoadOptions } from './models';
import { jobsApi } from './jobs';
import type { MetricRow } from '@contracts/api/runtime';

type Policy = RuntimePolicy & { effectiveCacheDirectory: string | null };
const serverPolicy = () => cached('policy', () => request<Policy>('/api/server/policy'), 1000);
async function configureServerPolicy(value: Partial<RuntimePolicy>) {
  const policy = await request<Policy>('/api/server/policy', {
    method: 'PUT',
    body: JSON.stringify(value),
  });
  invalidateNativeState();
  return policy;
}
async function memoryPolicy(): Promise<RuntimeMemoryPolicy> {
  const [policy, h, models] = await Promise.all([serverPolicy(), hardware(), nativeModels()]);
  const current = await Promise.all(
    models.filter((m) => m.state === 'loaded').map((m) => nativeStatus(m.id)),
  );
  return memoryPolicyView(policy, h, current);
}
function configureMemoryPolicy(value: Partial<RuntimeMemoryPolicy>) {
  const next = memoryPolicyPatch(value);
  const job = startOperation('runtime.memory.configure', value, () => configureServerPolicy(next));
  return Promise.resolve({ operation_id: job.id });
}
const owners = new Map<string, string>();
let scope = -1;
function checkScope() {
  const current = apiConnectionRevision();
  if (scope !== current) {
    owners.clear();
    scope = current;
  }
  return current;
}

async function prefixCacheEntries(
  namespace?: string,
  offset = 0,
  signal?: AbortSignal,
  filters?: PrefixCacheFilters,
): Promise<PrefixCacheInventory> {
  const revision = checkScope();
  signal?.throwIfAborted();
  const models = (await nativeModels()).filter((m) => m.source === 'local');
  assertApiConnection(revision, signal);
  const pages = await readPrefixPages(
    models,
    namespace,
    filters,
    (id, query, token) => {
      assertApiConnection(revision, token);
      return modelObjects.cacheEntries(id, query, token);
    },
    signal,
  );
  assertApiConnection(revision, signal);
  const policy = await serverPolicy();
  assertApiConnection(revision, signal);
  if (namespace) owners.delete(namespace);
  else owners.clear();
  for (const { model, page } of pages) for (const ns of page.namespaces) owners.set(ns, model.id);
  return prefixInventory(pages, policy.effectiveCacheDirectory ?? '', offset, filters);
}
async function prefixCacheText(
  namespace: string,
  block: string,
  offset = 0,
  signal?: AbortSignal,
): Promise<PrefixCacheText> {
  const revision = checkScope();
  if (!owners.has(namespace)) await prefixCacheEntries(namespace, 0, signal);
  assertApiConnection(revision, signal);
  const owner = owners.get(namespace);
  if (!owner) return { available: false, reason: 'Cached prefix not found.' };
  const result = await modelObjects.cacheText(owner, namespace, block, offset, 16384, signal);
  assertApiConnection(revision, signal);
  return {
    available: true,
    text: result.text,
    total_tokens: result.tokens,
    offset,
    next_offset:
      offset + result.text.length < result.characters ? offset + result.text.length : null,
  };
}
async function purgePrefixCache(namespace?: string) {
  const revision = checkScope();
  if (namespace && !owners.has(namespace)) await prefixCacheEntries(namespace);
  assertApiConnection(revision);
  const list = (await nativeModels()).filter(
    (m) => m.source === 'local' && (!namespace || owners.get(namespace) === m.id),
  );
  let released_bytes = 0,
    removed_blocks = 0,
    failed_blocks = 0;
  for (const m of list) {
    assertApiConnection(revision);
    const r = await modelObjects.purgeCache(m.id, namespace);
    released_bytes += r.releasedBytes;
    removed_blocks += r.removed;
    failed_blocks += r.failed;
  }
  return { released_bytes, removed_blocks, failed_blocks };
}
async function runtimeInstances(): Promise<RuntimeInstance[]> {
  const list = (await nativeModels()).filter(hasRuntime);
  const statuses = await Promise.all(list.map((m) => nativeStatus(m.id)));
  return statuses.filter(hasRuntime).map(instanceView);
}
async function runtimeStatus(id?: string | null): Promise<RuntimeStatus> {
  const [list, hw, policy] = await Promise.all([nativeModels(), hardware(), serverPolicy()]);
  const m = selectRuntime(list, id);
  return {
    ...statusView(m ? await nativeStatus(m.id) : undefined, hw),
    mtp_service_enabled: policy.mtpEnabled,
    active_requests: list.reduce((n, m) => n + m.activeRequests, 0),
  };
}
async function runtimeCapabilities(id?: string | null): Promise<RuntimeCapabilities> {
  const models = await nativeModels();
  const model = id
    ? (models.find((m) => m.id === id) ?? models.find((m) => m.name === id))
    : models.find((m) => m.state === 'loaded');
  const c = model ? await modelObjects.capabilities(model.id) : {};
  const capability = record(c.model_capabilities);
  const { image_input, video_input, interleaved_vision } = visionInputs(c);
  return {
    ...c,
    model: model?.name ?? '',
    model_type: text(c.model_type),
    vision_available: image_input,
    mtp_available: !!c.mtp_available,
    duplex_available: !!c.duplex_available,
    model_capabilities: {
      architecture_family: '',
      source: '',
      ...capability,
      features: {
        text: true,
        audio_input: !!c.duplex_available,
        audio_output: !!c.duplex_available,
        full_duplex: !!c.duplex_available,
        mtp: !!c.mtp_available,
        ...record(capability.features),
        image_input,
        video_input,
        interleaved_vision,
      },
    },
  };
}
async function runtimeResources(signal?: AbortSignal): Promise<RuntimeResources> {
  const [h, sample] = await Promise.all([
    hardware(),
    request<{
      sampledAt: number;
      intervalMs: number;
      cpuPercent: number | null;
      gpuPercent: Record<string, number>;
    }>('/api/resources/monitor', { signal }),
  ]);
  return resourceView(h, sample);
}
async function servingStatistics(
  scope: 'session' | 'alltime',
  signal?: AbortSignal,
): Promise<ServingStatistics> {
  const totals = await request<Record<string, number | string | null>>(
    `/api/metrics/summary?scope=${scope}`,
    { signal },
  );
  const statuses = await Promise.all(
    (await nativeModels()).filter((m) => m.state === 'loaded').map((m) => nativeStatus(m.id)),
  );
  return servingView(totals, statuses, scope, String(totals.sessionStartedAt), Date.now() / 1000);
}
async function runtimeListener() {
  const s = await request<{
    listener: { host: string; port: number };
    configuredPort?: number;
    configuredHost?: string;
    hostOverride?: string;
  }>('/api/server');
  return {
    ...s.listener,
    configuredHost: s.configuredHost ?? s.listener.host,
    hostOverride: s.hostOverride,
    configuredPort: s.configuredPort ?? s.listener.port,
    configurable: true,
    anthropic_port: s.listener.port,
    shared_protocol_port: true,
  };
}
async function configureRuntimeListener(
  change: ListenerChange,
  _protocol: 'openai' | 'anthropic' = 'openai',
) {
  const body = typeof change === 'number' ? { port: change } : change;
  return request<{ host: string; port: number }>('/api/server/listener', {
    method: 'PUT',
    body: JSON.stringify(body),
  });
}
async function modelAliases() {
  const [aliases, models] = await Promise.all([modelObjects.aliases(), nativeModels()]);
  return { aliases: modelAliasMap(models, aliases) };
}
async function configureModelAliases(aliases: Record<string, string>) {
  const revision = apiConnectionRevision();
  return applyModelAliases(await nativeModels(), aliases, modelObjects, () =>
    assertApiConnection(revision),
  );
}
async function configureInstance(id: string, p: InstancePolicy) {
  const m = await selectModel(id);
  const settings = {
    ...m.settings,
    ...(p.pinned !== undefined ? { pinned: p.pinned } : {}),
    ...(p.idle_ttl_seconds !== undefined
      ? { idleTimeoutSeconds: p.idle_ttl_seconds ?? undefined }
      : {}),
  };
  if (p.dflash2_enabled !== undefined) Object.assign(settings, { draftEnabled: p.dflash2_enabled });
  if (p.mtp_enabled !== undefined) Object.assign(settings, { draftEnabled: p.mtp_enabled });
  await modelObjects.configure(m.id, settings);
  invalidateNativeState();
  return instanceView(await modelObjects.status(m.id));
}
export const runtimeApi = {
  servingStatistics,
  authenticationPolicy: (): Promise<RuntimeAuthenticationPolicy> => {
    return request<{ authentication: boolean; authenticationEnvironment: boolean }>(
      '/api/server',
    ).then((s) => ({
      enabled: s.authentication,
      has_key: s.authentication,
      environment: s.authenticationEnvironment,
    }));
  },
  configureAuthenticationPolicy: (
    enabled: boolean,
    apiKey?: string,
  ): Promise<RuntimeAuthenticationPolicy> => {
    return request<{ enabled: boolean; token?: string }>('/api/server/authentication', {
      method: 'PUT',
      body: JSON.stringify({ enabled, apiKey }),
    }).then((s) => ({ ...s, has_key: s.enabled }));
  },
  inferencePolicy: async (): Promise<{ mtp_enabled: boolean }> => {
    return { mtp_enabled: (await serverPolicy()).mtpEnabled };
  },
  configureInferencePolicy: (mtpEnabled: boolean): Promise<{ mtp_enabled: boolean }> => {
    return configureServerPolicy({ mtpEnabled }).then((p) => ({ mtp_enabled: p.mtpEnabled }));
  },
  prefixCacheEntries,
  prefixCacheText,
  purgePrefixCache,
  runtimeResources,
  modelAliases,
  configureModelAliases,
  memoryPolicy,
  configureMemoryPolicy,
  runtimeListener,

  configureRuntimeListener,

  runtimeCapabilities,

  runtimeStatus,

  runtimeModels: async (): Promise<RuntimeModel[]> => {
    return (await nativeModels())
      .filter((m) => m.state === 'loaded')
      .map((m) => ({ id: m.name, object: 'model', owned_by: 'tyloinfer' }));
  },

  runtimeInstances,

  configureInstance,

  runtimeMetrics: async (
    limit = 200,
    signal?: AbortSignal,
    since?: string,
  ): Promise<RuntimeMetricSnapshot[]> => {
    const result = await request<{ metrics: MetricRow[] }>(`/api/metrics?limit=${limit}`, {
      signal,
    });
    return result.metrics
      .filter((row) => !since || row.createdAt > since)
      .map((row) => ({
        sequence: row.id,
        instance_id: row.modelId,
        captured_at: row.createdAt,
        values: { last_request: requestMetrics(row) },
      }));
  },
  runtimeLogs: async (
    limit = 100,
    signal?: AbortSignal,
    after?: number,
  ): Promise<RuntimeLogEntry[]> => {
    const list = await nativeModels();
    const entries = (
      await Promise.all(
        list.map(async (m) =>
          (await modelObjects.logs(m.id, signal)).map((l, i) => ({
            sequence: Date.parse(l.time) * 1000 + i,
            instance_id: m.id,
            level: 'info' as const,
            message: l.message,
            fields: {},
            created_at: l.time,
          })),
        ),
      )
    ).flat();
    return entries
      .filter((l) => l.sequence > (after ?? 0))
      .sort((a, b) => a.sequence - b.sequence)
      .slice(-limit);
  },

  realtimeCapabilities: async (): Promise<RealtimeCapabilities> => {
    const c = await runtimeCapabilities();
    return { available: c.duplex_available, model_capabilities: c.model_capabilities };
  },

  voiceOutputComponent: async (): Promise<VoiceOutputComponentStatus> => {
    const [v, c] = await Promise.all([voiceApi.status(), runtimeCapabilities()]);
    return {
      id: 'voice-output',
      state: v.state === 'ready' ? 'ready' : v.state === 'downloading' ? 'installing' : 'missing',
      ready: v.state === 'ready',
      installed_bytes: v.state === 'ready' ? v.totalBytes : 0,
      total_bytes: v.totalBytes,
      repository: '',
      revision: '',
      active: v.state === 'ready' && c.duplex_available,
      supported_model_loaded: c.duplex_available,
      error: v.error,
    };
  },

  installVoiceOutputComponent: async (): Promise<{ operation_id: string; status: 'accepted' }> => {
    const d = await voiceApi.download();
    return { operation_id: d.id, status: 'accepted' };
  },

  activateVoiceOutputComponent: async (): Promise<{
    active: boolean;
    reason?: string;
    error?: string;
  }> => {
    const v = await runtimeApi.voiceOutputComponent();
    return { active: v.active, error: v.error ?? undefined };
  },

  reloadRuntime: async (contextSize: number, instanceId?: string): Promise<RuntimeStatus> => {
    const m = await selectModel(instanceId);
    await modelObjects.configure(m.id, { ...m.settings, contextSize });
    invalidateNativeState();
    return runtimeStatus(m.id);
  },

  contextPolicy: async (): Promise<RuntimeContextPolicy> => {
    const [configuration, models] = await Promise.all([
      modelObjects.configuration(),
      nativeModels(),
    ]);
    return {
      fallback_context_size: configuration.defaults.contextSize ?? defaultContextSize(),
      max_context_size: configuration.defaults.maxContextSize ?? null,
      model_overrides: Object.fromEntries(
        models.filter((m) => m.settings.contextSize).map((m) => [m.name, m.settings.contextSize!]),
      ),
      model_yarn_enabled: Object.fromEntries(models.map((m) => [m.name, m.settings.yarn ?? false])),
      model_kv_memory: Object.fromEntries(
        models.map((m) => [
          m.name,
          {
            placement: m.settings.kvPlacement ?? 'auto',
            allocation: m.settings.kvAllocation === 'preallocated' ? 'preallocated' : 'dynamic',
            ram_preallocated: m.settings.kvRamPreallocated,
          },
        ]),
      ),
      model_kv_quantization: Object.fromEntries(
        models
          .filter((m) => m.settings.kvQuantizationBits)
          .map((m) => [
            m.name,
            {
              enabled: true,
              bits: m.settings.kvQuantizationBits as KvQuantizationSettings['bits'],
              algorithm: 'turboquant',
            },
          ]),
      ),
      model_qsa_kv_offload: Object.fromEntries(
        models
          .filter((m) => m.settings.qsaKvBudgetBytes !== undefined)
          .map((m) => [
            m.name,
            {
              enabled: true,
              budget_bytes: m.settings.qsaKvBudgetBytes!,
              ram_budget_bytes: m.settings.qsaKvRamBudgetBytes,
            },
          ]),
      ),
    };
  },

  configureContextPolicy: async (
    policy: Pick<RuntimeContextPolicy, 'max_context_size'>,
  ): Promise<RuntimeContextPolicy> => {
    const c = await modelObjects.configuration();
    await modelObjects.configureModels({
      defaults: { ...c.defaults, maxContextSize: policy.max_context_size ?? undefined },
    });
    return runtimeApi.contextPolicy();
  },

  reloadGlobalContextCap: async (): Promise<JobResource> => {
    const c = await modelObjects.configuration(),
      targets = (await nativeModels()).filter((m) => m.state === 'loaded');
    return startOperation('runtime.context.configure', {}, async () => {
      for (const m of targets)
        await modelObjects.configure(m.id, {
          ...m.settings,
          maxContextSize: c.defaults.maxContextSize,
        });
    });
  },

  yarnContextInfo: async (instanceId: string): Promise<YarnContextInfo> => {
    const [model, analysis] = await Promise.all([selectModel(instanceId), inspect(instanceId)]);
    const limits = yarnLimits(record(analysis.config), analysis.architecture);
    const enabled = limits.supported && !!model.settings.yarn;
    return {
      supported: limits.supported,
      native_context: limits.native,
      maximum_context: limits.maximum,
      maximum_factor: limits.factor,
      enabled,
      effective_factor:
        enabled && limits.native
          ? Math.max(1, (model.settings.contextSize ?? limits.native) / limits.native)
          : 1,
    };
  },

  configureContext: async (
    contextSize: number | null,
    instanceId: string,
    yarnEnabled?: boolean,
    qsaKvOffload?: QsaKvStorageSettings,
    kvQuantization?: KvQuantizationSettings,
    kvMemory?: KvMemorySettings,
  ): Promise<JobResource> => {
    const revision = apiConnectionRevision();
    const model = await selectModel(instanceId),
      payload = {
        context_size: contextSize,
        instance_id: instanceId,
        yarn_enabled: yarnEnabled,
        qsa_kv_offload: qsaKvOffload,
        kv_quantization: kvQuantization,
        kv_memory: kvMemory,
      };
    assertApiConnection(revision);
    return startOperation(
      'runtime.context.configure',
      payload,
      async () => {
        const settings = await nativeLoadOptions(model.id, {
          ...model.settings,
          ...loadOptions(payload),
        });
        assertApiConnection(revision);
        return modelObjects.configure(model.id, settings);
      },
      async (signal) => (await modelObjects.get(model.id, signal)).loadProgress,
    );
  },

  clearRuntimeCache: async (
    instanceId?: string,
  ): Promise<RuntimeStatus & { released_snapshots: number }> => {
    const model = await selectModel(instanceId),
      result = await modelObjects.cache(model.id, 'clear');
    invalidateNativeState();
    return {
      ...(await runtimeStatus(model.id)),
      released_snapshots: numeric(result.released_snapshots),
    };
  },

  trimRuntimeCache: async (
    targetBytes = 0,
    instanceId?: string,
  ): Promise<RuntimeStatus & { released_bytes: number; target_bytes: number }> => {
    const model = await selectModel(instanceId),
      result = await modelObjects.cache(model.id, 'trim', { target_bytes: targetBytes });
    invalidateNativeState();
    return {
      ...(await runtimeStatus(model.id)),
      released_bytes: numeric(result.released_bytes),
      target_bytes: targetBytes,
    };
  },
} satisfies SharedRuntimeApi<AbortSignal>;
export const memoryServices = {
  memoryPolicy,
  configureMemoryPolicy,
  getJob: jobsApi.getJob,
} satisfies MemoryPolicyServices;
