import { yarnLimits, defaultContextSize } from '@contracts/rules/load-context';
import type {
  RuntimeStatus,
  RuntimeModel,
  RuntimeMetricSnapshot,
  RuntimeLogEntry,
  RealtimeCapabilities,
  VoiceOutputComponentStatus,
  JobResource,
} from '@contracts/api';
import { request } from '../client';
import * as native from '../nativeRuntime';
import * as cache from '../nativeCache';
import { voiceApi } from './voice';
import { modelObjects } from './modelObjects';
import { nativeModels, selectModel, invalidateNativeState } from '../nativeState';
import { startOperation } from '../operations';
import { loadOptions, record, numeric } from '@contracts/format/native';
import { inspect, nativeLoadOptions } from '../nativeModels';
import * as policy from '../nativePolicy';

import type {
  RuntimeMemoryPolicy,
  RuntimeAuthenticationPolicy,
  RuntimeContextPolicy,
  KvMemorySettings,
  KvQuantizationSettings,
  QsaKvStorageSettings,
  YarnContextInfo,
  QsaKvOffloadInfo,
  PrefixCacheGroup,
  PrefixCacheBlock,
  PrefixCacheInventory,
  PrefixCacheFilters,
  PrefixCacheText,
} from '@contracts/api/runtime-settings';

export type {
  RuntimeMemoryPolicy,
  RuntimeAuthenticationPolicy,
  RuntimeContextPolicy,
  KvMemorySettings,
  KvQuantizationSettings,
  QsaKvStorageSettings,
  YarnContextInfo,
  QsaKvOffloadInfo,
  PrefixCacheGroup,
  PrefixCacheBlock,
  PrefixCacheInventory,
  PrefixCacheFilters,
  PrefixCacheText,
};

export const runtimeApi = {
  servingStatistics: native.servingStatistics,
  authenticationPolicy(): Promise<RuntimeAuthenticationPolicy> {
    return request<{ authentication: boolean; authenticationEnvironment: boolean }>(
      '/api/server',
    ).then((s) => ({
      enabled: s.authentication,
      has_key: s.authentication,
      environment: s.authenticationEnvironment,
    }));
  },
  configureAuthenticationPolicy(
    enabled: boolean,
    apiKey?: string,
  ): Promise<RuntimeAuthenticationPolicy> {
    return request<{ enabled: boolean; token?: string }>('/api/server/authentication', {
      method: 'PUT',
      body: JSON.stringify({ enabled, apiKey }),
    }).then((s) => ({ ...s, has_key: s.enabled }));
  },
  async inferencePolicy(): Promise<{ mtp_enabled: boolean }> {
    return { mtp_enabled: (await policy.serverPolicy()).mtpEnabled };
  },
  configureInferencePolicy(mtpEnabled: boolean): Promise<{ mtp_enabled: boolean }> {
    return policy
      .configureServerPolicy({ mtpEnabled })
      .then((p) => ({ mtp_enabled: p.mtpEnabled }));
  },
  prefixCacheEntries: cache.prefixCacheEntries,
  prefixCacheText: cache.prefixCacheText,
  purgePrefixCache: cache.purgePrefixCache,
  runtimeResources: native.runtimeResources,
  modelAliases: native.modelAliases,
  configureModelAliases: native.configureModelAliases,
  memoryPolicy: policy.memoryPolicy,
  configureMemoryPolicy: policy.configureMemoryPolicy,
  runtimeListener: native.runtimeListener,

  configureRuntimeListener: native.configureRuntimeListener,

  runtimeCapabilities: native.runtimeCapabilities,

  runtimeStatus: native.runtimeStatus,

  async runtimeModels(): Promise<RuntimeModel[]> {
    return (await nativeModels())
      .filter((m) => m.state === 'loaded')
      .map((m) => ({ id: m.name, object: 'model', owned_by: 'tyloinfer' }));
  },

  runtimeInstances: native.runtimeInstances,

  configureInstance: native.configureInstance,

  async runtimeMetrics(
    limit = 200,
    signal?: AbortSignal,
    since?: string,
  ): Promise<RuntimeMetricSnapshot[]> {
    const result = await request<{
      metrics: { id: number; modelId: string; createdAt: string; metrics: RuntimeStatus }[];
    }>(`/api/metrics?limit=${limit}`, { signal });
    return result.metrics
      .filter((m) => !since || m.createdAt > since)
      .map((m) => ({
        sequence: m.id,
        instance_id: m.modelId,
        captured_at: m.createdAt,
        values: m.metrics,
      }));
  },

  async runtimeLogs(
    limit = 100,
    _signal?: AbortSignal,
    after?: number,
  ): Promise<RuntimeLogEntry[]> {
    const list = await nativeModels();
    const entries = (
      await Promise.all(
        list.map(async (m) =>
          (await modelObjects.logs(m.id)).map((l, i) => ({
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

  async realtimeCapabilities(): Promise<RealtimeCapabilities> {
    const c = await native.runtimeCapabilities();
    return { available: c.duplex_available, model_capabilities: c.model_capabilities };
  },

  async voiceOutputComponent(): Promise<VoiceOutputComponentStatus> {
    const [v, c] = await Promise.all([voiceApi.status(), native.runtimeCapabilities()]);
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

  async installVoiceOutputComponent(): Promise<{ operation_id: string; status: 'accepted' }> {
    const d = await voiceApi.download();
    return { operation_id: d.id, status: 'accepted' };
  },

  async activateVoiceOutputComponent(): Promise<{
    active: boolean;
    reason?: string;
    error?: string;
  }> {
    const v = await runtimeApi.voiceOutputComponent();
    return { active: v.active, error: v.error ?? undefined };
  },

  async reloadRuntime(contextSize: number, instanceId?: string): Promise<RuntimeStatus> {
    const m = await selectModel(instanceId);
    await modelObjects.configure(m.id, { ...m.settings, contextSize });
    invalidateNativeState();
    return native.runtimeStatus(m.id);
  },

  async contextPolicy(): Promise<RuntimeContextPolicy> {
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

  async configureContextPolicy(
    policy: Pick<RuntimeContextPolicy, 'max_context_size'>,
  ): Promise<RuntimeContextPolicy> {
    const c = await modelObjects.configuration();
    await modelObjects.configureModels({
      defaults: { ...c.defaults, maxContextSize: policy.max_context_size ?? undefined },
    });
    return runtimeApi.contextPolicy();
  },

  async reloadGlobalContextCap(): Promise<JobResource> {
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

  async yarnContextInfo(instanceId: string): Promise<YarnContextInfo> {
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

  async configureContext(
    contextSize: number | null,
    instanceId: string,
    yarnEnabled?: boolean,
    qsaKvOffload?: QsaKvStorageSettings,
    kvQuantization?: KvQuantizationSettings,
    kvMemory?: KvMemorySettings,
  ): Promise<JobResource> {
    const model = await selectModel(instanceId),
      payload = {
        context_size: contextSize,
        instance_id: instanceId,
        yarn_enabled: yarnEnabled,
        qsa_kv_offload: qsaKvOffload,
        kv_quantization: kvQuantization,
        kv_memory: kvMemory,
      };
    return startOperation(
      'runtime.context.configure',
      payload,
      async () =>
        modelObjects.configure(
          model.id,
          await nativeLoadOptions(model.id, { ...model.settings, ...loadOptions(payload) }),
        ),
      async () => (await modelObjects.get(model.id)).loadProgress,
    );
  },

  async clearRuntimeCache(
    instanceId?: string,
  ): Promise<RuntimeStatus & { released_snapshots: number }> {
    const model = await selectModel(instanceId),
      result = await modelObjects.cache(model.id, 'clear');
    invalidateNativeState();
    return {
      ...(await native.runtimeStatus(model.id)),
      released_snapshots: numeric(result.released_snapshots),
    };
  },

  async trimRuntimeCache(
    targetBytes = 0,
    instanceId?: string,
  ): Promise<RuntimeStatus & { released_bytes: number; target_bytes: number }> {
    const model = await selectModel(instanceId),
      result = await modelObjects.cache(model.id, 'trim', { target_bytes: targetBytes });
    invalidateNativeState();
    return {
      ...(await native.runtimeStatus(model.id)),
      released_bytes: numeric(result.released_bytes),
      target_bytes: targetBytes,
    };
  },
};
