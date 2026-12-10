import type { ModelCapabilities, RuntimeCapabilities, RuntimeInstance, RuntimeMemoryResources, RuntimeModel, RuntimeStatus } from './types';

/** The native /runtime/instances wire contract; metrics remain backend-owned data. */
export interface NativeRuntimeInstance {
  instance_id: string;
  model: string;
  artifact_id: string;
  format?: string;
  backend: string;
  state: 'loaded' | 'unloading' | 'failed';
  context_size: number;
  default_max_tokens?: number;
  max_requests: number;
  active_requests: number;
  active_sessions?: number;
  queued_requests?: number;
  memory?: RuntimeMemoryResources;
  decisions_available?: boolean;
  dflash2_draft?: string | null;
  dflash2_enabled?: boolean;
  capabilities: ModelCapabilities;
  policy: { pin: boolean; idle_ttl_seconds: number | null };
  metrics_age_ms: number;
  metrics: Record<string, unknown> | [string, number][];
  session_metrics: Record<string, unknown> | [string, number][];
}

/** Adapt native instance identity and state without inventing device or memory telemetry. */
export function adaptNativeInstance(instance: NativeRuntimeInstance): RuntimeInstance {
  return {
    id: instance.instance_id,
    model: instance.model,
    artifact_id: instance.artifact_id,
    format: instance.format,
    backend: instance.backend,
    state: instance.state === 'loaded' ? instance.active_requests > 0 ? 'busy' : 'ready' : instance.state,
    devices: instance.memory?.devices?.map(device => device.device_id) ?? [],
    active_requests: instance.active_requests,
    active_sessions: instance.active_sessions,
    queued_requests: instance.queued_requests,
    memory: instance.memory,
    context_size: instance.context_size,
    default_max_tokens: instance.default_max_tokens,
    max_requests: instance.max_requests,
    decisions_available: instance.decisions_available,
    dflash2_draft: instance.dflash2_draft,
    dflash2_enabled: instance.dflash2_enabled,
    capabilities: instance.capabilities,
    pinned: instance.policy.pin,
    idle_ttl_seconds: instance.policy.idle_ttl_seconds,
    metrics_age_ms: instance.metrics_age_ms,
    metrics: Array.isArray(instance.metrics) ? Object.fromEntries(instance.metrics) : instance.metrics,
    session_metrics: Array.isArray(instance.session_metrics) ? Object.fromEntries(instance.session_metrics) : instance.session_metrics,
  };
}

/** Project Studio's basic runtime view from a single authoritative instance snapshot. */
export function projectNativeRuntime(instances: RuntimeInstance[], selectedModel: string, backend?: string, capacity?: Partial<RuntimeStatus>) {
  const instance = instances.find(item => item.model === selectedModel && item.state !== 'failed')
    ?? instances.find(item => item.state === 'ready' || item.state === 'busy')
    ?? instances[0];
  const runtime: RuntimeStatus = {
    ...capacity,
    source: 'native-instances',
    runtime_state: instance?.state ?? 'idle',
    ...(backend ? { backend } : {}),
    ...(instance ? {
      ...instance.metrics,
      ...instance.session_metrics,
      prefix_cache_supported: instance.session_metrics?.prefix_cache_supported === 1 ? 1 : 0,
      prefix_cache_hot_tier: instance.session_metrics?.prefix_cache_native_hot === 1 ? 'ram' : undefined,
      instance_id: instance.id,
      model: instance.model,
      weight_format: instance.format,
      backend: instance.backend,
      max_context: instance.context_size ?? undefined,
      ...(instance.default_max_tokens ? { sampling_defaults: { max_tokens: instance.default_max_tokens } } : {}),
      active_requests: instance.active_requests,
      model_capabilities: instance.capabilities,
      model_type: instance.capabilities?.architecture_family,
    } : {}),
  };
  const models: RuntimeModel[] = Array.from(new Set(instances
    .filter(item => item.state === 'ready' || item.state === 'busy').map(item => item.model)))
    .map(id => ({ id }));
  const capabilities: RuntimeCapabilities | null = instance?.capabilities ? {
    model: instance.model,
    model_type: instance.capabilities.architecture_family,
    model_capabilities: instance.capabilities,
    vision_available: instance.capabilities.features.image_input,
    mtp_available: instance.capabilities.features.mtp,
    duplex_available: instance.capabilities.features.full_duplex,
  } : null;
  return { runtime, models, capabilities };
}
