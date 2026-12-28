import type { RuntimeInstance, RuntimeMemoryResources, RuntimeStatus } from '../api/runtime.ts';
import type { ModelStatus, Hardware } from '../api/native.ts';
import { isModelCapabilities } from '../rules/capabilities.ts';
import { record, numeric, text } from './native.ts';

export function statusWithCapabilities(
  status: ModelStatus,
  capabilities: Record<string, unknown>,
): ModelStatus {
  const keys = [
    'backend',
    'model_capabilities',
    'decision_capabilities',
    'chat_template_capabilities',
    'vision_available',
    'mtp_available',
    'duplex_available',
    'video_available',
    'decisions_available',
  ];
  return {
    ...status,
    runtime: {
      ...Object.fromEntries(
        keys.filter((key) => key in capabilities).map((key) => [key, capabilities[key]]),
      ),
      ...status.runtime,
    },
  };
}

export function memoryView(s: Record<string, unknown>): RuntimeMemoryResources {
  const result: RuntimeMemoryResources & Record<string, unknown> = {
    resident_weight_bytes: null,
    kv_bytes: null,
    context_count: null,
    prefix_cache_blocks: null,
    ssd_experts: null,
    ssd_expert_bytes: null,
    ssd_ple: null,
    ssd_ple_bytes: null,
    ...record(s.memory),
  };
  const fields: Record<string, string> = {
    resident_weight_bytes: 'resident_weight_bytes',
    resident_buffer_bytes: 'resident_buffer_bytes',
    ram_expert_bytes: 'ram_expert_payload_bytes',
    ram_embedding_bytes: 'ram_embedding_bytes',
    ram_weight_bytes: 'ram_weight_bytes',
    ram_kv_bytes: 'qsa_kv_ram_bytes',
    ram_kv_limit_bytes: 'qsa_kv_ram_limit_bytes',
    prefix_cache_ram_bytes: 'prefix_cache_ram_bytes',
    prefix_cache_ram_limit_bytes: 'prefix_cache_ram_max_bytes',
    prefix_cache_ram_blocks: 'prefix_cache_ram_blocks',
    ssd_expert_bytes: 'ssd_expert_payload_bytes',
    ssd_ple_bytes: 'ssd_ple_payload_bytes',
    ssd_kv_bytes: 'qsa_kv_ssd_bytes',
    streaming_kv_resident_bytes: 'qsa_kv_resident_bytes',
    streaming_kv_budget_bytes: 'qsa_kv_budget_bytes',
    prefix_cache_bytes: 'prefix_cache_hot_bytes',
    prefix_cache_limit_bytes: 'prefix_cache_max_bytes',
    context_count: 'kv_cache_contexts',
    prefix_cache_blocks: 'prefix_cache_hot_blocks',
  };
  for (const [target, source] of Object.entries(fields))
    result[target] = typeof s[source] === 'number' ? s[source] : (result[target] ?? null);
  for (const [target, source] of Object.entries({
    ram_experts: 'ram_expert_enabled',
    ram_kv: 'qsa_kv_ram_enabled',
    ssd_experts: 'ssd_expert_enabled',
    ssd_ple: 'ssd_ple_enabled',
    ssd_kv: 'qsa_kv_ssd_enabled',
  }))
    result[target] = source in s ? !!s[source] : (result[target] ?? null);
  result.kv_bytes =
    typeof s.kv_cache_bytes === 'number' ? s.kv_cache_bytes : (result.kv_bytes ?? null);
  if (typeof s.kv_memory_ram_bytes === 'number' && s.kv_memory_ram_bytes > 0) {
    result.ram_kv_bytes = numeric(s.qsa_kv_ram_bytes) + s.kv_memory_ram_bytes;
    result.ram_kv = true;
  }
  const ids = new Set(
    Object.keys(s).flatMap((key) => /^gpu_(\d+)_resident_bytes$/.exec(key)?.[1] ?? []),
  );
  if (ids.size)
    result.devices = [...ids].map((device_id) => ({
      device_id,
      ...Object.fromEntries(
        [
          'resident_bytes',
          'resident_weight_bytes',
          'resident_buffer_bytes',
          'kv_bytes',
          'prefix_cache_bytes',
          'memory_total_bytes',
          'memory_available_bytes',
        ].flatMap((key) =>
          typeof s[`gpu_${device_id}_${key}`] === 'number'
            ? [[key, s[`gpu_${device_id}_${key}`]]]
            : [],
        ),
      ),
    }));
  return result;
}
type ActiveModel = ModelStatus & { state: Exclude<ModelStatus['state'], 'unloaded' | 'deleted'> };

export function hasRuntime(m: ModelStatus): m is ActiveModel {
  return (
    m.state === 'loaded' || m.state === 'loading' || m.state === 'unloading' || m.state === 'failed'
  );
}

function runtimeState(m: ActiveModel): RuntimeInstance['state'] {
  if (m.state !== 'loaded') return m.state;
  return m.activeRequests ? 'busy' : 'ready';
}

export function selectRuntime(models: ModelStatus[], id?: string | null) {
  if (id) {
    const exact = models.find((m) => m.id === id);
    if (exact) return hasRuntime(exact) ? exact : undefined;
    return models.find((m) => hasRuntime(m) && m.name === id);
  }
  return (
    models.find((m) => m.state === 'loaded') ??
    models.find((m) => m.state === 'loading') ??
    models.find((m) => m.state === 'unloading') ??
    models.find((m) => m.state === 'failed')
  );
}

export function instanceView(m: ModelStatus): RuntimeInstance {
  if (!hasRuntime(m)) throw new TypeError('Model has no runtime instance');
  const s = m.runtime ?? {},
    memory = memoryView(s);
  return {
    id: m.id,
    model: m.name,
    state: runtimeState(m),
    devices: m.settings.deviceIds ?? [],
    backend: text(s.backend, 'unknown'),
    active_requests: m.activeRequests,
    active_sessions: m.activeRequests,
    queued_requests: numeric(s.queued_requests),
    resident_bytes: numeric(s.resident_bytes, numeric(memory.resident_weight_bytes)),
    kv_bytes: memory.kv_bytes,
    memory,
    context_size: numeric(s.max_context, m.settings.contextSize),
    context_capacity: numeric(s.context_capacity, numeric(s.max_context)),
    pinned: m.settings.pinned ?? false,
    idle_ttl_seconds: m.settings.idleTimeoutSeconds || null,
    mtp_supported: !!s.mtp_available,
    mtp_available: !!s.mtp_available,
    dflash2_draft: m.settings.draftModelId,
    mtp_enabled: m.settings.draftEnabled !== false,
    native_mtp_draft: m.settings.mtpModelId,
    dflash2_enabled: !!m.settings.draftModelId && m.settings.draftEnabled !== false,
    qsa_kv_offload_supported: !!s.qsa_kv_offload_supported,
    kv_quantization_supported: !!s.kv_quantization_supported,
    kv_memory_supported: !!s.kv_memory_supported,
    kv_memory: {
      placement: m.settings.kvPlacement ?? 'auto',
      allocation: m.settings.kvAllocation === 'preallocated' ? 'preallocated' : 'dynamic',
    },
    error: m.error
      ? { code: 'model_failed', message: m.error, retryable: false, details: {} }
      : null,
  };
}
export function statusView(model: ModelStatus | undefined, hw: Hardware): RuntimeStatus {
  const m = model && hasRuntime(model) ? model : undefined;
  const s = m?.runtime ?? {};
  const state = m ? runtimeState(m) : 'idle';
  return {
    ...s,
    model_capabilities: isModelCapabilities(s.model_capabilities)
      ? s.model_capabilities
      : undefined,
    decision_capabilities: isModelCapabilities(s.decision_capabilities)
      ? s.decision_capabilities
      : undefined,
    source: 'native-instances',
    instance_id: m?.id,
    model: m?.name,
    runtime_state: state,
    reloading: state === 'loading',
    backend: text(s.backend, hw.backend ?? 'unknown'),
    memory_architecture: hw.memoryArchitecture,
    unified_memory: hw.memoryArchitecture === 'unified',
    host_memory_total_bytes: hw.host.totalBytes,
    host_memory_available_bytes: hw.host.availableBytes,
    device_memory_total_bytes: hw.devices.reduce((n, d) => n + (d.totalBytes ?? 0), 0),
    gpu_devices: hw.devices.map((d) => ({
      id: d.id,
      name: d.name,
      memory_total_bytes: d.totalBytes,
      memory_available_bytes: d.availableBytes,
      unified_memory: d.unified,
    })),
  };
}
