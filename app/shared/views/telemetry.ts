import type { ResourceSample } from '../inference/monitor';
import type { Hardware } from '../inference/hardware.ts';
import type { ModelStatus } from '../inference/models/types.ts';
import type { ServingStatistics, RuntimeResources } from '../types/api.ts';
import { numeric, record } from './nativeViews.ts';

export function servingView(
  totals: Record<string, unknown>,
  statuses: ModelStatus[],
  scope: 'session' | 'alltime',
  startedAt: string,
): ServingStatistics {
  const prompt = numeric(totals.promptTokens),
    prefill = numeric(totals.prefillTokens),
    cached = numeric(totals.cachedTokens);
  const pp = numeric(totals.prefillMs),
    tg = numeric(totals.decodeMs);
  return {
    scope,
    started_at: Date.parse(startedAt) / 1000,
    totals: {
      completed_requests: numeric(totals.requests),
      prompt_tokens: prompt,
      prefill_tokens: prefill,
      completion_tokens: numeric(totals.completionTokens),
      cached_tokens: cached,
      prefill_tps: pp
        ? (numeric(totals.timedPrefillTokens ?? totals.prefillTokens) * 1000) / pp
        : null,
      decode_tps: tg
        ? (numeric(totals.timedDecodeTokens ?? totals.decodeTokens) * 1000) / tg
        : null,
      ttft_ms: typeof totals.ttftMs === 'number' ? totals.ttftMs : null,
      cache_hit_rate: prompt ? (100 * cached) / prompt : null,
    },
    activity: statuses
      .filter((m) => m.state === 'loaded')
      .map((m) => {
        const s = m.runtime ?? {},
          a = record(s.activity);
        return {
          ...a,
          instance_id: m.id,
          model: m.name,
          state: m.activeRequests ? 'busy' : 'ready',
          active_requests: m.activeRequests,
          queued_requests: numeric(s.queued_requests),
          sample_age_seconds: 0,
          requests: Array.isArray(a.requests) ? a.requests : [],
          last_request: a.last_request ?? s.last_request,
          experts: a.experts ?? s.experts,
        } as ServingStatistics['activity'][number];
      }),
  };
}

export function resourceView(h: Hardware, sample: ResourceSample): RuntimeResources {
  return {
    sampled_at: sample.sampledAt / 1000,
    interval_seconds: sample.intervalMs / 1000,
    cpu_name: h.cpuName,
    cpu_cores: h.cpuCores,
    cpu_utilization_percent: sample.cpuPercent,
    memory_total_bytes: h.host.totalBytes,
    memory_available_bytes: h.host.availableBytes,
    memory_used_bytes:
      h.host.totalBytes != null && h.host.availableBytes != null
        ? h.host.totalBytes - h.host.availableBytes
        : null,
    memory_bandwidth_bytes_per_second: null,
    memory_bandwidth_limit_bytes_per_second: null,
    memory_bandwidth_utilization_percent: null,
    gpus: h.devices.map((d) => ({
      id: d.id,
      name: d.name,
      utilization_percent: sample.gpuPercent[d.id] ?? null,
      memory_total_bytes: d.totalBytes,
      memory_available_bytes: d.availableBytes,
      memory_used_bytes:
        d.totalBytes != null && d.availableBytes != null ? d.totalBytes - d.availableBytes : null,
    })),
    disks: [],
    weights: [],
  };
}
