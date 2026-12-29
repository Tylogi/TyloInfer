import type {
  EngineLogEntry,
  ModelDescription,
  Hardware,
  ModelStatus,
  ResourceSample,
} from '../api/native.ts';
import { isRecord } from '../api/protocol.ts';
import type {
  MetricRow,
  RuntimeMetricSnapshot,
  RuntimeLogEntry,
  RuntimeRequestMetrics,
  ServingRequestActivity,
  ServingStatistics,
  RuntimeResources,
} from '../api/runtime.ts';
import { isFiniteNumber, isNumberArray, numeric, record } from './native.ts';

type Expert = NonNullable<ServingStatistics['activity'][number]['experts']>[number];

function isRequest(value: unknown): value is ServingRequestActivity {
  return (
    isRecord(value) &&
    typeof value.id === 'string' &&
    typeof value.phase === 'string' &&
    [
      'processed_tokens',
      'generated_tokens',
      'prefill_tps',
      'decode_tps',
      'elapsed_seconds',
      'updated_at',
    ].every((key) => isFiniteNumber(value[key])) &&
    [
      'prompt_tokens',
      'cached_tokens',
      'first_step_tokens',
      'average_decode_tps',
      'peak_decode_tps',
    ].every((key) => value[key] === undefined || isFiniteNumber(value[key]))
  );
}

function isExpert(value: unknown): value is Expert {
  return (
    isRecord(value) &&
    typeof value.id === 'string' &&
    Number.isInteger(value.layer) &&
    Number.isInteger(value.device) &&
    typeof value.sampled === 'boolean' &&
    isNumberArray(value.heat) &&
    isNumberArray(value.resident)
  );
}

export function servingView(
  totals: Record<string, unknown>,
  statuses: ModelStatus[],
  scope: 'session' | 'alltime',
  startedAt: string,
  sampledAt?: number,
): ServingStatistics {
  const prompt = numeric(totals.promptTokens),
    prefill = numeric(totals.prefillTokens),
    cached = numeric(totals.cachedTokens);
  const pp = numeric(totals.prefillMs),
    tg = numeric(totals.decodeMs);
  return {
    scope,
    started_at: Date.parse(startedAt) / 1000,
    sampled_at: sampledAt,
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
        const last = a.last_request ?? s.last_request;
        const experts = a.experts ?? s.experts;
        return {
          instance_id: m.id,
          model: m.name,
          state: m.activeRequests ? 'busy' : 'ready',
          active_requests: m.activeRequests,
          queued_requests: numeric(s.queued_requests),
          sample_age_seconds: 0,
          requests: Array.isArray(a.requests) ? a.requests.filter(isRequest) : [],
          last_request: isRequest(last) ? last : null,
          experts: Array.isArray(experts) ? experts.filter(isExpert) : undefined,
        };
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

function requestMetrics(row: MetricRow): RuntimeRequestMetrics {
  const ms = Date.parse(row.createdAt);
  const completion = row.usage?.completion_tokens;
  const prompt = row.usage?.prompt_tokens;
  const cached =
    record(row.usage?.prompt_tokens_details).cached_tokens ?? row.metrics?.cached_tokens;
  const prefill =
    row.metrics?.prefill_tokens ??
    (isFiniteNumber(prompt) ? Math.max(0, prompt - Math.max(0, numeric(cached))) : undefined);
  return {
    ...row.metrics,
    ...row.usage,
    id: String(row.id),
    finish_reason:
      typeof row.metrics?.finish_reason === 'string' ? row.metrics.finish_reason : undefined,
    completed_at: Number.isFinite(ms) ? ms / 1000 : undefined,
    decode_tps:
      isFiniteNumber(completion) && numeric(row.metrics?.decode_ms) > 0
        ? (Math.max(0, completion - numeric(row.metrics?.first_step_tokens)) * 1000) /
          numeric(row.metrics?.decode_ms)
        : undefined,
    prefill_tps:
      isFiniteNumber(prefill) && numeric(row.metrics?.prefill_ms) > 0
        ? (prefill * 1000) / numeric(row.metrics?.prefill_ms)
        : undefined,
  };
}

export function metricSnapshot(
  row: MetricRow,
  models: readonly ModelDescription[],
): RuntimeMetricSnapshot {
  return {
    sequence: row.id,
    model: models.find((model) => model.id === row.modelId)?.name,
    instance_id: row.modelId,
    captured_at: row.createdAt,
    values: { last_request: requestMetrics(row) },
  };
}

export function modelLogEntries(
  model: ModelDescription,
  logs: EngineLogEntry[],
): RuntimeLogEntry[] {
  return logs.map((row) => ({
    sequence: Date.parse(row.time),
    instance_id: model.id,
    fields: { model: model.name },
    created_at: row.time,
    message: row.message,
    level: 'info',
  }));
}
