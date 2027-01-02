import type { GenerationRecord, ResponsePerformance } from '@contracts/api';
import type { Usage } from '@contracts/api/protocol';
import { isFiniteNumber, record } from '@contracts/format/native';

function isPerformance(
  metrics: Record<string, unknown>,
): metrics is Record<string, unknown> & ResponsePerformance {
  const sampling = record(metrics.sampling);
  return (
    [
      'prefill_tokens',
      'ttft_ms',
      'prefill_ms',
      'prefill_tps',
      'multimodal_ms',
      'model_prefill_ms',
      'decode_ms',
      'decode_tps',
      'generation_ms',
      'generation_tps',
    ].every((key) => isFiniteNumber(metrics[key])) &&
    ['processor_ms', 'complete_prefill_ms', 'complete_prefill_tps', 'complete_generation_ms'].every(
      (key) => metrics[key] === undefined || isFiniteNumber(metrics[key]),
    ) &&
    [
      'max_tokens',
      'temperature',
      'top_k',
      'top_p',
      'presence_penalty',
      'frequency_penalty',
      'repetition_penalty',
    ].every((key) => isFiniteNumber(sampling[key])) &&
    typeof sampling.enable_mtp === 'boolean' &&
    (sampling.enable_vision === undefined || typeof sampling.enable_vision === 'boolean') &&
    (sampling.reasoning_effort == null || typeof sampling.reasoning_effort === 'string') &&
    (sampling.seed == null || isFiniteNumber(sampling.seed)) &&
    (sampling.mtp_max_draft_tokens === undefined ||
      isFiniteNumber(sampling.mtp_max_draft_tokens)) &&
    Object.entries(metrics).every(
      ([key, value]) =>
        !key.startsWith('mtp_') ||
        (key === 'mtp_available' || key === 'mtp_used'
          ? typeof value === 'boolean'
          : isFiniteNumber(value)),
    )
  );
}

export function performanceMetrics(
  metrics: GenerationRecord['metrics'],
): ResponsePerformance | null {
  if (!metrics) return null;
  const normalized = { ...metrics };
  for (const key of ['mtp_available', 'mtp_used']) {
    const value = normalized[key];
    if (value === 0 || value === 1) normalized[key] = value === 1;
  }
  return isPerformance(normalized) ? normalized : null;
}

export function tokenUsage(metrics: GenerationRecord['metrics']): Usage | null {
  const { prompt_tokens, completion_tokens, total_tokens } = record(metrics?.usage);
  return isFiniteNumber(prompt_tokens) &&
    isFiniteNumber(completion_tokens) &&
    isFiniteNumber(total_tokens)
    ? { prompt_tokens, completion_tokens, total_tokens }
    : null;
}
