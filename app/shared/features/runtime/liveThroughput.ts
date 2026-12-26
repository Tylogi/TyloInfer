import type { ServingStatistics } from '../../types/contracts/serving';

const rate = (value?: number | null) =>
  value != null && Number.isFinite(value) && value >= 0 ? value : null;

export function liveThroughput(data?: ServingStatistics | null, model?: string) {
  const activity = data?.activity.filter((item) => !model || item.model === model) ?? [];
  const requests = activity
    .filter((item) => item.active_requests > 0)
    .flatMap((item) => item.requests);
  const identify = (item: (typeof activity)[number], request: (typeof requests)[number]) => ({
    ...request,
    key: JSON.stringify([item.instance_id, request.id]),
  });
  const streams = activity
    .filter((item) => item.active_requests > 0)
    .flatMap((item) =>
      item.requests
        .filter((request) => request.phase === 'generating')
        .map((request) => identify(item, request)),
    );
  const finished = activity.flatMap((item) =>
    item.last_request ? [identify(item, item.last_request)] : [],
  );
  const generating = requests.filter((item) => item.phase === 'generating');
  const prefilling = requests.filter((item) => item.phase === 'prefilling');
  const last = activity
    .map((item) => item.last_request)
    .filter((item) => item != null)
    .sort((a, b) => b.updated_at - a.updated_at)[0];
  const stale = activity.some(
    (item) => item.active_requests > 0 && (item.sample_age_seconds ?? 0) > 3,
  );
  const live = generating.length > 0;
  const current =
    live && !stale ? generating.reduce((sum, item) => sum + (rate(item.decode_tps) ?? 0), 0) : null;
  const average = live
    ? generating.reduce(
        (sum, item) => sum + (rate(item.average_decode_tps ?? item.decode_tps) ?? 0),
        0,
      )
    : rate(last?.average_decode_tps ?? last?.decode_tps ?? data?.totals?.decode_tps);
  // Historical per-request peaks are never added across different time windows.
  const peak = Math.max(
    0,
    ...generating.map((item) => rate(item.peak_decode_tps) ?? 0),
    rate(last?.peak_decode_tps) ?? 0,
  );
  const prefill = prefilling.length
    ? prefilling.reduce((sum, item) => sum + (rate(item.prefill_tps) ?? 0), 0)
    : generating.length
      ? generating.reduce((sum, item) => sum + (rate(item.prefill_tps) ?? 0), 0)
      : rate(last?.prefill_tps ?? data?.totals?.prefill_tps);
  return {
    live,
    stale,
    current,
    average,
    peak,
    prefill,
    streams,
    finished,
    generating: generating.length,
    prefilling: prefilling.length,
    last,
    tokens: live
      ? generating.reduce((sum, item) => sum + item.generated_tokens, 0)
      : last?.generated_tokens,
    processed: prefilling.reduce(
      (sum, item) => sum + item.processed_tokens + (item.cached_tokens ?? 0),
      0,
    ),
    prompt: prefilling.reduce((sum, item) => sum + (item.prompt_tokens ?? 0), 0),
    completedPrompt: generating.length
      ? generating.reduce((sum, item) => sum + item.processed_tokens, 0)
      : last?.processed_tokens,
  };
}
