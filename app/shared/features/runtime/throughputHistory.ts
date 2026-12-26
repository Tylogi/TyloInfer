import type { liveThroughput } from './liveThroughput';

export interface ThroughputSample {
  at: number;
  value: number | null;
}
interface Trace {
  key: string;
  seenAt: number;
  average: number;
  tokens: number;
}
interface Run {
  keys: string[];
  active: boolean;
  concurrent: boolean;
  integral: number;
  seconds: number;
}
export interface ThroughputHistory {
  key: string;
  samples: ThroughputSample[];
  traces: Trace[];
  peak: number;
  run: Run;
}

export function emptyThroughputHistory(key = ''): ThroughputHistory {
  return {
    key,
    samples: [],
    traces: [],
    peak: 0,
    run: { keys: [], active: false, concurrent: false, integral: 0, seconds: 0 },
  };
}

export function appendThroughputSample(
  previous: ThroughputHistory,
  key: string,
  at: number,
  value: ReturnType<typeof liveThroughput>,
  delayed: boolean,
): ThroughputHistory {
  const history = previous.key === key ? previous : emptyThroughputHistory(key);
  const last = history.samples.at(-1);
  if (last && at < last.at) return history;
  const current = delayed ? null : (value.current ?? 0);
  const run =
    value.live && !history.run.active
      ? { keys: [], active: true, concurrent: false, integral: 0, seconds: 0 }
      : { ...history.run };
  // Integrate simultaneous samples, rather than adding averages from different intervals.
  if (history.run.active && last?.value != null && !delayed && at > last.at) {
    run.integral += last.value * (at - last.at);
    run.seconds += at - last.at;
  }
  run.active = value.live;
  run.concurrent ||= value.streams.length > 1;
  run.keys = [...new Set([...run.keys, ...value.streams.map((stream) => stream.key)])];
  const traces = new Map(history.traces.map((trace) => [trace.key, { ...trace }]));
  for (const stream of [
    ...value.finished.filter((stream) => traces.has(stream.key)),
    ...value.streams,
  ]) {
    traces.set(stream.key, {
      key: stream.key,
      seenAt: at,
      average: stream.average_decode_tps ?? stream.decode_tps,
      tokens: stream.generated_tokens,
    });
  }
  const samples = history.samples.filter((sample) => sample.at >= at - 60 && sample.at < at);
  samples.push({ at, value: current });
  return {
    key,
    samples,
    traces: [...traces.values()].filter(
      (trace) => trace.seenAt >= at - 60 || run.keys.includes(trace.key),
    ),
    run,
    peak: Math.max(history.peak, value.peak, current ?? 0),
  };
}
