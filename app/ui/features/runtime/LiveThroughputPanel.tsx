import { useId, useState } from 'react';
import { Icon } from '../../primitives/display';
import { formatNumber } from '@contracts/format/numbers';
import type { ServingStatistics } from '@contracts/api/serving';
import { useSharedDisplay } from '../../primitives/presentation';
import { liveThroughput } from './liveThroughput';
import { appendThroughputSample, emptyThroughputHistory } from './throughputHistory';

interface Sample {
  at: number;
  value: number | null;
}

interface LiveThroughputPanelProps {
  data?: ServingStatistics | null;
  model?: string;
  error?: string | null;
}

export function LiveThroughputPanel({ data, model, error }: LiveThroughputPanelProps) {
  const { tr } = useSharedDisplay();
  const gradient = useId().replaceAll(':', '');
  const key = `${data?.started_at ?? ''}:${model ?? ''}`;
  const value = liveThroughput(data, model);
  const [history, setHistory] = useState(emptyThroughputHistory);
  const [last, setLast] = useState<LiveThroughputPanelProps>({});
  if (data && (last.data !== data || last.model !== model || last.error !== error)) {
    setLast({ data, model, error });
    setHistory(
      appendThroughputSample(
        history,
        key,
        data.sampled_at ?? data.started_at,
        value,
        Boolean(error || value.stale),
      ),
    );
  }
  const samples = history.key === key ? history.samples : [];
  const traces = history.key === key ? history.traces : [];
  const run = history.key === key ? history.run : emptyThroughputHistory().run;
  const concurrent = value.generating > 1 || run.concurrent;
  const displayedStreams = traces.filter((trace) => run.keys.includes(trace.key));
  const average = run.concurrent && run.seconds > 0 ? run.integral / run.seconds : value.average;
  const peak = Math.max(history.key === key ? history.peak : 0, value.peak);
  const end = samples.at(-1)?.at ?? 0;
  const maximum = Math.max(
    10,
    Math.ceil((Math.max(...samples.map((item) => item.value ?? 0), 1) * 1.15) / 10) * 10,
  );
  const x = (at: number) => Math.max(0, Math.min(640, ((at - end + 60) / 60) * 640));
  const y = (value: number) => 108 - Math.min(value / maximum, 1) * 96;
  const segmentsFor = (points: Sample[]) => {
    const segments: Sample[][] = [];
    for (const sample of points) {
      if (sample.value == null) {
        if (segments.at(-1)?.length) segments.push([]);
        continue;
      }
      if (!segments.length) segments.push([]);
      segments.at(-1)!.push(sample);
    }
    return segments.filter((segment) => segment.length > 1);
  };
  const segments = segmentsFor(samples);
  const line = (segment: Sample[]) =>
    segment
      .map(
        (point, index) =>
          `${index ? 'L' : 'M'}${x(point.at).toFixed(1)},${y(point.value!).toFixed(1)}`,
      )
      .join(' ');
  const lastPoint = samples.at(-1);
  const active = value.live && !error && !value.stale;
  const shown = error || value.stale ? null : active ? value.current : average;
  const progress = value.prompt > 0 ? Math.min(100, (value.processed / value.prompt) * 100) : 0;
  const status =
    error || value.stale
      ? tr('更新延迟', 'Update delayed')
      : active
        ? null
        : value.prefilling
          ? tr('预填充中', 'Prefilling')
          : run.concurrent
            ? null
            : value.last
              ? tr('最近一次', 'Last request')
              : tr('等待请求', 'Waiting');
  return (
    <section
      className={`throughput-panel${active ? ' is-live' : ''}`}
      aria-label={tr('实时吞吐', 'Live throughput')}
    >
      <div className="throughput-decode">
        <div className="throughput-heading">
          <span>
            <Icon name="waveform" size={16} />
            {concurrent ? tr('解码 · 总吞吐', 'Decode · Total throughput') : tr('解码', 'Decode')}
          </span>
          {status && (
            <span className="throughput-status">
              <i aria-hidden="true" />
              {status}
            </span>
          )}
        </div>
        <div className="throughput-readout-row">
          <div className="throughput-readout">
            <output aria-label={tr('解码速度', 'Decode speed')}>
              {formatNumber(shown ?? undefined, 1)}
            </output>
            <span>tok/s</span>
          </div>
          {concurrent && (
            <div className="throughput-streams" aria-label={tr('各请求速度', 'Per-request speeds')}>
              {displayedStreams.map((trace) => {
                const stream = value.streams.find((stream) => stream.key === trace.key);
                const speed =
                  error || value.stale ? null : stream ? stream.decode_tps : trace.average;
                return (
                  <div
                    className="throughput-stream"
                    key={trace.key}
                    data-stream={trace.key}
                    title={
                      stream
                        ? tr('生成中 · 实时速度', 'Generating · Live speed')
                        : tr('已结束 · 平均速度', 'Finished · Average speed')
                    }
                  >
                    <i aria-hidden="true" />
                    <output aria-label={tr('请求速度', 'Request speed')}>
                      {formatNumber(speed ?? undefined, 1)}
                    </output>
                    <small>tok/s</small>
                  </div>
                );
              })}
            </div>
          )}
        </div>
        <div
          className="throughput-chart"
          role="img"
          aria-label={tr('最近 60 秒的解码吞吐曲线', 'Decode throughput over the last 60 seconds')}
        >
          <svg viewBox="0 0 640 120" preserveAspectRatio="none" aria-hidden="true">
            <defs>
              <linearGradient id={gradient} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0" stopColor="currentColor" stopOpacity=".24" />
                <stop offset="1" stopColor="currentColor" stopOpacity="0" />
              </linearGradient>
            </defs>
            {[12, 44, 76, 108].map((row) => (
              <path key={row} d={`M0,${row}H640`} className="throughput-gridline" />
            ))}
            {segments.map((segment, index) => (
              <g key={index}>
                <path
                  d={`${line(segment)} L${x(segment.at(-1)!.at)},108 L${x(segment[0]!.at)},108 Z`}
                  fill={`url(#${gradient})`}
                />
                <path
                  d={line(segment)}
                  className="throughput-line"
                  vectorEffect="non-scaling-stroke"
                />
              </g>
            ))}
            {active && lastPoint?.value != null && (
              <circle
                className="throughput-beacon"
                cx={x(lastPoint.at)}
                cy={y(lastPoint.value)}
                r="3.5"
              />
            )}
          </svg>
          <span className="throughput-chart-ceiling">{formatNumber(maximum)} tok/s</span>
        </div>
        <div className="throughput-chart-axis">
          <span>−60s</span>
          <span>{tr('现在', 'now')}</span>
        </div>
        <div className="throughput-details">
          <div
            title={tr(
              '约 0.5 秒采样窗口的最高速度，首生成步不计入。',
              'Highest sampled rate, using roughly 0.5-second windows. The first generation step is excluded.',
            )}
          >
            <small>{tr('峰值', 'Peak')}</small>
            <strong aria-label={tr('峰值速度', 'Peak speed')}>
              {formatNumber(peak > 0 ? peak : undefined, 1)}
              <em>tok/s</em>
            </strong>
          </div>
          <div>
            <small>{concurrent ? tr('平均合计', 'Mean total') : tr('平均', 'Average')}</small>
            <strong>
              {formatNumber(average ?? undefined, 1)}
              <em>tok/s</em>
            </strong>
          </div>
          <div>
            <small>{tr('已生成', 'Generated')}</small>
            <strong>
              {formatNumber(
                concurrent
                  ? traces
                      .filter((trace) => run.keys.includes(trace.key))
                      .reduce((sum, trace) => sum + trace.tokens, 0)
                  : value.tokens,
              )}
              <em>tokens</em>
            </strong>
          </div>
        </div>
      </div>
      <div className={`throughput-prefill${value.prefilling ? ' is-reading' : ''}`}>
        <div className="throughput-heading">
          <span>
            <Icon name="text-forward" size={16} />
            {tr('预填充', 'Prefill')}
          </span>
        </div>
        <div className="throughput-prefill-value">
          <strong>{formatNumber(value.prefill ?? undefined, 1)}</strong>
          <span>tok/s</span>
        </div>
        <p>
          {value.prefilling
            ? tr('正在读取输入', 'Reading the prompt')
            : tr('最近一次输入处理', 'Last prompt processing')}
        </p>
        <div className="throughput-stage-track" aria-hidden="true">
          <span className={value.prefilling ? 'active' : ''}>{tr('输入', 'Input')}</span>
          <i />
          <span className={active ? 'active' : ''}>{tr('生成', 'Generate')}</span>
        </div>
        <div
          className="throughput-prefill-progress"
          role="progressbar"
          aria-label={tr('预填充进度', 'Prefill progress')}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={value.prefilling && value.prompt ? progress : undefined}
        >
          <i
            style={{ width: `${value.prefilling ? progress : value.last || active ? 100 : 0}%` }}
          />
        </div>
        <div className="throughput-prefill-count">
          {value.prefilling
            ? `${formatNumber(value.processed)} / ${formatNumber(value.prompt)} tokens`
            : value.completedPrompt != null
              ? `${formatNumber(value.completedPrompt)} tokens`
              : '—'}
        </div>
        <small className="throughput-cadence">{tr('每 0.5 秒更新', 'Updates every 0.5s')}</small>
      </div>
    </section>
  );
}
