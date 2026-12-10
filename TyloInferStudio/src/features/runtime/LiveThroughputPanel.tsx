import { useEffect, useId, useState } from 'react';
import { Icon } from '../../app/display';
import { formatNumber } from '../../app/formatters';
import type { ServingStatistics } from '../../shared/api/contracts/runtime';
import { useSettings } from '../settings/SettingsProvider';
import { liveThroughput } from './liveThroughput';

type Sample = { at: number; value: number | null };

export function LiveThroughputPanel({ data, model, error }: { data?: ServingStatistics | null; model?: string; error?: string | null }) {
  const { tr } = useSettings();
  const gradient = useId().replaceAll(':', '');
  const key = `${data?.started_at ?? ''}:${model ?? ''}`;
  const value = liveThroughput(data, model);
  const [history, setHistory] = useState<{ key: string; samples: Sample[]; peak: number }>({ key: '', samples: [], peak: 0 });
  useEffect(() => {
    if (!data) return;
    const value = liveThroughput(data, model);
    const at = data.sampled_at ?? Date.now() / 1000;
    setHistory(previous => {
      const retained = previous.key === key ? previous.samples.filter(item => item.at >= at - 60 && item.at < at) : [];
      const current = error || value.stale ? null : value.current ?? 0;
      return { key, samples: [...retained, { at, value: current }],
        peak: Math.max(previous.key === key ? previous.peak : 0, value.peak, current ?? 0) };
    });
  }, [data, model, key, error]);
  const samples = history.key === key ? history.samples : [];
  const peak = Math.max(history.key === key ? history.peak : 0, value.peak);
  const end = samples.at(-1)?.at ?? 0;
  const maximum = Math.max(10, Math.ceil(Math.max(...samples.map(item => item.value ?? 0), 1) * 1.15 / 10) * 10);
  const x = (at: number) => Math.max(0, Math.min(640, (at - end + 60) / 60 * 640));
  const y = (value: number) => 108 - Math.min(value / maximum, 1) * 96;
  const segments: Sample[][] = [];
  for (const sample of samples) {
    if (sample.value == null) { if (segments.at(-1)?.length) segments.push([]); continue; }
    if (!segments.length) segments.push([]);
    segments.at(-1)!.push(sample);
  }
  const line = (segment: Sample[]) => segment.map((point, index) => `${index ? 'L' : 'M'}${x(point.at).toFixed(1)},${y(point.value!).toFixed(1)}`).join(' ');
  const lastPoint = samples.at(-1);
  const active = value.live && !error && !value.stale;
  const shown = error || value.stale ? null : active ? value.current : value.average;
  const progress = value.prompt > 0 ? Math.min(100, value.processed / value.prompt * 100) : 0;
  return <section className={`throughput-panel${active ? ' is-live' : ''}`} aria-label={tr('实时吞吐', 'Live throughput')}>
    <div className="throughput-decode">
      <div className="throughput-heading"><span><Icon name="waveform" size={16} />{tr('解码', 'Decode')}</span>
        <span className={`throughput-status${active ? ' active' : ''}`}><i aria-hidden="true" />
          {error || value.stale ? tr('更新延迟', 'Update delayed') : active
            ? value.generating > 1 ? tr(`${value.generating} 路 · 实时合计`, `${value.generating} streams · live total`) : tr('实时', 'Live')
            : value.prefilling ? tr('预填充中', 'Prefilling') : value.last ? tr('最近一次', 'Last request') : tr('等待请求', 'Waiting')}
        </span>
      </div>
      <div className="throughput-readout"><output aria-label={tr('解码速度', 'Decode speed')}>{formatNumber(shown ?? undefined, 1)}</output><span>tok/s</span></div>
      <div className="throughput-chart" role="img" aria-label={tr('最近 60 秒的解码吞吐曲线', 'Decode throughput over the last 60 seconds')}>
        <svg viewBox="0 0 640 120" preserveAspectRatio="none" aria-hidden="true">
          <defs><linearGradient id={gradient} x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="currentColor" stopOpacity=".24" /><stop offset="1" stopColor="currentColor" stopOpacity="0" /></linearGradient></defs>
          {[12, 44, 76, 108].map(row => <path key={row} d={`M0,${row}H640`} className="throughput-gridline" />)}
          {segments.filter(segment => segment.length > 1).map((segment, index) => <g key={index}>
            <path d={`${line(segment)} L${x(segment.at(-1)!.at)},108 L${x(segment[0].at)},108 Z`} fill={`url(#${gradient})`} />
            <path d={line(segment)} className="throughput-line" vectorEffect="non-scaling-stroke" />
          </g>)}
          {active && lastPoint?.value != null && <circle className="throughput-beacon" cx={x(lastPoint.at)} cy={y(lastPoint.value)} r="3.5" />}
        </svg>
        <span className="throughput-chart-ceiling">{formatNumber(maximum)} tok/s</span>
      </div>
      <div className="throughput-chart-axis"><span>−60s</span><span>{tr('现在', 'now')}</span></div>
      <div className="throughput-details">
        <div title={tr('约 0.5 秒采样窗口的最高速度，首生成步不计入。', 'Highest sampled rate, using roughly 0.5-second windows. The first generation step is excluded.')}><small>{tr('峰值', 'Peak')}</small><strong aria-label={tr('峰值速度', 'Peak speed')}>{formatNumber(peak > 0 ? peak : undefined, 1)}<em>tok/s</em></strong></div>
        <div><small>{value.generating > 1 ? tr('平均合计', 'Mean total') : tr('平均', 'Average')}</small><strong>{formatNumber(value.average ?? undefined, 1)}<em>tok/s</em></strong></div>
        <div><small>{tr('已生成', 'Generated')}</small><strong>{formatNumber(value.tokens)}<em>tokens</em></strong></div>
      </div>
    </div>
    <div className={`throughput-prefill${value.prefilling ? ' is-reading' : ''}`}>
      <div className="throughput-heading"><span><Icon name="text-forward" size={16} />{tr('预填充', 'Prefill')}</span></div>
      <div className="throughput-prefill-value"><strong>{formatNumber(value.prefill ?? undefined, 1)}</strong><span>tok/s</span></div>
      <p>{value.prefilling ? tr('正在读取输入', 'Reading the prompt') : tr('最近一次输入处理', 'Last prompt processing')}</p>
      <div className="throughput-stage-track" aria-hidden="true"><span className={value.prefilling ? 'active' : ''}>{tr('输入', 'Input')}</span><i /><span className={active ? 'active' : ''}>{tr('生成', 'Generate')}</span></div>
      <div className="throughput-prefill-progress" role="progressbar" aria-label={tr('预填充进度', 'Prefill progress')} aria-valuemin={0} aria-valuemax={100} aria-valuenow={value.prefilling && value.prompt ? progress : undefined}><i style={{ width: `${value.prefilling ? progress : value.last || active ? 100 : 0}%` }} /></div>
      <div className="throughput-prefill-count">{value.prefilling ? `${formatNumber(value.processed)} / ${formatNumber(value.prompt)} tokens`
        : value.completedPrompt != null ? `${formatNumber(value.completedPrompt)} tokens` : '—'}</div>
      <small className="throughput-cadence">{tr('每 0.5 秒更新', 'Updates every 0.5s')}</small>
    </div>
  </section>;
}
