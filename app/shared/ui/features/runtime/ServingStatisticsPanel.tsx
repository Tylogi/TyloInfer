import { useState } from 'react';
import { Icon, MetricTile, SectionLabel, TMPanel } from '../../primitives/display';
import { ArrowDownLeftIcon } from '@phosphor-icons/react/ArrowDownLeft';
import { ArrowUpRightIcon } from '@phosphor-icons/react/ArrowUpRight';
import { formatDuration, formatNumber } from '@contracts/format/numbers';
import type { RuntimeStatus, ServingStatistics } from '@contracts/api/runtime';
import { useSharedDisplay } from '../../primitives/presentation';
import './serving.css';
import { LiveThroughputPanel } from './LiveThroughputPanel';
import { ExpertHeatmap } from './ExpertHeatmap';

interface StatisticsProps {
  data?: ServingStatistics | null;
  scope: ServingStatistics['scope'];
  model?: string;
}

type ServingStatisticsPanelProps = StatisticsProps & {
  error?: string | null;
  unavailable?: string;
  onScopeChange: (scope: ServingStatistics['scope']) => void;
};

export function ServingStatisticsPanel({
  data,
  error,
  unavailable,
  scope,
  onScopeChange,
  model,
}: ServingStatisticsPanelProps) {
  const { tr } = useSharedDisplay();
  const totals = data?.totals;
  const activity = data?.activity.filter((item) => !model || item.model === model);
  const active =
    activity?.filter((item) => item.active_requests > 0 || item.queued_requests > 0) ?? [];
  const concurrency = activity?.reduce((total, item) => total + item.active_requests, 0);
  const queued = activity?.reduce((total, item) => total + item.queued_requests, 0);
  return (
    <>
      <div className="serving-heading">
        <SectionLabel
          title={tr('服务统计', 'Serving statistics')}
          subtitle={model || tr('所有模型', 'All models')}
        />
        <div className="serving-scope" role="group" aria-label={tr('统计范围', 'Statistics scope')}>
          <button
            type="button"
            aria-pressed={scope === 'session'}
            onClick={() => {
              onScopeChange('session');
            }}
          >
            {tr('本次运行', 'Session')}
          </button>
          <button
            type="button"
            aria-pressed={scope === 'alltime'}
            onClick={() => {
              onScopeChange('alltime');
            }}
          >
            {tr('全部历史', 'All time')}
          </button>
        </div>
      </div>
      {unavailable && (
        <p className="configuration-effect" role="status">
          {unavailable}
        </p>
      )}
      <LiveThroughputPanel data={data} model={model} error={error} />
      <div className="metric-grid serving-summary">
        <MetricTile
          label={tr('首字延迟', 'TTFT')}
          value={formatNumber(totals?.ttft_ms ?? undefined, 1)}
          unit="ms"
          detail={tr('已完成请求平均值', 'Completed request average')}
          icon="clock"
        />
        <MetricTile
          label={tr('前缀复用', 'Prefix reuse')}
          value={
            totals?.cache_hit_rate == null ? '--' : `${formatNumber(totals.cache_hit_rate, 1)}%`
          }
          detail={
            totals?.completed_requests
              ? tr(
                  `已复用 ${formatNumber(totals.cached_tokens)} tokens`,
                  `${formatNumber(totals.cached_tokens)} tokens reused`,
                )
              : '--'
          }
          icon="reuse"
        />
        <MetricTile
          label={tr('并发数', 'Concurrency')}
          value={formatNumber(concurrency)}
          detail={
            queued
              ? tr(`${formatNumber(queued)} 个排队`, `${formatNumber(queued)} queued`)
              : tr('当前活动请求', 'Active requests')
          }
          icon="queue"
        />
      </div>
      <ExpertHeatmap data={data} model={model} />
      {active.length > 0 && (
        <>
          <SectionLabel title={tr('当前请求', 'Current requests')} />
          <TMPanel className="serving-activity-panel">
            {active.map((item) => (
              <div className="serving-model-activity" key={item.instance_id}>
                <div className="serving-model-heading">
                  <strong title={item.model}>{item.model}</strong>
                  <span>
                    {tr(`${item.active_requests} 个活动请求`, `${item.active_requests} active`)}
                  </span>
                  {item.queued_requests > 0 && (
                    <span>
                      {tr(`${item.queued_requests} 个排队`, `${item.queued_requests} queued`)}
                    </span>
                  )}
                </div>
                {item.requests.length === 0 && (
                  <div className="serving-request">
                    <span>{tr('处理中', 'Processing')}</span>
                  </div>
                )}
                {item.requests.map((request) => (
                  <div className="serving-request" key={request.id}>
                    <code title={request.id}>{request.id.slice(-12)}</code>
                    <span className="serving-phase">
                      {request.phase === 'queued'
                        ? tr('排队中', 'Queued')
                        : request.phase === 'generating'
                          ? tr('生成中', 'Generating')
                          : tr('预填充中', 'Prefilling')}
                    </span>
                    <span>
                      {formatNumber(
                        request.phase === 'generating'
                          ? request.generated_tokens
                          : request.processed_tokens,
                      )}{' '}
                      tokens
                    </span>
                    <span>
                      {formatNumber(
                        request.phase === 'generating' ? request.decode_tps : request.prefill_tps,
                        1,
                      )}{' '}
                      tok/s
                    </span>
                    <span>{formatDuration(request.elapsed_seconds)}</span>
                    {(item.sample_age_seconds ?? 0) > 5 && (
                      <small>{tr('状态延迟', 'Status delayed')}</small>
                    )}
                  </div>
                ))}
              </div>
            ))}
          </TMPanel>
        </>
      )}
    </>
  );
}

type ServingTotalsPanelProps = StatisticsProps & { runtime: RuntimeStatus | null };

export function ServingTotalsPanel({ data, scope, runtime, model }: ServingTotalsPanelProps) {
  const { tr } = useSharedDisplay();
  const [mountedAt] = useState(() => Date.now() / 1000);
  const uptime = data
    ? Math.max(0, (data.sampled_at ?? mountedAt) - data.started_at)
    : runtime?.uptime_seconds;
  const active =
    data?.activity
      .filter((item) => !model || item.model === model)
      .reduce((total, item) => total + item.active_requests, 0) ?? runtime?.active_requests;
  const failed = runtime?.failed_requests;
  return (
    <TMPanel className="overview-session-panel">
      <div className="overview-panel-title">
        <Icon name="chart" size={15} />
        <h2>{scope === 'session' ? tr('本次运行', 'Session') : tr('全部历史', 'All time')}</h2>
        <span className="overview-session-uptime" title={tr('本次运行时长', 'Session uptime')}>
          <Icon name="clock" size={13} />
          {formatDuration(uptime)}
        </span>
      </div>
      <div className="overview-session-body">
        <div className="overview-session-stats">
          <div>
            <small>
              <Icon name="check" size={14} />
              {tr('已完成', 'Completed')}
            </small>
            <strong>{formatNumber(data?.totals.completed_requests)}</strong>
          </div>
          <div>
            <small>
              <ArrowDownLeftIcon size={14} aria-hidden="true" />
              {tr('输入 token', 'Input tokens')}
            </small>
            <strong>{formatNumber(data?.totals.prompt_tokens)}</strong>
          </div>
          <div>
            <small>
              <ArrowUpRightIcon size={14} aria-hidden="true" />
              {tr('输出 token', 'Output tokens')}
            </small>
            <strong>{formatNumber(data?.totals.completion_tokens)}</strong>
          </div>
        </div>
        <div className="overview-session-status">
          <span className={active ? 'active' : undefined}>
            {tr(`${formatNumber(active)} 个活动请求`, `${formatNumber(active)} active`)}
          </span>
          <span className={failed ? 'failed' : undefined}>
            {tr(`${formatNumber(failed)} 个失败请求`, `${formatNumber(failed)} failed`)}
          </span>
        </div>
      </div>
    </TMPanel>
  );
}
