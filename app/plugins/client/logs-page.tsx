import type { Operation } from '../../contracts/rpc/outcomes.ts';
import type { PageProps } from './client';
import type { LogRecord } from './use-log-history.tsx';
import { useState } from 'react';
import { Icon, TMPanel } from '@ui/primitives/display';
import { LogDetailsView, RequestMetricsView } from '@ui/features/runtime/LogDetailsView';
import { formatNumber } from '@contracts/format/numbers';
import { CoreError } from './page-kit.tsx';
import { ConfirmationDialog } from './ConfirmationDialog.tsx';
type LogTab = 'logs' | 'metrics' | 'jobs';
const terminalStates = new Set(['succeeded', 'failed', 'cancelled', 'interrupted']);
export function LogsContent({ tr, api, models, logsPaused, history, write }: PageProps) {
  const [tab, setTab] = useState<LogTab>('logs');
  const [query, setQuery] = useState('');
  const [level, setLevel] = useState('');
  const [source, setSource] = useState('');
  const [range, setRange] = useState('24');
  const [selected, setSelected] = useState('');
  const [exportOpen, setExportOpen] = useState(false);
  const [archiveTarget, setArchiveTarget] = useState<Operation | 'all' | null>(null);
  const archiveJob = archiveTarget === 'all' ? null : archiveTarget;
  const selectedJob = tab === 'jobs' ? history.jobs.find((job) => job.id === selected) : undefined;
  const writeBlocked = write.busy || write.unknown;
  const [exportError, setExportError] = useState<unknown>(null);
  const lists: Record<LogTab, LogRecord[]> = {
    logs: history.logs,
    metrics: history.requests,
    jobs: history.jobs,
  };
  const timestamp = (item: LogRecord): string | number =>
    item.request?.completed_at ??
    item.updated_at ??
    item.created_at ??
    item.captured_at ??
    item.time ??
    '';
  const sourceId = (item: LogRecord): string | undefined => {
    const value = item.instance_id ?? item.payload?.instance_id ?? item.result?.instance_id;
    return typeof value === 'string' ? value : undefined;
  };
  const sourceNames = new Map(models.map((model) => [model.id, model.name]));
  for (const item of lists.metrics || [])
    if (item.instance_id && item.model) sourceNames.set(item.instance_id, item.model);
  for (const item of lists.logs)
    if (
      item.instance_id &&
      typeof item.fields?.model === 'string' &&
      !sourceNames.has(item.instance_id)
    )
      sourceNames.set(item.instance_id, item.fields.model);
  for (const item of lists.jobs) {
    const model = [item.result?.model, item.payload?.model].find(
      (value): value is string => typeof value === 'string',
    );
    if (model)
      for (const id of [item.payload?.instance_id, item.result?.instance_id])
        if (typeof id === 'string' && !sourceNames.has(id)) sourceNames.set(id, model);
  }
  const statusLabels: Record<string, string> = {
    active: tr('进行中', 'Active'),
    queued: tr('排队中', 'Queued'),
    running: tr('运行中', 'Running'),
    cancelling: tr('取消中', 'Cancelling'),
    succeeded: tr('已完成', 'Completed'),
    failed: tr('失败', 'Failed'),
    cancelled: tr('已取消', 'Cancelled'),
    interrupted: tr('已中断', 'Interrupted'),
  };
  const statusLabel = (value: string) => statusLabels[value] || value;
  const jobLabels: Record<string, string> = {
    'model.load': tr('加载模型', 'Load model'),
    'model.unload': tr('卸载模型', 'Unload model'),
    'download.huggingface': tr('下载模型', 'Download model'),
    'download.modelscope': tr('下载模型', 'Download model'),
    'runtime.memory.configure': tr('调整内存预算', 'Adjust memory budget'),
    'runtime.context.configure': tr('调整模型上下文', 'Change model context'),
  };
  const jobLabel = (value: string) => jobLabels[value] || value;
  const metric = (value: number | undefined, suffix = '') =>
    Number.isFinite(value) ? `${formatNumber(value, 2)}${suffix}` : '—';
  const textValue = (value: unknown): string | undefined =>
    typeof value === 'string' || typeof value === 'number' ? String(value) : undefined;
  const filterOptions =
    tab === 'logs'
      ? ['debug', 'info', 'warning', 'error']
      : tab === 'jobs'
        ? ['active', 'succeeded', 'failed', 'cancelled', 'interrupted']
        : [
            ...new Set(
              lists.metrics
                .map((item) => item.request?.finish_reason)
                .filter((value): value is string => typeof value === 'string'),
            ),
          ];
  const time = (value: string | number) => {
    if (value == null) return '—';
    const date = new Date(typeof value === 'number' ? value * 1000 : value);
    return Number.isFinite(date.getTime())
      ? date.toLocaleString(undefined, {
          month: '2-digit',
          day: '2-digit',
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit',
          hour12: false,
        })
      : '—';
  };
  const cutoff = range ? history.updatedAt - Number(range) * 3600000 : 0;
  const sources = [
    ...new Set(
      [...sourceNames.keys(), ...lists.logs.map(sourceId), ...lists.jobs.map(sourceId)].filter(
        (value): value is string => typeof value === 'string' && value.length > 0,
      ),
    ),
  ];
  const filtered = lists[tab].filter(
    (item) =>
      (!level ||
        (level === 'active' &&
          item.status &&
          !['succeeded', 'failed', 'cancelled', 'interrupted'].includes(item.status)) ||
        item.level === level ||
        item.status === level ||
        item.request?.finish_reason === level) &&
      (!source || sourceId(item) === source) &&
      (!query || JSON.stringify(item).toLowerCase().includes(query.toLowerCase())) &&
      (!cutoff ||
        (() => {
          const value = timestamp(item);
          return (typeof value === 'number' ? value * 1000 : Date.parse(value)) >= cutoff;
        })()),
  );
  const tabs: [LogTab, string][] = [
    ['logs', tr('服务事件', 'Service events')],
    ['metrics', tr('请求记录', 'Requests')],
    ['jobs', tr('任务记录', 'Jobs')],
  ];
  const selectTab = (key: LogTab) => {
    setTab(key);
    setLevel('');
    setSource('');
    setSelected('');
  };
  function exportRecords() {
    setExportOpen(false);
    try {
      const url = URL.createObjectURL(
        new Blob([JSON.stringify(filtered, null, 2)], { type: 'application/json' }),
      );
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = `tyloinfer-${tab}-${new Date().toISOString().slice(0, 10)}.json`;
      anchor.click();
      setTimeout(() => {
        URL.revokeObjectURL(url);
      }, 1000);
      setExportError(null);
    } catch (error) {
      setExportError(error);
    }
  }
  async function archiveRecords() {
    const target = archiveTarget;
    if (!target || writeBlocked) return;
    if (
      target !== 'all' &&
      !history.jobs.some((job) => job.id === target.id && terminalStates.has(job.status))
    ) {
      setArchiveTarget(null);
      return;
    }
    setArchiveTarget(null);
    const result = await write.run(async (signal?: AbortSignal) => {
      if (target !== 'all') await api.archiveJob(target, signal);
      else await api.clearCompletedJobs(signal);

      return { archived: true };
    });
    if (result) setSelected('');
  }
  const { errors } = history;
  return (
    <>
      <TMPanel className="logs-console">
        <div className="logs-console-heading">
          <div className="logs-tabs" role="tablist" aria-label={tr('日志类别', 'Log categories')}>
            {tabs.map(([key, label], index) => (
              <button
                type="button"
                key={key}
                id={`tylo-log-tab-${key}`}
                role="tab"
                aria-selected={tab === key}
                tabIndex={tab === key ? 0 : -1}
                aria-controls="tylo-log-records"
                onClick={() => {
                  selectTab(key);
                }}
                onKeyDown={(event) => {
                  const next =
                    event.key === 'ArrowRight'
                      ? (index + 1) % tabs.length
                      : event.key === 'ArrowLeft'
                        ? (index + tabs.length - 1) % tabs.length
                        : event.key === 'Home'
                          ? 0
                          : event.key === 'End'
                            ? tabs.length - 1
                            : null;
                  if (next != null) {
                    event.preventDefault();
                    selectTab(tabs[next]![0]);
                    document.getElementById(`tylo-log-tab-${tabs[next]![0]}`)?.focus();
                  }
                }}
              >
                {label}
                <span>{lists[key]?.length ?? '—'}</span>
              </button>
            ))}
          </div>
          <span className={`logs-live-state${logsPaused || errors.length ? ' paused' : ''}`}>
            <i />
            {errors.length
              ? tr('刷新失败', 'Refresh failed')
              : logsPaused
                ? tr('已暂停', 'Paused')
                : tr('实时更新', 'Live updates')}
          </span>
        </div>
        <div className="logs-filters">
          <label className="logs-search">
            <span>{tr('搜索', 'Search')}</span>
            <input
              type="search"
              value={query}
              placeholder={tr('搜索消息、模型或 ID', 'Search messages, models, or IDs')}
              onChange={(event) => {
                setQuery(event.target.value);
              }}
            />
          </label>
          <label>
            <span>{tr('来源', 'Source')}</span>
            <select
              value={source}
              onChange={(event) => {
                setSource(event.target.value);
              }}
            >
              <option value="">{tr('全部模型与服务', 'All models and service')}</option>
              {sources.map((value) => (
                <option key={value} value={value}>
                  {sourceNames.get(value) ||
                    `${tr('历史实例', 'Past instance')} · ${value.slice(0, 8)}`}
                </option>
              ))}
            </select>
          </label>
          <label>
            <span>
              {tab === 'metrics'
                ? tr('停止原因', 'Finish reason')
                : tab === 'logs'
                  ? tr('级别', 'Level')
                  : tr('状态', 'Status')}
            </span>
            <select
              value={level}
              onChange={(event) => {
                setLevel(event.target.value);
              }}
            >
              <option value="">{tr('全部', 'All')}</option>
              {filterOptions.map((value) => (
                <option key={value} value={value}>
                  {tab === 'jobs' ? statusLabel(value) : value}
                </option>
              ))}
            </select>
          </label>
          <label>
            <span>{tr('时间', 'Time')}</span>
            <select
              value={range}
              onChange={(event) => {
                setRange(event.target.value);
              }}
            >
              <option value="">{tr('全部时间', 'All time')}</option>
              {[1, 24, 168].map((value) => (
                <option value={value} key={value}>
                  {tr(`最近 ${value} 小时`, `Last ${value} hours`)}
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="logs-list-heading">
          <span>
            {tr(
              `${filtered.length} / ${lists[tab].length} 条 · 最新在前`,
              `${filtered.length} / ${lists[tab].length} records · newest first`,
            )}
          </span>
          <div>
            {tab === 'jobs' && (
              <button
                type="button"
                className="danger"
                disabled={
                  writeBlocked || !history.jobs.some((job) => terminalStates.has(job.status))
                }
                onClick={() => {
                  setArchiveTarget('all');
                }}
              >
                {tr('清理已结束记录', 'Clear finished records')}
              </button>
            )}
            {(query || source || level || range !== '24') && (
              <button
                type="button"
                onClick={() => {
                  setQuery('');
                  setSource('');
                  setLevel('');
                  setRange('24');
                }}
              >
                {tr('重置筛选', 'Reset filters')}
              </button>
            )}
            <button
              type="button"
              disabled={!filtered?.length}
              onClick={() => {
                setExportOpen(true);
              }}
            >
              <Icon name="download" size={13} />
              {tr('导出', 'Export')}
            </button>
          </div>
        </div>
        {errors.map((error, index) => (
          <CoreError key={index} error={error} />
        ))}
        {errors.length > 0 && history.updatedAt && (
          <p className="logs-error" role="status">
            {tr('保留上次成功读取的记录', 'Showing previously retrieved records')}
          </p>
        )}
        {Boolean(exportError) && <CoreError error={exportError} />}
        <div
          id="tylo-log-records"
          className="logs-records"
          role="tabpanel"
          aria-labelledby={`tylo-log-tab-${tab}`}
        >
          {!history.updatedAt && !errors.length ? (
            <p role="status">…</p>
          ) : !filtered.length ? (
            <div className="logs-empty">
              <Icon name="scroll" size={28} />
              <strong>{tr('没有匹配的记录', 'No matching records')}</strong>
              <span>
                {tr(
                  '可以调整筛选条件，或等待新的服务活动。',
                  'Adjust the filters or wait for new service activity.',
                )}
              </span>
            </div>
          ) : (
            filtered.map((item, index) => {
              const id = String(item.key || item.id || item.sequence || index);
              const request = item.request;
              const itemSource = sourceId(item);
              return (
                <div
                  key={id}
                  className={`log-record ${tab === 'logs' ? 'log-event-record' : tab === 'jobs' ? 'log-job-record' : 'log-request-record'} ${item.level || ''}`}
                >
                  <button
                    type="button"
                    className="log-record-toggle"
                    aria-expanded={selected === id}
                    onClick={() => {
                      setSelected(selected === id ? '' : id);
                    }}
                  >
                    <time>{time(timestamp(item))}</time>
                    {tab === 'logs' ? (
                      <span className={`log-level ${item.level}`}>{item.level?.toUpperCase()}</span>
                    ) : tab === 'jobs' ? (
                      <span className={`log-job-state ${item.status}`}>
                        {statusLabel(item.status ?? '')}
                      </span>
                    ) : null}
                    <span className="log-record-copy">
                      <strong>
                        {item.message ||
                          item.model ||
                          (item.kind && jobLabel(item.kind)) ||
                          tr('请求采样', 'Request sample')}
                      </strong>
                      <small>
                        {(itemSource ? sourceNames.get(itemSource) : undefined) ||
                          textValue(request?.id) ||
                          textValue(item.payload?.model) ||
                          textValue(item.payload?.repo_id) ||
                          textValue(item.fields?.source) ||
                          tr('服务', 'Service')}
                      </small>
                    </span>
                    {request && (
                      <span className="log-request-metric">
                        <b>{metric(request.decode_tps, ' tok/s')}</b>
                        <small>
                          {metric(request.prompt_tokens)} → {metric(request.completion_tokens)}
                        </small>
                      </span>
                    )}
                    {typeof item.progress === 'number' && Number.isFinite(item.progress) && (
                      <span className="log-job-progress">
                        <progress max={1} value={Math.max(0, Math.min(1, item.progress))} />
                        {formatNumber(item.progress * 100, 2)}%
                      </span>
                    )}
                    <span className="log-record-chevron">›</span>
                  </button>
                  {selected === id &&
                    (selectedJob ? (
                      <LogDetailsView key={id} value={selectedJob}>
                        {selectedJob.error?.message && (
                          <p role="alert">{selectedJob.error.message}</p>
                        )}
                        {terminalStates.has(selectedJob.status) && (
                          <button
                            type="button"
                            className="danger"
                            disabled={writeBlocked}
                            onClick={() => {
                              setArchiveTarget(selectedJob);
                            }}
                          >
                            {tr('归档记录', 'Archive record')}
                          </button>
                        )}
                      </LogDetailsView>
                    ) : (
                      <LogDetailsView key={`${tab}:${id}`} value={item}>
                        {item.request && <RequestMetricsView request={item.request} />}
                      </LogDetailsView>
                    ))}
                </div>
              );
            })
          )}
        </div>
        <footer className="logs-footer">
          <span>
            {tr(
              '每 4 秒刷新 · 服务事件 / 请求快照各保留最近 500 条',
              'Refreshes every 4 seconds · latest 500 service events / request snapshots',
            )}
          </span>
          <span>
            {history.updatedAt
              ? `${tr('最近读取', 'Last retrieved')} ${new Date(history.updatedAt).toLocaleTimeString()}`
              : '—'}
          </span>
        </footer>
      </TMPanel>
      <ConfirmationDialog
        open={exportOpen}
        tr={tr}
        title={tr('导出日志', 'Export logs')}
        description={tr(
          '将筛选结果保存到本机。记录可能包含请求信息、服务路径或错误详情。',
          'Save the filtered records locally. They may contain request information, service paths, or error details.',
        )}
        confirmLabel={tr('保存到本机', 'Save locally')}
        onCancel={() => {
          setExportOpen(false);
        }}
        onConfirm={exportRecords}
        disabled={!filtered.length}
      >
        <div className="tylo-action-summary">
          <strong>
            {formatNumber(filtered.length)}{' '}
            {tr('条记录', filtered.length === 1 ? 'record' : 'records')}
          </strong>
        </div>
      </ConfirmationDialog>
      <ConfirmationDialog
        open={Boolean(archiveTarget)}
        tr={tr}
        title={tr('清理任务记录', 'Archive job records')}
        description={
          archiveJob
            ? tr(
                '归档选中的已结束任务，保留模型和下载文件。',
                'Archive the selected finished job and keep its model and download files.',
              )
            : tr(
                '归档全部已结束的任务，包括筛选范围以外的记录。活动任务会继续运行。',
                'Archive all finished jobs, including records outside the current filter. Active jobs keep running.',
              )
        }
        confirmLabel={tr('确认归档', 'Confirm archive')}
        onCancel={() => {
          setArchiveTarget(null);
        }}
        onConfirm={archiveRecords}
        disabled={writeBlocked}
        danger
      >
        {archiveJob && (
          <div className="tylo-action-summary">
            <strong>{jobLabel(archiveJob.kind)}</strong>
            <span>{archiveJob.id}</span>
          </div>
        )}
      </ConfirmationDialog>
    </>
  );
}
