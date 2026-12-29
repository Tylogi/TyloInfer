import type { Translate } from '../../primitives/presentation';
import { Icon } from '../../primitives/display';
import { isTerminalJob, statusLabel } from './logJobs';
import type { LogHistory } from './useLogFeed';

export type LogTab = 'events' | 'requests' | 'jobs';

export const defaultLogFilters = { query: '', source: '', filter: '', range: '24' };
interface ToolbarProps {
  tr: Translate;
  history: LogHistory;
  tab: LogTab;
  selectTab: (tab: LogTab) => void;
  filters: typeof defaultLogFilters;
  setFilters: (filters: typeof defaultLogFilters) => void;
  sourceNames: Map<string, string>;
  paused: boolean;
  error: string;
  count: number;
  total: number;
  writeBlocked: boolean;
  requestArchive: () => void;
  onExport: () => void;
}

export function LogToolbar({
  tr,
  history,
  tab,
  selectTab,
  filters,
  setFilters,
  sourceNames,
  paused,
  error,
  count,
  total,
  writeBlocked,
  requestArchive,
  onExport,
}: ToolbarProps) {
  const { query, source, filter, range } = filters;
  const filterOptions =
    tab === 'events'
      ? [
          ['error', tr('错误', 'Error')],
          ['warning', tr('警告', 'Warning')],
          ['info', tr('信息', 'Info')],
          ['debug', tr('调试', 'Debug')],
        ]
      : tab === 'jobs'
        ? ['active', 'succeeded', 'failed', 'interrupted', 'cancelled'].map((value) => [
            value,
            value === 'active' ? tr('进行中', 'Active') : statusLabel(tr, value),
          ])
        : [
            ...new Set(history.requests.map((item) => item.request.finish_reason).filter(Boolean)),
          ].map((value) => [value!, value!]);
  return (
    <>
      <div className="logs-console-heading">
        <div className="logs-tabs" role="tablist" aria-label={tr('日志类别', 'Log categories')}>
          {(
            [
              ['events', tr('服务事件', 'Service events'), history.logs.length],
              ['requests', tr('请求记录', 'Requests'), history.requests.length],
              ['jobs', tr('任务记录', 'Jobs'), history.jobs.length],
            ] as const
          ).map(([id, label, count]) => (
            <button
              key={id}
              id={`logs-tab-${id}`}
              role="tab"
              type="button"
              aria-selected={tab === id}
              tabIndex={tab === id ? 0 : -1}
              aria-controls="logs-records"
              onClick={() => {
                selectTab(id);
              }}
              onKeyDown={(event) => {
                const tabs: LogTab[] = ['events', 'requests', 'jobs'];
                const next =
                  event.key === 'ArrowRight'
                    ? tabs[(tabs.indexOf(id) + 1) % 3]
                    : event.key === 'ArrowLeft'
                      ? tabs[(tabs.indexOf(id) + 2) % 3]
                      : event.key === 'Home'
                        ? tabs[0]
                        : event.key === 'End'
                          ? tabs[2]
                          : null;
                if (next) {
                  event.preventDefault();
                  selectTab(next);
                  document.getElementById(`logs-tab-${next}`)?.focus();
                }
              }}
            >
              {label}
              <span>{count}</span>
            </button>
          ))}
        </div>
        <span className={`logs-live-state${paused || !history.ready || error ? ' paused' : ''}`}>
          <i />
          {!history.ready
            ? tr('未连接', 'Disconnected')
            : error
              ? tr('刷新失败', 'Refresh failed')
              : paused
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
            onChange={(event) => {
              setFilters({ ...filters, query: event.target.value });
            }}
            placeholder={tr('搜索消息、模型或 ID', 'Search messages, models, or IDs')}
          />
        </label>
        <label>
          <span>{tr('来源', 'Source')}</span>
          <select
            value={source}
            onChange={(event) => {
              setFilters({ ...filters, source: event.target.value });
            }}
          >
            <option value="">{tr('全部模型与服务', 'All models and service')}</option>
            {[...sourceNames].map(([id, name]) => (
              <option value={id} key={id}>
                {name} · {id.slice(0, 8)}
              </option>
            ))}
          </select>
        </label>
        <label>
          <span>
            {tab === 'events'
              ? tr('级别', 'Level')
              : tab === 'jobs'
                ? tr('状态', 'Status')
                : tr('停止原因', 'Finish reason')}
          </span>
          <select
            value={filter}
            onChange={(event) => {
              setFilters({ ...filters, filter: event.target.value });
            }}
          >
            <option value="">{tr('全部', 'All')}</option>
            {filterOptions.map(([id, label]) => (
              <option value={id} key={id}>
                {label}
              </option>
            ))}
          </select>
        </label>
        <label>
          <span>{tr('时间', 'Time')}</span>
          <select
            value={range}
            onChange={(event) => {
              setFilters({ ...filters, range: event.target.value });
            }}
          >
            <option value="1">{tr('最近 1 小时', 'Last hour')}</option>
            <option value="24">{tr('最近 24 小时', 'Last 24 hours')}</option>
            <option value="168">{tr('最近 7 天', 'Last 7 days')}</option>
            <option value="">{tr('全部时间', 'All time')}</option>
          </select>
        </label>
      </div>
      <div className="logs-list-heading">
        <span>
          {tr(`${count} / ${total} 条 · 最新在前`, `${count} / ${total} records · newest first`)}
        </span>
        <div>
          {(query || source || filter || range !== '24') && (
            <button
              type="button"
              onClick={() => {
                setFilters(defaultLogFilters);
              }}
            >
              {tr('重置筛选', 'Reset filters')}
            </button>
          )}
          {tab === 'jobs' && (
            <button
              type="button"
              className="danger"
              disabled={writeBlocked || !history.jobs.some(isTerminalJob)}
              onClick={() => requestArchive()}
            >
              {tr('清理已结束记录', 'Clear finished records')}
            </button>
          )}
          <button type="button" disabled={!count} onClick={onExport}>
            <Icon name="download" size={13} />
            {tr('导出', 'Export')}
          </button>
        </div>
      </div>
      {error && (
        <p className="logs-error" role="status">
          {error}
          {tr(' · 保留上次成功读取的记录', ' · Showing previously retrieved records')}
        </p>
      )}
    </>
  );
}
