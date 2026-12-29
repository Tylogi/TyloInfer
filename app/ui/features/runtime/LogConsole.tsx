import { useRef, useState, type ReactNode } from 'react';
import { Icon, TMPanel } from '../../primitives/display';
import { ConfirmationDialog } from '../../primitives/ConfirmationDialog';
import type { Translate } from '../../primitives/presentation';
import { errorMessage, formatNumber } from '@contracts/format/numbers';
import { EventRecords, RequestRecords, JobRecords } from './LogRecords';
import { LogToolbar, defaultLogFilters, type LogTab } from './LogToolbar';
import { isTerminalJob, jobLabel, jobModelName } from './logJobs';
import type { LogHistory, LogJob } from './useLogFeed';

interface LogConsoleProps {
  tr: Translate;
  history: LogHistory;
  instances: { id: string; model: string }[];
  paused: boolean;
  blocked?: boolean;
  confirmInPanel?: boolean;
  archive: (job?: LogJob) => Promise<boolean>;
  copy?: (value: unknown) => Promise<void>;
  onError?: (message: string) => void;
  jobEvents?: (job: LogJob, refreshAt: number | null) => ReactNode;
}
export function LogConsole({
  tr,
  history,
  instances,
  paused,
  archive,
  blocked,
  confirmInPanel,
  copy,
  onError,
  jobEvents,
}: LogConsoleProps) {
  const [exportOpen, setExportOpen] = useState(false);
  const [exportError, setExportError] = useState('');
  const [archiveTarget, setArchiveTarget] = useState<LogJob | 'all' | null>(null);
  const archiveJob = archiveTarget === 'all' ? null : archiveTarget;
  const error = [history.error, exportError].filter(Boolean).join(' · ');
  const copyAction = (value: unknown) => (copy ? () => void copy(value) : undefined);
  const [tab, setTab] = useState<LogTab>('events');
  const [filters, setFilters] = useState(defaultLogFilters);
  const { query, source, filter, range } = filters;
  const [selected, setSelected] = useState('');
  const [cleanupBusy, setCleanupBusy] = useState(false);
  const cleanupPending = useRef(false);

  const writeBlocked = blocked || cleanupBusy;
  function requestArchive(job?: LogJob) {
    if (confirmInPanel) setArchiveTarget(job ?? 'all');
    else void cleanup(job);
  }
  async function cleanup(job?: LogJob) {
    if (writeBlocked || cleanupPending.current) return;
    setArchiveTarget(null);
    if (job && !history.jobs.some((item) => item.id === job.id && isTerminalJob(item))) return;
    cleanupPending.current = true;
    setCleanupBusy(true);
    try {
      if (await archive(job)) setSelected('');
    } finally {
      cleanupPending.current = false;
      setCleanupBusy(false);
    }
  }
  const sourceNames = new Map((instances || []).map((item) => [item.id, item.model]));
  history.requests.forEach((item) => {
    if (item.instance_id && item.model) sourceNames.set(item.instance_id, item.model);
  });
  history.logs.forEach((item) => {
    if (
      item.instance_id &&
      typeof item.fields.model === 'string' &&
      item.fields.model &&
      !sourceNames.has(item.instance_id)
    )
      sourceNames.set(item.instance_id, item.fields.model);
  });
  history.jobs.forEach((job) => {
    const model = jobModelName(job);
    if (!model) return;
    for (const id of [job.payload.instance_id, job.result?.instance_id]) {
      if (typeof id === 'string' && id && !sourceNames.has(id)) sourceNames.set(id, model);
    }
  });
  [
    ...history.logs.map((item) => item.instance_id),
    ...history.jobs.flatMap((job) => [job.payload.instance_id, job.result?.instance_id]),
  ].forEach((id) => {
    if (typeof id === 'string' && id && !sourceNames.has(id))
      sourceNames.set(id, `${tr('历史实例', 'Past instance')} · ${id.slice(0, 8)}`);
  });
  const search = query.trim().toLocaleLowerCase();
  const cutoff = range ? (history.updatedAt ?? 0) - Number(range) * 3600000 : 0;
  const inRange = (time: string | number) =>
    (typeof time === 'number' ? time * 1000 : Date.parse(time)) >= cutoff;
  const matches = (value: unknown) =>
    !search || JSON.stringify(value).toLocaleLowerCase().includes(search);
  const events = history.logs.filter(
    (item) =>
      (!source || item.instance_id === source) &&
      (!filter || item.level === filter) &&
      inRange(item.created_at) &&
      matches([
        item.message,
        item.fields,
        sourceNames.get(item.instance_id || ''),
        item.instance_id,
      ]),
  );
  const requests = history.requests.filter(
    (item) =>
      (!source || item.instance_id === source) &&
      (!filter || item.request.finish_reason === filter) &&
      inRange(item.request.completed_at ?? item.captured_at) &&
      matches(item),
  );
  const jobs = history.jobs
    .filter((item) => {
      const targets = [item.payload.instance_id, item.result?.instance_id].filter(
        (id): id is string => typeof id === 'string' && !!id,
      );
      return (
        (!source ||
          (targets.length
            ? targets.includes(source)
            : jobModelName(item) === sourceNames.get(source))) &&
        (!filter || (filter === 'active' ? !isTerminalJob(item) : item.status === filter)) &&
        inRange(item.updated_at) &&
        matches(item)
      );
    })
    .sort((a, b) => Date.parse(b.updated_at) - Date.parse(a.updated_at));
  const visible = tab === 'events' ? events : tab === 'requests' ? requests : jobs;
  const total =
    tab === 'events'
      ? history.logs.length
      : tab === 'requests'
        ? history.requests.length
        : history.jobs.length;
  function selectTab(next: LogTab) {
    setTab(next);
    setFilters({ ...filters, filter: '' });
    setSelected('');
  }
  function toggle(id: string) {
    setSelected((current) => (current === id ? '' : id));
  }
  function exportRecords() {
    setExportOpen(false);
    setExportError('');
    try {
      const url = URL.createObjectURL(
        new Blob([JSON.stringify(visible, null, 2)], { type: 'application/json' }),
      );
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = `tyloinfer-${tab}-${new Date().toISOString().slice(0, 10)}.json`;
      anchor.click();
      setTimeout(() => {
        URL.revokeObjectURL(url);
      }, 1000);
    } catch (cause) {
      (onError ?? setExportError)(errorMessage(cause));
    }
  }
  const listProps = { tr, selected, toggle, copyAction };
  return (
    <>
      <TMPanel className="logs-console">
        <LogToolbar
          tr={tr}
          history={history}
          tab={tab}
          selectTab={selectTab}
          filters={filters}
          setFilters={setFilters}
          sourceNames={sourceNames}
          paused={paused}
          error={error}
          count={visible.length}
          total={total}
          writeBlocked={writeBlocked}
          requestArchive={requestArchive}
          onExport={confirmInPanel ? () => setExportOpen(true) : exportRecords}
        />
        <div
          id="logs-records"
          className="logs-records"
          role="tabpanel"
          aria-labelledby={`logs-tab-${tab}`}
        >
          {visible.length === 0 && (
            <div className="logs-empty">
              <Icon name="scroll" size={28} />
              <strong>
                {history.loading
                  ? tr('正在读取记录…', 'Loading records…')
                  : !history.ready
                    ? tr('服务未连接', 'Service disconnected')
                    : tr('没有匹配的记录', 'No matching records')}
              </strong>
              <span>
                {tr(
                  '可以调整筛选条件，或等待新的服务活动。',
                  'Adjust the filters or wait for new service activity.',
                )}
              </span>
            </div>
          )}
          {tab === 'events' && (
            <EventRecords {...listProps} events={events} sourceNames={sourceNames} />
          )}
          {tab === 'requests' && <RequestRecords {...listProps} requests={requests} />}
          {tab === 'jobs' && (
            <JobRecords
              {...listProps}
              jobs={jobs}
              sourceNames={sourceNames}
              updatedAt={history.updatedAt}
              jobEvents={jobEvents}
              confirmInPanel={confirmInPanel}
              writeBlocked={writeBlocked}
              requestArchive={requestArchive}
            />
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
              : '--'}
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
        disabled={!visible.length}
      >
        <div className="tylo-action-summary">
          <strong>
            {formatNumber(visible.length)}{' '}
            {tr('条记录', visible.length === 1 ? 'record' : 'records')}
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
        onConfirm={() => cleanup(archiveJob ?? undefined)}
        disabled={writeBlocked}
        danger
      >
        {archiveJob && (
          <div className="tylo-action-summary">
            <strong>{jobLabel(tr, archiveJob.kind)}</strong>
            <span>{archiveJob.id}</span>
          </div>
        )}
      </ConfirmationDialog>
    </>
  );
}
