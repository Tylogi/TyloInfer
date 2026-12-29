import { text } from '@contracts/format/native';
import type { ReactNode } from 'react';
import { Icon } from '../../primitives/display';
import type { Translate } from '../../primitives/presentation';
import { formatNumber } from '@contracts/format/numbers';
import { LogDetailsView, RequestMetricsView } from './LogDetailsView';
import { isTerminalJob, jobLabel, jobModelName, statusLabel } from './logJobs';
import type { LogHistory, LogJob } from './useLogFeed';

interface ListProps {
  tr: Translate;
  selected: string;
  toggle: (id: string) => void;
  copyAction: (value: unknown) => (() => void) | undefined;
}

const time = (value: string | number) =>
  new Date(typeof value === 'number' ? value * 1000 : value).toLocaleString(undefined, {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  });
const metric = (value: number | undefined, suffix = '') =>
  value == null ? '--' : `${formatNumber(value, 1)}${suffix}`;
export function EventRecords({
  tr,
  selected,
  toggle,
  copyAction,
  events,
  sourceNames,
}: ListProps & { events: LogHistory['logs']; sourceNames: Map<string, string> }) {
  const occurrences = new Map<string, number>();
  return events.map((entry) => {
    const identity = JSON.stringify([entry.instance_id, entry.created_at, entry.message]);
    const count = occurrences.get(identity) ?? 0;
    occurrences.set(identity, count + 1);
    const key = identity + count;
    return (
      <div className={`log-record log-event-record ${entry.level}`} key={key}>
        <button
          type="button"
          className="log-record-toggle"
          aria-expanded={selected === key}
          onClick={() => {
            toggle(key);
          }}
        >
          <time>{time(entry.created_at)}</time>
          <span className={`log-level ${entry.level}`}>{entry.level.toUpperCase()}</span>
          <span className="log-record-copy">
            <strong>{entry.message}</strong>
            <small>
              {sourceNames.get(entry.instance_id || '') || tr('服务', 'Service')}
              {typeof entry.fields.source === 'string' && ` · ${entry.fields.source}`}
            </small>
          </span>
          <span className="log-record-chevron">›</span>
        </button>
        {selected === key && <LogDetailsView value={entry} onCopy={copyAction(entry)} />}
      </div>
    );
  });
}
export function RequestRecords({
  tr,
  selected,
  toggle,
  copyAction,
  requests,
}: ListProps & { requests: LogHistory['requests'] }) {
  return requests.map((record) => (
    <div className="log-record log-request-record" key={record.key}>
      <button
        type="button"
        className="log-record-toggle"
        aria-expanded={selected === record.key}
        onClick={() => {
          toggle(record.key);
        }}
      >
        <time>{time(record.request.completed_at ?? record.captured_at)}</time>
        <span className="log-record-copy">
          <strong>
            {record.model || record.request.endpoint || tr('推理请求', 'Inference request')}
          </strong>
          <small>{record.request.id}</small>
        </span>
        <span className="log-request-metric">
          <b>{metric(record.request.decode_tps, ' tok/s')}</b>
          <small>
            {metric(record.request.prompt_tokens)} → {metric(record.request.completion_tokens)}
          </small>
        </span>
        <span className="log-record-chevron">›</span>
      </button>
      {selected === record.key && (
        <LogDetailsView value={record} onCopy={copyAction(record)}>
          <RequestMetricsView request={record.request} />
        </LogDetailsView>
      )}
    </div>
  ));
}
export function JobRecords({
  tr,
  selected,
  toggle,
  copyAction,
  jobs,
  sourceNames,
  updatedAt,
  jobEvents,
  confirmInPanel,
  writeBlocked,
  requestArchive,
}: ListProps & {
  jobs: LogHistory['jobs'];
  sourceNames: Map<string, string>;
  updatedAt: number | null;
  jobEvents?: (job: LogJob, refreshAt: number | null) => ReactNode;
  confirmInPanel?: boolean;
  writeBlocked: boolean;
  requestArchive: (job: LogJob) => void;
}) {
  return jobs.map((job) => (
    <div className="log-record log-job-record" key={job.id}>
      <button
        type="button"
        className="log-record-toggle"
        aria-expanded={selected === job.id}
        onClick={() => {
          toggle(job.id);
        }}
      >
        <time>{time(job.updated_at)}</time>
        <span className={`log-job-state ${job.status}`}>{statusLabel(tr, job.status)}</span>
        <span className="log-record-copy">
          <strong>{jobLabel(tr, job.kind)}</strong>
          <small>
            {jobModelName(job) ||
              (typeof job.payload.instance_id === 'string' &&
                sourceNames.get(job.payload.instance_id)) ||
              text(job.payload.repo_id) ||
              text(job.payload.repository) ||
              text(job.payload.dataset) ||
              job.id}
          </small>
        </span>
        <span className="log-job-progress">
          <progress max={1} value={Math.max(0, Math.min(1, job.progress))} />
          {formatNumber(job.progress * 100)}%
        </span>
        <span className="log-record-chevron">›</span>
      </button>
      {selected === job.id && (
        <LogDetailsView value={job} onCopy={copyAction(job)}>
          {job.error && (
            <p className="logs-error" role="status">
              {job.error.message}
            </p>
          )}
          <div className="log-detail-heading">
            {jobEvents && <span>{tr('任务事件', 'Job events')}</span>}
            {isTerminalJob(job) && (
              <button
                type="button"
                className="danger"
                disabled={writeBlocked}
                onClick={() => requestArchive(job)}
              >
                <Icon name="trash" size={13} />
                {confirmInPanel
                  ? tr('归档记录', 'Archive record')
                  : tr('删除此记录', 'Delete this record')}
              </button>
            )}
          </div>
          {jobEvents?.(job, updatedAt)}
        </LogDetailsView>
      )}
    </div>
  ));
}
