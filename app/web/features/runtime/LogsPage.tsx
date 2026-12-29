import { useRef, useState } from 'react';
import { LogUpdateControl } from '@ui/features/runtime/LogUpdateControl';
import { jobsApi } from '../../api/jobs';
import { useRuntime } from '../../app/RuntimeProvider';
import { useConnectionScope } from '../../app/useConnectionScope';
import { useSettings } from '../settings/SettingsProvider';
import { Icon, ScreenHeader } from '@ui/primitives/display';
import { errorMessage } from '@contracts/format/numbers';
import { LogConsole } from '@ui/features/runtime/LogConsole';
import { isTerminalJob } from '@ui/features/runtime/logJobs';
import type { LogJob } from '@ui/features/runtime/useLogFeed';
import { JobEvents } from './JobEvents';
import { studioConfirm } from '../../platform/studio';
import { toast } from '../../stores/toastStore';
import { useJobStore } from '../../stores/jobStore';
import { useLogHistory } from './useLogHistory';

export function LogsPage() {
  const { connectionRevision } = useRuntime();
  return <ConnectedLogs key={connectionRevision} />;
}

function ConnectedLogs() {
  const { instances, refreshRuntime, refreshError } = useRuntime();
  const connectionScope = useConnectionScope();
  const { tr } = useSettings();
  const [paused, setPaused] = useState(false);
  const [refreshBusy, setRefreshBusy] = useState(false);
  const [manualError, setManualError] = useState('');
  const [manualRefreshFailed, setManualRefreshFailed] = useState(false);
  const refreshPending = useRef(false);
  const history = useLogHistory(paused);
  const error = [history.error, manualError || (manualRefreshFailed ? refreshError : '')]
    .filter(Boolean)
    .join(' · ');
  async function refresh() {
    if (refreshPending.current) return;
    const current = connectionScope();
    refreshPending.current = true;
    setRefreshBusy(true);
    setManualError('');
    setManualRefreshFailed(false);
    try {
      const refreshed = await refreshRuntime();
      if (!current()) return;
      setManualRefreshFailed(!refreshed);
      history.refresh();
    } catch (cause) {
      if (current()) {
        setManualError(errorMessage(cause));
        history.refresh();
      }
    } finally {
      refreshPending.current = false;
      if (current()) setRefreshBusy(false);
    }
  }

  async function archive(job?: LogJob) {
    const id = job?.id;
    const current = connectionScope();
    try {
      if (
        !(await studioConfirm(
          id
            ? tr(
                '删除这条任务记录？不会删除模型文件。',
                'Delete this job record? Model files will be kept.',
              )
            : tr(
                '清理所有已结束的任务记录？不会删除模型文件。',
                'Clear all finished job records? Model files will be kept.',
              ),
        )) ||
        !current()
      )
        return false;
      if (id) await jobsApi.deleteJob(id);
      else await jobsApi.clearCompletedJobs();
      if (!current()) return false;
      const kept = useJobStore
        .getState()
        .jobs.filter((job) => (id ? job.id !== id : !isTerminalJob(job)));
      useJobStore.getState().setJobs(kept);
      await refreshRuntime();
      if (!current()) return false;
      history.refresh();
      toast.success(tr('任务记录已清理', 'Job records cleaned up'));
      return true;
    } catch (cause) {
      if (current()) toast.error(errorMessage(cause));
      return false;
    }
  }
  async function copy(value: unknown) {
    try {
      await navigator.clipboard.writeText(JSON.stringify(value, null, 2));
      toast.success(tr('已复制', 'Copied'));
    } catch (cause) {
      toast.error(errorMessage(cause));
    }
  }
  return (
    <section className="dashboard-view logs-view">
      <ScreenHeader
        title={tr('日志', 'Logs')}
        subtitle={tr(
          '查看服务事件、请求性能与任务记录。',
          'Inspect service events, request performance, and job records.',
        )}
        trailing={
          <>
            <LogUpdateControl
              paused={paused}
              onChange={setPaused}
              disabled={!history.ready}
              tr={tr}
            />
            <button
              type="button"
              onClick={() => void refresh()}
              disabled={refreshBusy || history.loading || !history.ready}
            >
              <Icon name="refresh" size={13} />
              {tr('刷新', 'Refresh')}
            </button>
          </>
        }
      />

      <LogConsole
        tr={tr}
        history={{ ...history, error }}
        instances={instances}
        paused={paused}
        archive={archive}
        copy={copy}
        onError={(message) => toast.error(message)}
        jobEvents={(job, refreshAt) => <JobEvents job={job} refreshAt={refreshAt} />}
      />
    </section>
  );
}
