
import { useState, type Dispatch, type SetStateAction } from 'react';
import type { JobResource, RuntimeLogEntry } from '@shared/types/api';
import { jobsApi } from '../../shared/api/resources/jobs';
import { errorMessage } from '@shared/formatters';
import { useSettings } from '../settings/SettingsProvider';
import { useRuntime } from '../../app/RuntimeProvider';
import { useJobStore } from '../../stores/jobStore';
import { toast } from '../../stores/toastStore';
import { isTerminalJob } from './jobSchema';


export function useJobRecordActions(
  selectedJobId: string | null,
  setSelectedJobId: Dispatch<SetStateAction<string | null>>,
  selectedJob: JobResource | null,
  busy: boolean,
  setBusy: Dispatch<SetStateAction<boolean>>,
  setJobLogs: Dispatch<SetStateAction<RuntimeLogEntry[]>>,
) {
  const { tr } = useSettings();
  const { refreshRuntime } = useRuntime();
  const addJob = useJobStore((state) => state.addJob);
  const [jobCleanupBusy, setJobCleanupBusy] = useState(false);


  async function cancelSelectedJob() {
    if (!selectedJobId) return;
    try {
      addJob(await jobsApi.cancelJob(selectedJobId));
    } catch (cause) {
      toast.error(errorMessage(cause));
    }
  }


  async function retrySelectedJob() {
    if (!selectedJob || busy) return;
    setBusy(true);
    try {
      const retried = await jobsApi.retryJob(selectedJob.id);
      addJob(retried);
      setSelectedJobId(retried.id);
    } catch (cause) {
      toast.error(errorMessage(cause));
    } finally {
      setBusy(false);
    }
  }


  async function deleteJobRecord(id: string) {
    if (jobCleanupBusy) return;
    setJobCleanupBusy(true);
    try {
      await jobsApi.deleteJob(id);
      await refreshRuntime(false);
      if (selectedJobId === id) {
        setSelectedJobId(null);
        setJobLogs([]);
      }
    } catch (cause) {
      toast.error(errorMessage(cause));
    } finally {
      setJobCleanupBusy(false);
    }
  }


  async function clearCompletedJobRecords() {
    if (jobCleanupBusy) return;
    setJobCleanupBusy(true);
    try {
      await jobsApi.clearCompletedJobs();
      await refreshRuntime(false);
      if (selectedJob && isTerminalJob(selectedJob)) {
        setSelectedJobId(null);
        setJobLogs([]);
      }
    } catch (cause) {
      toast.error(errorMessage(cause));
    } finally {
      setJobCleanupBusy(false);
    }
  }


  return {
    jobCleanupBusy, cancelSelectedJob, retrySelectedJob, deleteJobRecord,
    clearCompletedJobRecords,
  };
}
