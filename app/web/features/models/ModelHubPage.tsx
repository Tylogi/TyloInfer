import { type CSSProperties, useEffect, useRef, useState } from 'react';
import type { JobResource } from '@shared/types/api';
import { useRuntime } from '../../app/RuntimeProvider';
import { useConnectionScope } from '../../app/useConnectionScope';
import { toast } from '../../stores/toastStore';
import { useSettings } from '../settings/SettingsProvider';
import { Icon } from '@shared/ui/display';
import { useJobStore } from '../../stores/jobStore';
import { ModelBrowser, type DownloadOrigin, type ModelBrowserTab } from './ModelBrowser';
import {
  DownloadQueue,
  downloadProgress,
  isActiveDownload,
  isModelDownload,
} from './DownloadQueue';
import { DownloadDirectoryControl } from './DownloadDirectoryControl';
import { serverCapabilities } from '../../app/serverCapabilities';
import { useSearchParams } from 'react-router';
import { OptimizationPackages } from '../connections/OptimizationPackages';

/** Keep repository downloads available while disabling native catalog and search resources. */
export function ModelHubPage() {
  const { tr } = useSettings();
  const { addJob } = useRuntime();
  const capabilities = serverCapabilities();
  const connectionScope = useConnectionScope();
  const jobs = useJobStore((state) => state.jobs);
  const downloads = jobs.filter(isModelDownload);
  const active = downloads.filter(isActiveDownload);
  const progress = active.length
    ? active.reduce((sum, job) => sum + downloadProgress(job), 0) / active.length
    : 0;
  const [searchParams, setSearchParams] = useSearchParams();
  const requestedTab = searchParams.get('tab');
  const tab: ModelBrowserTab =
    requestedTab === 'community' || requestedTab === 'downloads' || requestedTab === 'optimizations'
      ? requestedTab
      : capabilities.officialCatalog
        ? 'official'
        : 'community';
  const setTab = (next: ModelBrowserTab) => {
    setSearchParams(
      (previous) => {
        previous.set('tab', next);
        return previous;
      },
      { replace: true },
    );
  };
  const [downloadDirectory, setDownloadDirectory] = useState<string | undefined>();
  const circle = useRef<HTMLButtonElement>(null);
  const page = useRef<HTMLDivElement>(null);
  const [flight, setFlight] = useState<{
    id: string;
    origin: DownloadOrigin;
    dx: number;
    dy: number;
  } | null>(null);

  useEffect(() => {
    if (!flight) return;
    const timer = setTimeout(() => {
      setFlight(null);
    }, 750);
    return () => {
      clearTimeout(timer);
    };
  }, [flight]);

  /** Track a submitted download and animate its entry into the current connection's queue. */
  function trackDownload(job: JobResource, origin: DownloadOrigin) {
    if (!connectionScope()()) return;
    const existing = useJobStore.getState().jobs.some((item) => item.id === job.id);
    addJob(job);
    if (existing) {
      toast.success(tr('该下载任务已在队列中', 'This download is already in the queue'));
      return;
    }
    toast.success(tr('下载任务已提交', 'Download job submitted'));
    const rect = circle.current?.getBoundingClientRect();
    if (rect)
      setFlight({
        id: job.id,
        origin,
        dx: rect.left + rect.width / 2 - origin.x,
        dy: rect.top + rect.height / 2 - origin.y,
      });
  }

  return (
    <div className="model-download-page" ref={page}>
      <ModelBrowser
        capabilities={capabilities}
        onError={(message) => toast.error(message)}
        onJobCreated={trackDownload}
        tab={tab}
        onTabChange={setTab}
        downloadQueue={<DownloadQueue jobs={downloads} onJobCreated={trackDownload} />}
        optimizationDownloads={<OptimizationPackages mode="download" />}
        downloadDirectory={downloadDirectory}
        downloadDirectoryControl={
          <DownloadDirectoryControl onDirectoryChange={setDownloadDirectory} />
        }
        tr={tr}
      />
      <button
        ref={circle}
        className={`download-circle${flight ? ' receiving' : ''}`}
        type="button"
        aria-label={tr('下载队列', 'Download queue')}
        title={tr('下载队列', 'Download queue')}
        onClick={() => {
          setTab('downloads');
          page.current?.scrollIntoView({ block: 'start', behavior: 'smooth' });
        }}
      >
        <svg className="download-circle-ring" viewBox="0 0 56 56" aria-hidden="true">
          <circle cx="28" cy="28" r="24" />
          {active.length > 0 && (
            <circle
              className="download-ring-progress"
              cx="28"
              cy="28"
              r="24"
              pathLength="100"
              strokeDasharray={`${progress * 100} 100`}
            />
          )}
        </svg>
        <Icon name="download" size={22} />
        {active.length > 0 && <span className="download-circle-count">{active.length}</span>}
      </button>
      {flight && (
        <span
          className="download-flight"
          key={flight.id}
          aria-hidden="true"
          style={
            {
              left: flight.origin.x - 14,
              top: flight.origin.y - 14,
              '--flight-x': `${flight.dx}px`,
              '--flight-y': `${flight.dy}px`,
            } as CSSProperties
          }
        >
          <Icon name="download" size={18} />
        </span>
      )}
    </div>
  );
}
