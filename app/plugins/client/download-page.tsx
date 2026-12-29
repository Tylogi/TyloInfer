import type { PageProps } from './client';
import type { DownloadRequest, DownloadSnapshot } from '@contracts/api/downloads';
import type { Resources } from '@contracts/rpc/schema';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ModelBrowserView } from '@ui/features/models/ModelBrowserView.tsx';
import { DownloadQueueView, isActiveDownload } from '@ui/features/models/DownloadQueueView.tsx';
import { Icon } from '@ui/primitives/display.tsx';
import { formatBytes } from '@contracts/format/numbers';
import { CoreError } from './page-kit.tsx';
import { ConfirmationDialog } from '@ui/primitives/ConfirmationDialog';
import { SharedPresenters } from './shared-presenters.tsx';
import { downloadServices } from './download-services';
import { downloadJob } from '@contracts/catalog/downloads';
import { OptimizationPackagesView } from '@ui/features/connections/OptimizationPackagesView';

type DownloadUpdate = DownloadSnapshot[] | ((current: DownloadSnapshot[]) => DownloadSnapshot[]);
type DownloadLocation = Resources['download_directory']['directory'];
interface PendingConfirmation {
  refreshKey: number;
  request: DownloadRequest;
  resolve: (value: DownloadSnapshot | null) => void;
}

export function DownloadsContent({
  values,
  api,
  optimizations,
  state,
  tr,
  refreshKey,
  write,
  initialTab,
}: PageProps) {
  const [tab, setTab] = useState(initialTab);
  const [error, setError] = useState('');
  const downloadSource = values.downloads?.value?.downloads;
  const [downloadOverride, setDownloadOverride] = useState<{
    source: DownloadSnapshot[] | undefined;
    value: DownloadSnapshot[];
  } | null>(null);
  const downloads =
    downloadOverride !== null && downloadOverride.source === downloadSource
      ? downloadOverride.value
      : (downloadSource ?? []);
  const setDownloads = useCallback(
    (update: DownloadUpdate) => {
      setDownloadOverride((previous) => {
        const current =
          previous !== null && previous.source === downloadSource
            ? previous.value
            : (downloadSource ?? []);
        return {
          source: downloadSource,
          value: typeof update === 'function' ? update(current) : update,
        };
      });
    },
    [downloadSource],
  );
  const [busy, setBusy] = useState<string | null>(null);
  const [pendingConfirmation, setPendingConfirmation] = useState<PendingConfirmation | null>(null);
  const currentConfirmation =
    pendingConfirmation?.refreshKey === refreshKey ? pendingConfirmation : null;
  const confirmation = currentConfirmation?.request ?? null;
  const locationSource = values.download_directory?.value?.directory ?? null;
  const [locationOverride, setLocationOverride] = useState<{
    source: DownloadLocation | null;
    value: DownloadLocation | null;
  } | null>(null);
  const location =
    locationOverride !== null && locationOverride.source === locationSource
      ? locationOverride.value
      : locationSource;
  function setLocation(value: DownloadLocation | null) {
    setLocationOverride({ source: locationSource, value });
  }
  const [directoryInput, setDirectoryInput] = useState('');
  const alive = useRef(true);
  const blocked = Boolean(busy || write.busy || write.unknown);
  const { run } = write;
  const ready = Boolean(
    values.downloads?.value &&
    values.download_directory?.value &&
    !values.downloads.error &&
    !values.download_directory.error,
  );
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);
  useEffect(() => {
    if (pendingConfirmation && pendingConfirmation.refreshKey !== refreshKey)
      pendingConfirmation.resolve(null);
  }, [pendingConfirmation, refreshKey]);
  useEffect(
    () => () => {
      pendingConfirmation?.resolve(null);
    },
    [pendingConfirmation],
  );
  const jobs = downloads.map(downloadJob);
  const activeIds = jobs
    .filter(isActiveDownload)
    .map((item) => item.id)
    .join('|');
  useEffect(() => {
    if (!activeIds) return;
    const controller = new AbortController();
    const timer = setInterval(() => {
      for (const id of activeIds.split('|'))
        void api
          .downloadGet(id, controller.signal)
          .then((value) => {
            if (!controller.signal.aborted)
              setDownloads((current) => current.map((item) => (item.id === id ? value : item)));
          })
          .catch((cause) => {
            if (!controller.signal.aborted)
              setError(cause instanceof Error ? cause.message : String(cause));
          });
    }, 1000);
    return () => {
      clearInterval(timer);
      controller.abort();
    };
  }, [api, activeIds, setDownloads]);
  const requestConfirmation = useCallback(
    (request: DownloadRequest) =>
      new Promise<DownloadSnapshot | null>((resolve) => {
        setPendingConfirmation((current) => {
          if (current?.refreshKey === refreshKey) {
            resolve(null);
            return current;
          }
          current?.resolve(null);
          return { refreshKey, request, resolve };
        });
      }),
    [refreshKey],
  );
  const services = useMemo(
    () => downloadServices(api, requestConfirmation),
    [api, requestConfirmation],
  );
  async function act(id: string, action: 'retry' | 'cancel' | 'delete') {
    if (blocked) return;
    setBusy(id);
    setError('');
    try {
      if (action === 'delete') {
        const result = await run(() => api.downloadDelete(id));
        if (result && alive.current)
          setDownloads((current) => current.filter((item) => item.id !== id));
      } else {
        const next = await run(() =>
          action === 'retry' ? api.downloadRetry(id) : api.downloadCancel(id),
        );
        if (next && alive.current)
          setDownloads((current) => current.map((item) => (item.id === id ? next : item)));
      }
    } catch (cause) {
      if (alive.current) setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      if (alive.current) setBusy(null);
    }
  }
  function cancelConfirmation() {
    currentConfirmation?.resolve(null);
    setPendingConfirmation(null);
  }
  async function submit() {
    const pending = currentConfirmation;
    if (!pending || !confirmation || blocked) return;
    const resolve = pending.resolve;
    setBusy('create');
    try {
      const download = await run(() => api.download(confirmation));
      if (download && alive.current) {
        setDownloads((items) => [download, ...items.filter((item) => item.id !== download.id)]);
        resolve(download);
        setTab('downloads');
      } else resolve(null);
    } catch (cause) {
      if (alive.current) setError(cause instanceof Error ? cause.message : String(cause));
      resolve(null);
    } finally {
      setPendingConfirmation(null);
      if (alive.current) {
        setBusy(null);
      }
    }
  }
  async function setDirectory() {
    if (blocked) return;
    setBusy('directory');
    try {
      const value = await run(() => api.configureDownloadDirectory({ path: directoryInput }));
      if (value && alive.current) {
        setLocation(value.directory);
        setDirectoryInput('');
      }
    } catch (cause) {
      if (alive.current) setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      if (alive.current) setBusy(null);
    }
  }
  return (
    <SharedPresenters tr={tr} jobs={jobs}>
      <div className="model-download-page">
        {values.downloads?.error && <CoreError error={values.downloads.error} />}
        {values.download_directory?.error && <CoreError error={values.download_directory.error} />}
        {error && (
          <p role="alert" className="logs-error">
            {error}
          </p>
        )}
        <ModelBrowserView
          onError={setError}
          onJobCreated={() => {
            setTab('downloads');
          }}
          tab={tab}
          onTabChange={setTab}
          optimizationDownloads={
            <OptimizationPackagesView
              services={optimizations}
              reviewedCatalog={state.uncertainty?.catalog}
              tr={tr}
              disabled={blocked}
              mode="download"
            />
          }
          downloadQueue={
            <DownloadQueueView
              jobs={jobs}
              busyId={write.unknown ? '*' : busy}
              onAction={(download, retry) => {
                void act(download.id, retry ? 'retry' : 'cancel');
              }}
              onRemove={(download) => {
                void act(download.id, 'delete');
              }}
              tr={tr}
            />
          }
          downloadDirectory={location?.path}
          downloadDirectoryControl={
            <div className="download-directory-control">
              {location && (
                <>
                  <span>{location.path}</span>
                  <small>
                    {formatBytes(location.availableBytes)} {tr('可用', 'available')}
                  </small>
                </>
              )}
              <input
                aria-label={tr('新下载目录', 'New download directory')}
                value={directoryInput}
                onChange={(event) => {
                  setDirectoryInput(event.target.value);
                }}
              />
              <button
                type="button"
                disabled={!directoryInput || blocked || Boolean(activeIds)}
                onClick={() => {
                  void setDirectory();
                }}
              >
                {tr('保存目录', 'Save directory')}
              </button>
            </div>
          }
          tr={tr}
          services={services}
          initialLocalStateReady={ready}
          autoLoadCatalog={false}
          autoSearch={false}
          allowSourceProbe={false}
          allowRemoteImages={false}
          manualMetadataActions
          actionRevision={refreshKey}
        />
        <ConfirmationDialog
          open={Boolean(confirmation)}
          tr={tr}
          title={tr('确认下载', 'Confirm download')}
          description={tr(
            '下载所选文件到当前下载目录。',
            'Download the selected files into the current download directory.',
          )}
          confirmLabel={tr('开始下载', 'Start download')}
          onCancel={cancelConfirmation}
          onConfirm={submit}
          disabled={blocked}
        >
          <p>{confirmation?.repository}</p>
          <p>
            {location?.path}/{confirmation?.directory}
          </p>
          <ul>
            {confirmation?.files?.map((path) => (
              <li key={path}>{path}</li>
            ))}
          </ul>
        </ConfirmationDialog>
        <button
          className="download-circle"
          type="button"
          aria-label={tr('转到下载队列', 'Go to download queue')}
          onClick={() => {
            setTab('downloads');
          }}
        >
          <Icon name="download" size={22} />
          {activeIds && (
            <span className="download-circle-count">{jobs.filter(isActiveDownload).length}</span>
          )}
        </button>
      </div>
    </SharedPresenters>
  );
}
