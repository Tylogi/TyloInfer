import type { PageProps } from './client';
import type { DownloadRequest, Download } from '@shared/types/contracts/downloads';
import { useEffect, useMemo, useRef, useState } from 'react';
import { ModelBrowserView } from '@shared/features/models/ModelBrowserView.tsx';
import { DownloadQueueView, isActiveDownload } from '@shared/features/models/DownloadQueueView.tsx';
import { Icon } from '@shared/ui/display.tsx';
import { formatBytes } from '@shared/formatters.ts';
import { CoreError } from './page-kit.tsx';
import { ConfirmationDialog } from './shared-primitives.tsx';
import { SharedPresenters } from './shared-presenters.tsx';
import { downloadServices } from './download-services';
import { downloadJob } from '@shared/catalog/downloadPresentation';
import { OptimizationPackagesView } from '@shared/features/connections/OptimizationPackagesView';

export function DownloadsContent({ values, api, tr, refreshKey, write, initialTab }: PageProps) {
  const [tab, setTab] = useState(initialTab);
  const [error, setError] = useState('');
  const [downloads, setDownloads] = useState(values.downloads?.value?.downloads ?? []);
  const [busy, setBusy] = useState<string | null>(null);
  const [confirmation, setConfirmation] = useState<DownloadRequest | null>(null);
  const [location, setLocation] = useState(values.download_directory?.value?.directory ?? null);
  const [directoryInput, setDirectoryInput] = useState('');
  const pending = useRef<((value: Download | null) => void) | null>(null);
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
      pending.current?.(null);
    };
  }, []);
  useEffect(() => {
    if (values.downloads?.value) setDownloads(values.downloads.value.downloads);
    if (values.download_directory?.value) setLocation(values.download_directory.value.directory);
  }, [values.downloads?.value, values.download_directory?.value]);
  useEffect(() => {
    pending.current?.(null);
    pending.current = null;
    setConfirmation(null);
  }, [refreshKey]);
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
  }, [api, activeIds]);
  const services = useMemo(
    () =>
      downloadServices(
        api,
        (request) =>
          new Promise((resolve) => {
            if (pending.current) {
              resolve(null);
              return;
            }
            pending.current = resolve;
            setConfirmation(request);
          }),
      ),
    [api],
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
    pending.current?.(null);
    pending.current = null;
    setConfirmation(null);
  }
  async function submit() {
    const resolve = pending.current;
    if (!resolve || !confirmation || blocked) return;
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
      pending.current = null;
      if (alive.current) {
        setBusy(null);
        setConfirmation(null);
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
            <OptimizationPackagesView services={api} tr={tr} disabled={blocked} mode="download" />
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
