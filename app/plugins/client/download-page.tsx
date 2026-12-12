import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ModelBrowserView } from '@shared/features/models/ModelBrowserView.tsx';
import { DownloadQueueView, isActiveDownload } from '@shared/features/models/DownloadQueueView.tsx';
import { Icon } from '@shared/ui/display.tsx';
import { formatBytes } from '@shared/formatters.ts';
import { CoreError } from './page-kit.tsx';
import { ConfirmationDialog } from './shared-primitives.tsx';

export function DownloadsContent({ values, api, tr, refreshKey, refresh, write }) {
  const [tab, setTab] = useState('official');
  const [error, setError] = useState('');
  const [downloads, setDownloads] = useState([]);
  const [busy, setBusy] = useState(null);
  const [confirmation, setConfirmation] = useState(null);
  const [location, setLocation] = useState(null);
  const [directoryInput, setDirectoryInput] = useState('');
  const pending = useRef(null);
  const alive = useRef(true);
  const blocked = Boolean(busy || write?.busy || write?.unknown);
  const run = request => write ? write.run(request) : request();
  const ready = Boolean(values.downloads?.value && values.download_directory?.value && !values.downloads.error && !values.download_directory.error);
  useEffect(() => { alive.current = true; return () => { alive.current = false; pending.current?.resolve(null); }; }, []);
  useEffect(() => {
    if (values.downloads?.value) setDownloads(values.downloads.value.downloads);
    if (values.download_directory?.value) setLocation(values.download_directory.value.directory);
  }, [values.downloads?.value, values.download_directory?.value]);
  useEffect(() => {
    pending.current?.resolve(null); pending.current = null; setConfirmation(null);
  }, [refreshKey]);
  const activeIds = downloads.filter(isActiveDownload).map(item => item.id).join('|');
  useEffect(() => {
    if (!activeIds) return;
    const controller = new AbortController();
    const timer = setInterval(() => {
      for (const id of activeIds.split('|')) void api.downloadGet(id, controller.signal).then(value => {
        if (!controller.signal.aborted) setDownloads(current => current.map(item => item.id === id ? value : item));
      }).catch(cause => { if (!controller.signal.aborted) setError(cause.message); });
    }, 1000);
    return () => { clearInterval(timer); controller.abort(); };
  }, [api, activeIds]);
  const services = useMemo(() => ({
    hub: {
      search: (provider, query, options) => api.search({ provider, query, ...(options?.cursor ? { cursor: options.cursor } : {}), ...(options?.format ? { format: options.format } : {}), ...(options?.sort ? { sort: options.sort } : {}) }, options?.signal),
      get: (provider, repository, revision, signal) => api.info({ provider, repository, ...(revision ? { revision } : {}) }, signal),
      resolve: (reference, provider, signal) => api.resolve({ reference, provider }, signal),
      readme: (model, signal) => api.readme({ provider: model.provider, repository: model.repository, revision: model.revision }, signal).then(value => value.text),
      official: (refresh, signal) => api.official({ refresh }, signal),
      officialLocal: signal => api.officialLocal(signal),
      probe: (model, paths, signal) => api.probeSources({ provider: model.provider, repository: model.repository, revision: model.revision, ...(paths ? { paths } : {}) }, signal),
    },
    createDownload: request => new Promise(resolve => { if (pending.current) { resolve(null); return; } pending.current = { request, resolve }; setConfirmation({ type: 'create', request }); }),
    reuse: (request, signal) => api.reuse(request, signal).then(value => value.files),
    openExternal: async value => { const url = new URL(value); if (!['https:', 'http:'].includes(url.protocol)) throw new Error('Invalid repository URL'); window.open(url.href, '_blank', 'noopener,noreferrer'); },
  }), [api]);
  async function act(download, action) {
    if (blocked) return;
    setBusy(download.id); setError('');
    try {
      if (action === 'delete') { const result = await run(() => api.downloadDelete(download.id)); if (result && alive.current) setDownloads(current => current.filter(item => item.id !== download.id)); }
      else { const next = await run(() => action === 'retry' ? api.downloadRetry(download.id) : api.downloadCancel(download.id)); if (next && alive.current) setDownloads(current => current.map(item => item.id === download.id ? next : item)); }
    } catch (cause) { if (alive.current) setError(cause.message); }
    finally { if (alive.current) setBusy(null); }
  }
  function cancelConfirmation() { pending.current?.resolve(null); pending.current = null; setConfirmation(null); }
  async function submit() {
    const current = pending.current; if (!current || blocked) return;
    setBusy('create');
    try { const download = await run(() => api.download(current.request)); if (download && alive.current) { setDownloads(items => [download, ...items.filter(item => item.id !== download.id)]); current.resolve(download); setTab('downloads'); } else current.resolve(null); }
    catch (cause) { if (alive.current) setError(cause.message); current.resolve(null); }
    finally { pending.current = null; if (alive.current) { setBusy(null); setConfirmation(null); } }
  }
  async function setDirectory() {
    if (blocked) return; setBusy('directory');
    try { const value = await run(() => api.configureDownloadDirectory({ path: directoryInput })); if (value && alive.current) { setLocation(value.directory); setDirectoryInput(''); refresh?.(); } }
    catch (cause) { if (alive.current) setError(cause.message); }
    finally { if (alive.current) setBusy(null); }
  }
  return <div className="model-download-page">
    {values.downloads?.error && <CoreError error={values.downloads.error} />}{values.download_directory?.error && <CoreError error={values.download_directory.error} />}{error && <p role="alert" className="logs-error">{error}</p>}
    <ModelBrowserView optimizations={api} downloads={downloads} enabled={ready && !blocked} onError={setError} onDownloadCreated={() => setTab('downloads')} tab={tab} onTabChange={setTab}
      downloadQueue={<DownloadQueueView downloads={downloads} busyId={write?.unknown ? '*' : busy} onAction={(download, retry) => { void act(download, retry ? 'retry' : 'cancel'); }} onRemove={download => { void act(download, 'delete'); }} tr={tr} />}
      downloadDirectory={location?.path} downloadDirectoryControl={<div className="download-directory-control">{location && <><span>{location.path}</span><small>{formatBytes(location.availableBytes)} {tr('可用', 'available')}</small></>}<input aria-label={tr('新下载目录', 'New download directory')} value={directoryInput} onChange={event => setDirectoryInput(event.target.value)} /><button type="button" disabled={!directoryInput || blocked || Boolean(activeIds)} onClick={() => { void setDirectory(); }}>{tr('保存目录', 'Save directory')}</button></div>}
      tr={tr} services={services} initialLocalStateReady={ready} autoLoadCatalog={false} autoSearch={false} allowRemoteImages={false} manualMetadataActions actionRevision={refreshKey} />
    <ConfirmationDialog open={Boolean(confirmation)} tr={tr} title={tr('确认下载', 'Confirm download')} description={tr('下载所选文件到当前下载目录。', 'Download the selected files into the current download directory.')} confirmLabel={tr('开始下载', 'Start download')} onCancel={cancelConfirmation} onConfirm={submit} disabled={blocked}>
      <p>{confirmation?.request.repository}</p><p>{location?.path}/{confirmation?.request.directory}</p><ul>{confirmation?.request.files?.map(path => <li key={path}>{path}</li>)}</ul>
    </ConfirmationDialog>
    <button className="download-circle" type="button" aria-label={tr('转到下载队列', 'Go to download queue')} onClick={() => setTab('downloads')}><Icon name="download" size={22} />{activeIds && <span className="download-circle-count">{downloads.filter(isActiveDownload).length}</span>}</button>
  </div>;
}
