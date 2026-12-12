import { type CSSProperties, useEffect, useRef, useState } from 'react';
import type { Download } from '@shared/types/contracts/downloads';
import { downloadsApi } from '../../shared/api/resources/downloads';
import { useRuntime } from '../../app/RuntimeProvider';
import { useConnectionScope } from '../../app/useConnectionScope';
import { errorMessage, formatBytes } from '@shared/formatters';
import { toast } from '../../stores/toastStore';
import { useSettings } from '../settings/SettingsProvider';
import { Icon } from '@shared/ui/display';
import { useDownloadStore } from '../../stores/downloadStore';
import { ModelBrowser, type DownloadOrigin, type ModelBrowserTab } from './ModelBrowser';
import { DownloadQueue, downloadProgress, isActiveDownload } from './DownloadQueue';

export function ModelHubPage() {
  const { tr } = useSettings();
  const { connectionRevision } = useRuntime();
  const connectionScope = useConnectionScope();
  const downloads = useDownloadStore(state => state.downloads);
  const active = downloads.filter(isActiveDownload);
  const activeKey = active.map(download => download.id).sort().join('|');
  const progress = active.length ? active.reduce((sum, download) => sum + downloadProgress(download), 0) / active.length : 0;
  const [tab, setTab] = useState<ModelBrowserTab>(() => new URLSearchParams(window.location.search).get('tab') === 'downloads' ? 'downloads' : 'official');
  const [directory, setDirectory] = useState<{ path: string; availableBytes: number } | null>(null);
  const [editingDirectory, setEditingDirectory] = useState(false);
  const [directoryInput, setDirectoryInput] = useState('');
  const [savingDirectory, setSavingDirectory] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const circle = useRef<HTMLButtonElement>(null);
  const [flight, setFlight] = useState<{ id: string; origin: DownloadOrigin; dx: number; dy: number } | null>(null);
  const sequences = useRef(new Map<string, number>());

  useEffect(() => {
    const controller = new AbortController();
    useDownloadStore.getState().setDownloads([]); sequences.current.clear(); setLoaded(false);
    async function refresh() {
      try {
        const [items, location] = await Promise.all([downloadsApi.list(controller.signal), downloadsApi.directory(controller.signal)]);
        if (!controller.signal.aborted) { useDownloadStore.getState().setDownloads(items); setDirectory(location); setLoaded(true); }
      } catch (error) { if (!controller.signal.aborted) toast.error(errorMessage(error, tr)); }
    }
    void refresh();
    const timer = setInterval(() => { void refresh(); }, 5000);
    return () => { controller.abort(); clearInterval(timer); };
  }, [connectionRevision]);
  useEffect(() => {
    const controller = new AbortController();
    for (const id of activeKey.split('|').filter(Boolean)) {
      void downloadsApi.events(id, sequences.current.get(id) ?? 0, event => {
        if (controller.signal.aborted || event.sequence <= (sequences.current.get(id) ?? 0)) return;
        sequences.current.set(id, event.sequence);
        useDownloadStore.getState().addDownload(event.download);
      }, controller.signal).catch(error => { if (!controller.signal.aborted) toast.error(errorMessage(error, tr)); });
    }
    return () => controller.abort();
  }, [activeKey, connectionRevision]);
  useEffect(() => { if (!flight) return; const timer = setTimeout(() => setFlight(null), 750); return () => clearTimeout(timer); }, [flight]);

  function track(download: Download, origin: DownloadOrigin) {
    if (!connectionScope()()) return;
    const existing = useDownloadStore.getState().downloads.some(item => item.id === download.id);
    useDownloadStore.getState().addDownload(download);
    if (existing) return;
    toast.success(tr('下载已提交', 'Download submitted'));
    const box = circle.current?.getBoundingClientRect();
    if (box) setFlight({ id: download.id, origin, dx: box.left + box.width / 2 - origin.x, dy: box.top + box.height / 2 - origin.y });
  }
  async function saveDirectory() {
    if (savingDirectory) return;
    const current = connectionScope(); setSavingDirectory(true);
    try { const location = await downloadsApi.setDirectory(directoryInput); if (current()) { setDirectory(location); setEditingDirectory(false); } }
    catch (error) { if (current()) toast.error(errorMessage(error, tr)); }
    finally { if (current()) setSavingDirectory(false); }
  }
  return <div className="model-download-page">
    <ModelBrowser key={connectionRevision} downloads={downloads} enabled={loaded} onError={message => toast.error(message)} onDownloadCreated={track} tab={tab} onTabChange={setTab} downloadQueue={<DownloadQueue downloads={downloads} />} downloadDirectory={directory?.path}
      downloadDirectoryControl={<div className="download-directory-control">{directory && <><span>{directory.path}</span><small>{formatBytes(directory.availableBytes)} {tr('可用', 'available')}</small></>}{editingDirectory ? <form onSubmit={event => { event.preventDefault(); void saveDirectory(); }}><input aria-label={tr('下载目录', 'Download directory')} value={directoryInput} onChange={event => setDirectoryInput(event.target.value)} /><button type="submit" disabled={savingDirectory}>{tr('保存', 'Save')}</button><button type="button" onClick={() => setEditingDirectory(false)}>{tr('取消', 'Cancel')}</button></form> : <button type="button" disabled={!directory || active.length > 0} onClick={() => { setDirectoryInput(directory?.path ?? ''); setEditingDirectory(true); }}>{tr('修改', 'Change')}</button>}</div>} tr={tr} />
    <button ref={circle} className={`download-circle${flight ? ' receiving' : ''}`} type="button" aria-label={tr('下载队列', 'Download queue')} onClick={() => setTab('downloads')}><svg className="download-circle-ring" viewBox="0 0 56 56" aria-hidden="true"><circle cx="28" cy="28" r="24" />{active.length > 0 && <circle className="download-ring-progress" cx="28" cy="28" r="24" pathLength="100" strokeDasharray={`${progress * 100} 100`} />}</svg><Icon name="download" size={22} />{active.length > 0 && <span className="download-circle-count">{active.length}</span>}</button>
    {flight && <span className="download-flight" key={flight.id} aria-hidden="true" style={{ left: flight.origin.x - 14, top: flight.origin.y - 14, '--flight-x': `${flight.dx}px`, '--flight-y': `${flight.dy}px` } as CSSProperties}><Icon name="download" size={18} /></span>}
  </div>;
}
