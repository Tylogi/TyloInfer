import type { Download } from '@shared/types/contracts/downloads';
import { Icon } from '@shared/ui/display';
import { formatBytes, formatDuration, formatNumber } from '@shared/formatters';
import { ModelVendorMark } from '@shared/ui/ModelVendorMark';
import type { DownloadOrigin } from './ModelBrowserView';

export const isActiveDownload = (download: Download) => download.status === 'queued' || download.status === 'downloading';
export const downloadProgress = (download: Download) => download.totalBytes ? Math.max(0, Math.min(1, download.bytesDownloaded / download.totalBytes)) : 0;
export function downloadEtaSeconds(download: Download): number | null {
  if (download.status !== 'downloading' || !download.totalBytes || download.totalBytes <= download.bytesDownloaded || !Number.isFinite(download.bytesPerSecond) || download.bytesPerSecond <= 0) return null;
  return Math.ceil((download.totalBytes - download.bytesDownloaded) / download.bytesPerSecond);
}

export function DownloadQueueView({ downloads, busyId = null, onAction, onRemove, tr }: {
  downloads: Download[];
  busyId?: string | null;
  onAction?(download: Download, retry: boolean, origin: DownloadOrigin): void;
  onRemove?(download: Download): void;
  tr(zh: string, en: string): string;
}) {
  const labels: Record<Download['status'], string> = { queued: tr('等待下载', 'Queued'), downloading: tr('下载中', 'Downloading'), completed: tr('下载完成', 'Completed'), canceled: tr('已取消', 'Canceled'), failed: tr('下载失败', 'Failed') };
  return <section className="download-queue" aria-label={tr('下载队列', 'Download queue')}>
    <div className="download-queue-heading"><h3>{tr('下载队列', 'Download queue')}</h3><span>{downloads.filter(isActiveDownload).length} {tr('个下载中', 'active')}</span></div>
    {!downloads.length && <div className="download-queue-empty"><Icon name="download" size={28} /><strong>{tr('暂无下载', 'No downloads yet')}</strong></div>}
    {downloads.map(download => {
      const primary = download.files.find(file => /\.(?:tq|gguf|safetensors)$/i.test(file.path) && !/(?:^|\/)Engram\//i.test(file.path)) ?? download.files[0];
      const eta = downloadEtaSeconds(download);
      const retry = download.status === 'failed' || download.status === 'canceled';
      const progress = downloadProgress(download);
      return <article className={`download-queue-item ${download.status}`} key={download.id} data-download-id={download.id}>
        <div className="download-item-icon"><Icon name={download.status === 'completed' ? 'check' : 'download'} size={20} /></div>
        <div className="download-item-body">
          <div className="download-item-heading"><strong>{primary?.path ?? download.directory}</strong><span className="model-identity-trailing">{labels[download.status]}<ModelVendorMark name={download.source?.repository ?? ''} /></span></div>
          {download.source && <small>{download.source.repository} · {download.source.provider === 'huggingface' ? 'Hugging Face' : 'ModelScope'}</small>}
          {download.files.length > 1 && <details className="download-item-files"><summary>{tr(`查看 ${download.files.length} 个文件`, `View ${download.files.length} files`)}</summary><ul>{download.files.map(file => <li key={file.path}>{file.path}</li>)}</ul></details>}
          <small>{tr('保存到', 'Save to')} · {download.directory}</small>
          <div className="download-item-progress"><progress aria-label={tr('下载进度', 'Download progress')} max={1} value={progress} /><span>{formatNumber(progress * 100, 1)}%</span></div>
          {isActiveDownload(download) && <small className="download-transfer-stats">{formatBytes(download.bytesPerSecond)}/s · {formatBytes(download.bytesDownloaded)}{download.totalBytes !== null ? ` / ${formatBytes(download.totalBytes)}` : ''} · {download.files.filter(file => file.complete).length} {tr('个文件完成', 'files completed')}
            {download.status === 'downloading' && <span aria-label={tr('预计剩余时间', 'Estimated time remaining')}> · {eta !== null ? tr(`预计剩余 ${eta < 60 ? `${eta}s` : formatDuration(eta)}`, `${eta < 60 ? `${eta}s` : formatDuration(eta)} remaining`) : download.totalBytes !== null && download.bytesDownloaded >= download.totalBytes ? tr('正在收尾', 'Finishing download') : tr('剩余时间估算中…', 'Estimating time remaining…')}</span>}
          </small>}
          {download.error && <p className="download-item-error" role="alert">{download.error}</p>}
        </div>
        {onAction && (isActiveDownload(download) || retry) && <button type="button" disabled={busyId !== null} onClick={event => { const box = event.currentTarget.getBoundingClientRect(); onAction(download, retry, { x: box.left + box.width / 2, y: box.top + box.height / 2 }); }}>{retry ? tr('重试', 'Retry') : tr('取消', 'Cancel')}</button>}
        {onRemove && !isActiveDownload(download) && <button type="button" disabled={busyId !== null} aria-label={tr('删除下载记录', 'Delete download record')} title={tr('仅删除下载记录，保留文件', 'Remove download history; keep files')} onClick={() => onRemove(download)}><Icon name="trash" size={16} /></button>}
      </article>;
    })}
  </section>;
}
