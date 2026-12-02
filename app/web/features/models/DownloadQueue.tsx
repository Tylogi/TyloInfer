import { useState } from 'react';
import { DownloadQueueView } from '@shared/features/models/DownloadQueueView';
import type { Download } from '@shared/types/contracts/downloads';
import { downloadsApi } from '../../shared/api/resources/downloads';
import { errorMessage } from '@shared/formatters';
import { useDownloadStore } from '../../stores/downloadStore';
import { toast } from '../../stores/toastStore';
import { useSettings } from '../settings/SettingsProvider';
import { useConnectionScope } from '../../app/useConnectionScope';

export { isActiveDownload, downloadProgress, downloadEtaSeconds } from '@shared/features/models/DownloadQueueView';
export function DownloadQueue({ downloads }: { downloads: Download[] }) {
  const { tr } = useSettings();
  const connectionScope = useConnectionScope();
  const [busyId, setBusyId] = useState<string | null>(null);
  async function act(download: Download, action: 'retry' | 'cancel' | 'remove') {
    if (busyId) return;
    const current = connectionScope();
    setBusyId(download.id);
    try {
      if (action === 'remove') { await downloadsApi.remove(download.id); if (current()) useDownloadStore.getState().removeDownload(download.id); }
      else { const result = await downloadsApi[action](download.id); if (current()) useDownloadStore.getState().addDownload(result); }
    } catch (error) { if (current()) toast.error(errorMessage(error, tr)); }
    finally { if (current()) setBusyId(null); }
  }
  return <DownloadQueueView downloads={downloads} busyId={busyId} onAction={(download, retry) => { void act(download, retry ? 'retry' : 'cancel'); }} onRemove={download => { void act(download, 'remove'); }} tr={tr} />;
}
