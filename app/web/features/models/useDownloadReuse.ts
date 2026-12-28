import type { HubDownloadReuseRequest } from '@contracts/api';
import { modelsApi } from '../../api/resources/models';
import { useDownloadReuseView } from '@ui/features/models/useDownloadReuseView';

export function useDownloadReuse(payload: HubDownloadReuseRequest | null, refreshKey: string) {
  return useDownloadReuseView(payload, refreshKey, modelsApi.downloadReuse);
}
