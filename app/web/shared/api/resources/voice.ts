import type { Download } from '@shared/types/contracts/downloads';
import { request } from '../client';

export interface VoiceStatus {
  state: 'missing' | 'downloading' | 'ready' | 'failed';
  downloadId?: string;
  totalBytes: number;
  error?: string;
}

export const voiceApi = {
  status(signal?: AbortSignal): Promise<VoiceStatus> {
    return request('/api/voice', { signal });
  },
  download(): Promise<Download> {
    return request('/api/voice/download', { method: 'POST', body: '{}' });
  },
};
