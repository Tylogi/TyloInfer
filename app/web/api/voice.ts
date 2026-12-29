import type { RuntimeCapabilities, VoiceOutputComponentStatus } from '@contracts/api';
import type { DownloadSnapshot } from '@contracts/api/downloads';
import { request } from './client';

export interface VoiceStatus {
  state: 'missing' | 'downloading' | 'ready' | 'failed';
  downloadId?: string;
  totalBytes: number;
  error?: string;
}

export const voiceApi = {
  status: (signal?: AbortSignal): Promise<VoiceStatus> => {
    return request('/api/voice', { signal });
  },
  download: (): Promise<DownloadSnapshot> => {
    return request('/api/voice/download', { method: 'POST', body: '{}' });
  },
};

export function voiceOutputServices(runtimeCapabilities: () => Promise<RuntimeCapabilities>) {
  const voiceOutputComponent = async (): Promise<VoiceOutputComponentStatus> => {
    const [v, c] = await Promise.all([voiceApi.status(), runtimeCapabilities()]);
    return {
      id: 'voice-output',
      state: v.state === 'ready' ? 'ready' : v.state === 'downloading' ? 'installing' : 'missing',
      ready: v.state === 'ready',
      installed_bytes: v.state === 'ready' ? v.totalBytes : 0,
      total_bytes: v.totalBytes,
      repository: '',
      revision: '',
      active: v.state === 'ready' && c.duplex_available,
      supported_model_loaded: c.duplex_available,
      error: v.error,
    };
  };
  return {
    voiceOutputComponent,
    installVoiceOutputComponent: async (): Promise<{
      operation_id: string;
      status: 'accepted';
    }> => {
      const d = await voiceApi.download();
      return { operation_id: d.id, status: 'accepted' };
    },

    activateVoiceOutputComponent: async (): Promise<{
      active: boolean;
      reason?: string;
      error?: string;
    }> => {
      const v = await voiceOutputComponent();
      return { active: v.active, error: v.error ?? undefined };
    },
  };
}
